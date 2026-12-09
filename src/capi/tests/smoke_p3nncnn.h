/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3nncnn.h: THE CNN LAYERS FROM PLAIN C (lane nn-cnn, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.2, family
 * 64 kinds 0-11). Included by capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK, EXPECT_TEXT, last_error), run from
 * main() as smoke_p3nncnn() (part "p3nncnn"). Every layer is made BY NAME on MOJOLEARN_DEVICE_DEFAULT; every method is
 * an admit method (core/schema/nn_cnn_layers.json): positional values (keywords NULL), the array block, the dst block,
 * the query + 1 in flags. Expectations come from the torch oracle fixtures checks/oracle_fixtures/cnn/*.oracle (read at
 * run time: the smoke runs from the repository root, as smoke_p3surv.h), from properties PyTorch states, or from the
 * doors' words (file:line beside each refusal); never from this library's own output.
 *
 *   oracle     every case of the ten fixture files (Conv2d, Conv1d, MaxPool2d, AvgPool2d, MaxPool1d, AvgPool1d,
 *              AdaptiveAvgPool2d, AdaptiveMaxPool2d, BatchNorm2d, BatchNorm1d): the layer built from the case's words,
 *              its parameters planted (set_weights; BatchNorm's load_state_dict and eval), forward and backward, every
 *              output slot (the forward, the input gradient, the parameter gradients, the running statistics) against
 *              the fixture at its rtol / atol (oracle_cnn.mojo's slot order)
 *   dropout    Dropout2d: eval is the identity; a training forward zeroes whole channels and scales the rest by
 *              1 / (1 - p) (_cnn_layers.py :527-530); two training forwards draw two masks (the call counter); the
 *              backward is grad_out times mask_
 *   block      BasicBlock with every convolution weight zero (load_state_dict): the batch norms of zero are zero, so
 *              forward(x) = relu(x) (the identity shortcut) and backward(g) = g where x > 0; a strided block's output
 *              shape and its state_dict's 15 arrays + 3 counters (torchvision's names)
 *   refusals   groups not dividing the channels (x_cnn/conv_run.mojo:47), a forward of the wrong channel count (:149), a
 *              pool backward before a forward (bindings/xcnn_pool_native_door.mojo:507), a float64 input
 *              (bindings/xcnn_common_door.mojo:1307), set_weights on a pool (Python's AttributeError)
 *   lane nn-cnn2 pin_weights / unpin_weights (served; a forward after a pin equals the one before; set_weights after a
 *              pin reaches the next forward), input_shape refused at the row input's read (conv door `_rows`, bn door
 *              `_bn_rows`), the device refused before the layer's arguments, digest_ over the weights only (not the
 *              gradients, winners, mask or calls_; a BasicBlock's sublayer weights hashed). The indices_ / mask_ /
 *              calls_ digest checks need the WIRING lines of lane nn-cnn2's RESULT (core/member_digest.mojo names).
 *
 * One part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3NNCNN_H
#define MOJOLEARN_SMOKE_P3NNCNN_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    NNCNN_Q_FORWARD = 0, NNCNN_Q_BACKWARD = 1, NNCNN_Q_TRANSFORM = 2, NNCNN_Q_FIT = 3, NNCNN_Q_SET_WEIGHTS = 4,
    NNCNN_Q_STATE_DICT = 5, NNCNN_Q_LOAD_STATE_DICT = 8, NNCNN_Q_PIN = 9, NNCNN_Q_UNPIN = 10, NNCNN_Q_TRAIN = 11,
    NNCNN_Q_EVAL = 12,
};

/* ---- one method call: positional values, an array block (named when keys is not NULL), a dst block, a RESULT */
static int64_t nncnn_call(int64_t family, int64_t state, int64_t q, int64_t n, const int64_t *kinds,
                          const double *numbers, const int64_t *integers, int64_t n_arrays, const char *const *keys,
                          const void *const *arrays, const int64_t *ranks, const int64_t *const *shapes,
                          const int64_t *dtypes, int64_t n_dst, void *const *dsts, const int64_t *dst_ranks,
                          const int64_t *const *dst_shapes, const int64_t *dst_dtypes, int64_t *result) {
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, n, NULL, kinds, numbers,
                                       integers, NULL, NULL, NULL, n_arrays, keys, arrays, ranks, shapes, dtypes,
                                       n_dst, dsts, dst_ranks, dst_shapes, dst_dtypes, q + 1, NULL, result);
}

/* method(x) -> out: one float32 input of `rank` extents `shape`, one float32 dst of `out_rank` extents */
static int64_t nncnn_unary(int64_t family, int64_t state, int64_t q, const float *x, int64_t rank,
                           const int64_t *shape, float *out, int64_t out_rank, const int64_t *out_shape) {
    const void *arrays[1] = {x};
    int64_t ranks[1] = {rank};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    void *dsts[1] = {out};
    int64_t dst_ranks[1] = {out_rank};
    const int64_t *dst_shapes[1] = {out_shape};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_F32};
    return nncnn_call(family, state, q, 0, NULL, NULL, NULL, 1, NULL, arrays, ranks, shapes, dtypes, 1, dsts,
                      dst_ranks, dst_shapes, dst_dtypes, NULL);
}

/* forward(x) with no dst: the output is the RESULT field "y", whose shape the layer decides (its rank into *out_rank,
 * its extents into out_shape[0 .. 7]); returns the float32 words (malloc'd, the caller frees) or NULL on a refusal */
static float *nncnn_forward_any(int64_t family, int64_t state, const float *x, int64_t rank, const int64_t *shape,
                                int64_t *out_rank, int64_t *out_shape, int64_t *count) {
    const void *arrays[1] = {x};
    int64_t ranks[1] = {rank};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    int64_t result = 0;
    *count = 0;
    if (nncnn_call(family, state, NNCNN_Q_FORWARD, 0, NULL, NULL, NULL, 1, NULL, arrays, ranks, shapes, dtypes, 0,
                   NULL, NULL, NULL, NULL, &result) != 0 || result == 0)
        return NULL;
    float *y = NULL;
    if (mojolearn_result_shape(result, "y", out_rank, out_shape) == 0) {
        int64_t n = 1;
        for (int64_t a = 0; a < *out_rank; a++) n *= out_shape[a];
        y = (float *)calloc((size_t)(n > 0 ? n : 1), sizeof(float));
        int64_t rows = 0, cols = 0, dtype = 0;
        if (mojolearn_result_get(result, "y", y, n * (int64_t)sizeof(float), MOJOLEARN_DTYPE_F32, &rows, &cols,
                                 &dtype) != 0) {
            free(y);
            y = NULL;
        } else {
            *count = n;
        }
    }
    mojolearn_result_free(result);
    return y;
}

static int64_t nncnn_noargs(int64_t family, int64_t state, int64_t q) {
    return nncnn_call(family, state, q, 0, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL,
                      NULL, NULL);
}

/* an attribute block as float32 (n words); returns its word count (0: None) */
static int64_t nncnn_block(int64_t family, int64_t state, int64_t block, float *dst, int64_t cap) {
    int64_t rows = 0, cols = 0, dtype = 0;
    int64_t rc = mojolearn_member_export(family, state, block, 0, dst, cap * (int64_t)sizeof(float), &rows, &cols,
                                         &dtype, NULL, NULL);
    CHECK(rc == 0, "export of block %lld: %s", (long long)block, last_error());
    return rc == 0 ? rows * cols : 0;
}

static int64_t nncnn_prod(const int64_t *shape, int rank) {
    int64_t n = 1;
    for (int i = 0; i < rank; i++) n *= shape[i];
    return n;
}

/* ---- the oracle fixture reader (tools/oracle/oracle_fixture.py's grammar, version 1: the records a CNN file uses) */

enum { NNCNN_MAX_WORDS = 40, NNCNN_MAX_SLOTS = 8 };

typedef struct {
    char name[64];
    char op[32];
    int n_words;
    char word_names[NNCNN_MAX_WORDS][24];
    int64_t word_values[NNCNN_MAX_WORDS];
    int n_floats;
    char float_names[4][24];
    double float_values[4];
    int n_in;
    int64_t in_count[NNCNN_MAX_SLOTS];
    float *in[NNCNN_MAX_SLOTS];
    int n_out;
    int64_t out_count[NNCNN_MAX_SLOTS];
    double out_rtol[NNCNN_MAX_SLOTS], out_atol[NNCNN_MAX_SLOTS];
    double *out[NNCNN_MAX_SLOTS];
} nncnn_case;

static double nncnn_f64(int64_t bits) {
    double d;
    memcpy(&d, &bits, sizeof d);
    return d;
}

static float nncnn_f32(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static void nncnn_skip_line(FILE *f) {
    int c;
    while ((c = fgetc(f)) != EOF && c != '\n') {
    }
}

static void nncnn_case_free(nncnn_case *c) {
    for (int i = 0; i < c->n_in; i++) free(c->in[i]);
    for (int i = 0; i < c->n_out; i++) free(c->out[i]);
    memset(c, 0, sizeof *c);
}

/* the next case of the file into *c (freed first); 0 at the end of the file */
static int nncnn_next(FILE *f, nncnn_case *c) {
    char key[64];
    nncnn_case_free(c);
    int in_case = 0;
    while (fscanf(f, "%63s", key) == 1) {
        if (strcmp(key, "case") == 0) {
            if (fscanf(f, "%63s", c->name) != 1) return 0;
            in_case = 1;
        } else if (!in_case) {
            nncnn_skip_line(f);
        } else if (strcmp(key, "op") == 0) {
            if (fscanf(f, "%31s", c->op) != 1) return 0;
        } else if (strcmp(key, "word") == 0 && c->n_words < NNCNN_MAX_WORDS) {
            long long v = 0;
            if (fscanf(f, "%23s %lld", c->word_names[c->n_words], &v) != 2) return 0;
            c->word_values[c->n_words++] = (int64_t)v;
        } else if (strcmp(key, "float") == 0 && c->n_floats < 4) {
            long long bits = 0;
            if (fscanf(f, "%23s %lld", c->float_names[c->n_floats], &bits) != 2) return 0;
            c->float_values[c->n_floats++] = nncnn_f64((int64_t)bits);
        } else if (strcmp(key, "in") == 0 && c->n_in < NNCNN_MAX_SLOTS) {
            long long count = 0, stride = 0;
            if (fscanf(f, "%lld %lld", &count, &stride) != 2) return 0;
            float *v = (float *)malloc(sizeof(float) * (size_t)(count > 0 ? count : 1));
            for (long long i = 0; i < count; i++) {
                unsigned long bits = 0;
                if (fscanf(f, "%lu", &bits) != 1) return 0;
                v[i] = nncnn_f32((uint32_t)bits);
            }
            c->in_count[c->n_in] = count;
            c->in[c->n_in++] = v;
        } else if (strcmp(key, "out") == 0 && c->n_out < NNCNN_MAX_SLOTS) {
            long long count = 0, stride = 0, rtol = 0, atol = 0;
            char mode[16];
            if (fscanf(f, "%lld %lld %15s %lld %lld", &count, &stride, mode, &rtol, &atol) != 5) return 0;
            double *v = (double *)malloc(sizeof(double) * (size_t)(count > 0 ? count : 1));
            for (long long i = 0; i < count; i++) {
                long long bits = 0;
                if (fscanf(f, "%lld", &bits) != 1) return 0;
                v[i] = nncnn_f64((int64_t)bits);
            }
            c->out_count[c->n_out] = count;
            c->out_rtol[c->n_out] = nncnn_f64((int64_t)rtol);
            c->out_atol[c->n_out] = nncnn_f64((int64_t)atol);
            c->out[c->n_out++] = v;
        } else if (strcmp(key, "end") == 0) {
            return 1;
        } else {
            nncnn_skip_line(f);
        }
    }
    return 0;
}

static int64_t nncnn_word(const nncnn_case *c, const char *name, int64_t fallback) {
    for (int i = 0; i < c->n_words; i++)
        if (strcmp(c->word_names[i], name) == 0) return c->word_values[i];
    return fallback;
}

static double nncnn_real(const nncnn_case *c, const char *name, double fallback) {
    for (int i = 0; i < c->n_floats; i++)
        if (strcmp(c->float_names[i], name) == 0) return c->float_values[i];
    return fallback;
}

/* output slot k of the case against `got` (count words) at the slot's tolerance */
static void nncnn_compare(const char *file, const nncnn_case *c, int k, const float *got, int64_t count) {
    if (k >= c->n_out) return;
    CHECK(count == c->out_count[k], "%s %s slot %d: %lld values, the fixture has %lld", file, c->name, k,
          (long long)count, (long long)c->out_count[k]);
    if (count != c->out_count[k]) return;
    int bad = 0;
    for (int64_t i = 0; i < count; i++) {
        double g = (double)got[i], w = c->out[k][i];
        int ok = (isnan(g) && isnan(w)) || fabs(g - w) <= c->out_atol[k] + c->out_rtol[k] * fabs(w);
        if (!ok && bad++ < 3)
            CHECK(0, "%s %s slot %d word %lld: %.9g, the fixture %.9g", file, c->name, k, (long long)i, g, w);
    }
}

/* ---- construction by name: up to 12 values */

typedef struct {
    int n;
    const char *keys[12];
    int64_t kinds[12];
    double numbers[12];
    int64_t integers[12];
    const char *texts[12];
    const double *tuples[12];
    double pairs[12][2];
} nncnn_args;

static void nncnn_int(nncnn_args *a, const char *key, int64_t v) {
    a->keys[a->n] = key;
    a->kinds[a->n] = MOJOLEARN_VALUE_INT;
    a->numbers[a->n] = (double)v;
    a->integers[a->n] = v;
    a->texts[a->n] = NULL;
    a->tuples[a->n] = NULL;
    a->n++;
}

static void nncnn_float(nncnn_args *a, const char *key, double v) {
    a->keys[a->n] = key;
    a->kinds[a->n] = MOJOLEARN_VALUE_FLOAT;
    a->numbers[a->n] = v;
    a->integers[a->n] = 0;
    a->texts[a->n] = NULL;
    a->tuples[a->n] = NULL;
    a->n++;
}

static void nncnn_bool(nncnn_args *a, const char *key, int v) {
    a->keys[a->n] = key;
    a->kinds[a->n] = MOJOLEARN_VALUE_BOOL;
    a->numbers[a->n] = v ? 1.0 : 0.0;
    a->integers[a->n] = v ? 1 : 0;
    a->texts[a->n] = NULL;
    a->tuples[a->n] = NULL;
    a->n++;
}

static void nncnn_none(nncnn_args *a, const char *key) {
    a->keys[a->n] = key;
    a->kinds[a->n] = MOJOLEARN_VALUE_NONE;
    a->numbers[a->n] = 0.0;
    a->integers[a->n] = 0;
    a->texts[a->n] = NULL;
    a->tuples[a->n] = NULL;
    a->n++;
}

static void nncnn_text(nncnn_args *a, const char *key, const char *v) {
    a->keys[a->n] = key;
    a->kinds[a->n] = MOJOLEARN_VALUE_TEXT;
    a->numbers[a->n] = 0.0;
    a->integers[a->n] = 0;
    a->texts[a->n] = v;
    a->tuples[a->n] = NULL;
    a->n++;
}

static void nncnn_pair(nncnn_args *a, const char *key, int64_t x, int64_t y) {
    a->keys[a->n] = key;
    a->kinds[a->n] = MOJOLEARN_VALUE_NUMBERS;
    a->pairs[a->n][0] = (double)x;
    a->pairs[a->n][1] = (double)y;
    a->numbers[a->n] = 0.0;
    a->integers[a->n] = 2;
    a->texts[a->n] = NULL;
    a->tuples[a->n] = a->pairs[a->n];
    a->n++;
}

static int64_t nncnn_new(const char *name, nncnn_args *a, int64_t *family, int64_t *state) {
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(name, a->n, a->keys, a->kinds, a->numbers, a->integers, a->texts, a->tuples,
                                         family, state);
}

/* ---- the oracle cases */

static const char *const NNCNN_MODES[4] = {"zeros", "reflect", "replicate", "circular"};

static void nncnn_conv_case(const char *file, const nncnn_case *c, int one) {
    int64_t n = nncnn_word(c, "N", 1), ch = nncnn_word(c, "C", 1), h = nncnn_word(c, "H", 1), w = nncnn_word(c, "W", 1);
    int64_t oc = nncnn_word(c, "OC", 1), kh = nncnn_word(c, "KH", 1), kw = nncnn_word(c, "KW", 1);
    int64_t groups = nncnn_word(c, "GROUPS", 1), bias = nncnn_word(c, "BIAS", 1), mode = nncnn_word(c, "MODE", 0);
    nncnn_args a;
    memset(&a, 0, sizeof a);
    nncnn_int(&a, "in_channels", ch);
    nncnn_int(&a, "out_channels", oc);
    if (one) {
        nncnn_int(&a, "kernel_size", kw);
        nncnn_int(&a, "stride", nncnn_word(c, "SW", 1));
        nncnn_int(&a, "dilation", nncnn_word(c, "DW", 1));
        if (nncnn_word(c, "SAME", 0)) nncnn_text(&a, "padding", "same");
        else nncnn_int(&a, "padding", nncnn_word(c, "PL", 0));
    } else {
        nncnn_pair(&a, "kernel_size", kh, kw);
        nncnn_pair(&a, "stride", nncnn_word(c, "SH", 1), nncnn_word(c, "SW", 1));
        nncnn_pair(&a, "dilation", nncnn_word(c, "DH", 1), nncnn_word(c, "DW", 1));
        if (nncnn_word(c, "SAME", 0)) nncnn_text(&a, "padding", "same");
        else nncnn_pair(&a, "padding", nncnn_word(c, "PT", 0), nncnn_word(c, "PL", 0));
    }
    nncnn_int(&a, "groups", groups);
    nncnn_bool(&a, "bias", (int)bias);
    nncnn_text(&a, "padding_mode", NNCNN_MODES[mode & 3]);
    int64_t fam, st;
    int64_t rc = nncnn_new(one ? "Conv1d" : "Conv2d", &a, &fam, &st);
    CHECK(rc == 0, "%s %s: construction: %s", file, c->name, last_error());
    if (rc != 0) return;
    /* set_weights(weight, bias) */
    {
        int64_t ws4[4] = {oc, ch / groups, kh, kw}, ws3[3] = {oc, ch / groups, kw}, bs[1] = {oc};
        const void *arrays[2] = {c->in[1], c->in[2]};
        int64_t ranks[2] = {one ? 3 : 4, 1};
        const int64_t *shapes[2] = {one ? ws3 : ws4, bs};
        int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
        OK(nncnn_call(fam, st, NNCNN_Q_SET_WEIGHTS, 0, NULL, NULL, NULL, bias ? 2 : 1, NULL, arrays, ranks, shapes,
                      dtypes, 0, NULL, NULL, NULL, NULL, NULL));
    }
    int64_t xs4[4] = {n, ch, h, w}, xs3[3] = {n, ch, w};
    float *dx = (float *)calloc((size_t)(n * ch * h * w), sizeof(float));
    /* the forward into a RESULT (the layer decides its shape); the fixture's slot is compared word for word */
    int64_t yrank = 0, ycount = 0, ys[8] = {0};
    float *y = nncnn_forward_any(fam, st, c->in[0], one ? 3 : 4, one ? xs3 : xs4, &yrank, ys, &ycount);
    rc = y == NULL;
    CHECK(rc == 0, "%s %s: forward: %s", file, c->name, last_error());
    CHECK(rc != 0 || yrank == (one ? 3 : 4), "%s %s: the forward's rank is %lld", file, c->name, (long long)yrank);
    if (rc == 0) {
        nncnn_compare(file, c, 0, y, ycount);
        rc = nncnn_unary(fam, st, NNCNN_Q_BACKWARD, c->in[3], yrank, ys, dx, one ? 3 : 4, one ? xs3 : xs4);
        CHECK(rc == 0, "%s %s: backward: %s", file, c->name, last_error());
        if (rc == 0) {
            nncnn_compare(file, c, 1, dx, n * ch * h * w);
            int64_t wcount = oc * (ch / groups) * kh * kw;
            float *g = (float *)calloc((size_t)(wcount + oc), sizeof(float));
            int64_t got = nncnn_block(fam, st, MOJOLEARN_BLOCK_FAMILY + 2, g, wcount);
            nncnn_compare(file, c, 2, g, got);
            if (bias) {
                got = nncnn_block(fam, st, MOJOLEARN_BLOCK_FAMILY + 3, g, oc);
                nncnn_compare(file, c, 3, g, got);
            }
            free(g);
        }
    }
    free(y);
    free(dx);
    mojolearn_member_free(fam, st);
}

static void nncnn_pool_case(const char *file, const nncnn_case *c, const char *cls, int one, int maxed) {
    int64_t n = nncnn_word(c, "N", 1), ch = nncnn_word(c, "C", 1), h = nncnn_word(c, "H", 1), w = nncnn_word(c, "W", 1);
    nncnn_args a;
    memset(&a, 0, sizeof a);
    if (one) {
        nncnn_int(&a, "kernel_size", nncnn_word(c, "KW", 1));
        nncnn_int(&a, "stride", nncnn_word(c, "SW", 1));
        nncnn_int(&a, "padding", nncnn_word(c, "PW", 0));
        if (maxed) nncnn_int(&a, "dilation", nncnn_word(c, "DW", 1));
    } else {
        nncnn_pair(&a, "kernel_size", nncnn_word(c, "KH", 1), nncnn_word(c, "KW", 1));
        nncnn_pair(&a, "stride", nncnn_word(c, "SH", 1), nncnn_word(c, "SW", 1));
        nncnn_pair(&a, "padding", nncnn_word(c, "PH", 0), nncnn_word(c, "PW", 0));
        if (maxed) nncnn_pair(&a, "dilation", nncnn_word(c, "DH", 1), nncnn_word(c, "DW", 1));
    }
    nncnn_bool(&a, "ceil_mode", (int)nncnn_word(c, "CEIL", 0));
    if (!maxed) nncnn_bool(&a, "count_include_pad", (int)nncnn_word(c, "INCLUDE_PAD", 1));
    if (!maxed && !one) {
        if (nncnn_word(c, "DIVISOR", 0)) nncnn_int(&a, "divisor_override", nncnn_word(c, "DIVISOR", 0));
        else nncnn_none(&a, "divisor_override");
    }
    int64_t fam, st;
    int64_t rc = nncnn_new(cls, &a, &fam, &st);
    CHECK(rc == 0, "%s %s: construction: %s", file, c->name, last_error());
    if (rc != 0) return;
    int64_t xs4[4] = {n, ch, h, w}, xs3[3] = {n, ch, w};
    float *dx = (float *)calloc((size_t)(n * ch * h * w), sizeof(float));
    int64_t yrank = 0, ycount = 0, ys[8] = {0};
    float *y = nncnn_forward_any(fam, st, c->in[0], one ? 3 : 4, one ? xs3 : xs4, &yrank, ys, &ycount);
    rc = y == NULL;
    CHECK(rc == 0, "%s %s: forward: %s", file, c->name, last_error());
    if (rc == 0) {
        nncnn_compare(file, c, 0, y, ycount);
        CHECK(c->in_count[1] == ycount, "%s %s: the fixture's gradient holds %lld values, the forward %lld", file,
              c->name, (long long)c->in_count[1], (long long)ycount);
        rc = nncnn_unary(fam, st, NNCNN_Q_BACKWARD, c->in[1], yrank, ys, dx, one ? 3 : 4, one ? xs3 : xs4);
        CHECK(rc == 0, "%s %s: backward: %s", file, c->name, last_error());
        if (rc == 0) nncnn_compare(file, c, 1, dx, n * ch * h * w);
    }
    free(y);
    free(dx);
    mojolearn_member_free(fam, st);
}

static void nncnn_adaptive_case(const char *file, const nncnn_case *c, int maxed) {
    int64_t n = nncnn_word(c, "N", 1), ch = nncnn_word(c, "C", 1), h = nncnn_word(c, "H", 1), w = nncnn_word(c, "W", 1);
    int64_t oh = nncnn_word(c, "OH", 1), ow = nncnn_word(c, "OW", 1);
    nncnn_args a;
    memset(&a, 0, sizeof a);
    nncnn_pair(&a, "output_size", oh, ow);
    int64_t fam, st;
    int64_t rc = nncnn_new(maxed ? "AdaptiveMaxPool2d" : "AdaptiveAvgPool2d", &a, &fam, &st);
    CHECK(rc == 0, "%s %s: construction: %s", file, c->name, last_error());
    if (rc != 0) return;
    int64_t xs[4] = {n, ch, h, w}, ys[4] = {n, ch, oh, ow};
    float *y = (float *)calloc((size_t)(n * ch * oh * ow), sizeof(float));
    float *dx = (float *)calloc((size_t)(n * ch * h * w), sizeof(float));
    rc = nncnn_unary(fam, st, NNCNN_Q_FORWARD, c->in[0], 4, xs, y, 4, ys);
    CHECK(rc == 0, "%s %s: forward: %s", file, c->name, last_error());
    if (rc == 0) {
        nncnn_compare(file, c, 0, y, n * ch * oh * ow);
        rc = nncnn_unary(fam, st, NNCNN_Q_BACKWARD, c->in[1], 4, ys, dx, 4, xs);
        CHECK(rc == 0, "%s %s: backward: %s", file, c->name, last_error());
        if (rc == 0) nncnn_compare(file, c, 1, dx, n * ch * h * w);
    }
    free(y);
    free(dx);
    mojolearn_member_free(fam, st);
}

static void nncnn_bn_case(const char *file, const nncnn_case *c, int one) {
    int64_t n = nncnn_word(c, "N", 1), ch = nncnn_word(c, "C", 1), hw = nncnn_word(c, "HW", 1);
    nncnn_args a;
    memset(&a, 0, sizeof a);
    nncnn_int(&a, "num_features", ch);
    if (nncnn_word(c, "HAS_MOMENTUM", 1)) nncnn_float(&a, "momentum", nncnn_real(c, "MOMENTUM", 0.1));
    else nncnn_none(&a, "momentum");
    int64_t fam, st;
    int64_t rc = nncnn_new(one ? "BatchNorm1d" : "BatchNorm2d", &a, &fam, &st);
    CHECK(rc == 0, "%s %s: construction: %s", file, c->name, last_error());
    if (rc != 0) return;
    /* load_state_dict: gamma, beta, the running statistics, the counter 0 */
    {
        int64_t zero = 0;
        int64_t cs[1] = {ch};
        const char *keys[5] = {"weight", "bias", "running_mean", "running_var", "num_batches_tracked"};
        const void *arrays[5] = {c->in[1], c->in[2], c->in[3], c->in[4], &zero};
        int64_t ranks[5] = {1, 1, 1, 1, 0};
        const int64_t *shapes[5] = {cs, cs, cs, cs, NULL};
        int64_t dtypes[5] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32,
                             MOJOLEARN_DTYPE_I64};
        OK(nncnn_call(fam, st, NNCNN_Q_LOAD_STATE_DICT, 0, NULL, NULL, NULL, 5, keys, arrays, ranks, shapes, dtypes, 0,
                      NULL, NULL, NULL, NULL, NULL));
    }
    if (!nncnn_word(c, "TRAINING", 1)) OK(nncnn_noargs(fam, st, NNCNN_Q_EVAL));
    int64_t xs3[3] = {n, ch, hw}, xs2[2] = {n, ch};
    int rank = hw == 1 ? 2 : 3;
    int64_t count = n * ch * hw;
    float *y = (float *)calloc((size_t)count, sizeof(float));
    float *dx = (float *)calloc((size_t)count, sizeof(float));
    rc = nncnn_unary(fam, st, NNCNN_Q_FORWARD, c->in[0], rank, rank == 2 ? xs2 : xs3, y, rank,
                     rank == 2 ? xs2 : xs3);
    CHECK(rc == 0, "%s %s: forward: %s", file, c->name, last_error());
    if (rc == 0) {
        nncnn_compare(file, c, 0, y, count);
        rc = nncnn_unary(fam, st, NNCNN_Q_BACKWARD, c->in[5], rank, rank == 2 ? xs2 : xs3, dx, rank,
                         rank == 2 ? xs2 : xs3);
        CHECK(rc == 0, "%s %s: backward: %s", file, c->name, last_error());
        if (rc == 0) {
            nncnn_compare(file, c, 1, dx, count);
            float *v = (float *)calloc((size_t)ch, sizeof(float));
            /* slots 2 .. 5: grad_weight_, grad_bias_, running_mean_, running_var_ (blocks FAMILY+4, +5, +2, +3) */
            int64_t blocks[4] = {MOJOLEARN_BLOCK_FAMILY + 4, MOJOLEARN_BLOCK_FAMILY + 5, MOJOLEARN_BLOCK_FAMILY + 2,
                                 MOJOLEARN_BLOCK_FAMILY + 3};
            for (int k = 0; k < 4; k++) {
                int64_t got = nncnn_block(fam, st, blocks[k], v, ch);
                nncnn_compare(file, c, 2 + k, v, got);
            }
            free(v);
        }
    }
    free(y);
    free(dx);
    mojolearn_member_free(fam, st);
}

static void nncnn_oracle_file(const char *stem) {
    char path[256];
    snprintf(path, sizeof path, "src/checks/oracle_fixtures/cnn/%s.oracle", stem);
    FILE *f = fopen(path, "r");
    CHECK(f != NULL, "the oracle fixture %s is missing (the smoke runs from the repository root)", path);
    if (!f) return;
    nncnn_case c;
    memset(&c, 0, sizeof c);
    int cases = 0;
    while (nncnn_next(f, &c)) {
        cases++;
        if (strcmp(c.op, "CONV") == 0) nncnn_conv_case(stem, &c, strcmp(stem, "Conv1d") == 0);
        else if (strcmp(c.op, "BN") == 0) nncnn_bn_case(stem, &c, strcmp(stem, "BatchNorm1d") == 0);
        else if (strncmp(c.op, "ADAPTIVE", 8) == 0) nncnn_adaptive_case(stem, &c, strcmp(c.op, "ADAPTIVE_MAX") == 0);
        else nncnn_pool_case(stem, &c, stem, strstr(stem, "1d") != NULL, strcmp(c.op, "MAX") == 0);
    }
    nncnn_case_free(&c);
    fclose(f);
    CHECK(cases > 0, "%s: no case read", path);
}

static void nncnn_oracle_case(void) {
    const char *stems[10] = {"Conv2d", "Conv1d", "MaxPool2d", "AvgPool2d", "MaxPool1d", "AvgPool1d",
                             "AdaptiveAvgPool2d", "AdaptiveMaxPool2d", "BatchNorm2d", "BatchNorm1d"};
    for (int i = 0; i < 10; i++) nncnn_oracle_file(stems[i]);
}

/* ---- Dropout2d: properties of _cnn_layers.py :522-530 */

static void nncnn_dropout_case(void) {
    enum { N = 2, C = 16, H = 3, W = 3, COUNT = N * C * H * W };
    static float x[COUNT], y[COUNT], y2[COUNT], dx[COUNT], g[COUNT], mask[COUNT];
    for (int i = 0; i < COUNT; i++) {
        x[i] = 1.0f + (float)(i % 7);
        g[i] = 0.5f + (float)(i % 5);
    }
    nncnn_args a;
    memset(&a, 0, sizeof a);
    nncnn_float(&a, "p", 0.5);
    nncnn_int(&a, "random_state", 3);
    int64_t fam, st;
    OK(nncnn_new("Dropout2d", &a, &fam, &st));
    if (st == 0) return;
    int64_t shape[4] = {N, C, H, W};
    OK(nncnn_unary(fam, st, NNCNN_Q_FORWARD, x, 4, shape, y, 4, shape));
    int zeroed = 0, kept = 0;
    for (int ch = 0; ch < N * C; ch++) {
        int zeros = 0, scaled = 0;
        for (int k = 0; k < H * W; k++) {
            int at = ch * H * W + k;
            if (y[at] == 0.0f) zeros++;
            else if (fabsf(y[at] - 2.0f * x[at]) <= 1e-6f * fabsf(x[at])) scaled++;
        }
        CHECK(zeros == H * W || scaled == H * W, "Dropout2d: channel %d is neither zeroed nor scaled by 1 / (1 - p)", ch);
        if (zeros == H * W) zeroed++;
        else kept++;
    }
    CHECK(zeroed > 0 && kept > 0, "Dropout2d(p=0.5) over 32 channels zeroed %d and kept %d", zeroed, kept);
    OK(nncnn_unary(fam, st, NNCNN_Q_BACKWARD, g, 4, shape, dx, 4, shape));
    int64_t got = nncnn_block(fam, st, MOJOLEARN_BLOCK_FAMILY, mask, COUNT);
    CHECK(got == COUNT, "Dropout2d mask_ holds %lld values", (long long)got);
    for (int i = 0; i < COUNT && got == COUNT; i++)
        if (dx[i] != g[i] * mask[i]) {
            CHECK(0, "Dropout2d backward word %d: %g, grad_out * mask_ %g", i, dx[i], g[i] * mask[i]);
            break;
        }
    OK(nncnn_unary(fam, st, NNCNN_Q_FORWARD, x, 4, shape, y2, 4, shape));
    CHECK(memcmp(y, y2, sizeof y) != 0, "Dropout2d: two training forwards drew the same mask (the call counter)");
    OK(nncnn_noargs(fam, st, NNCNN_Q_EVAL));
    OK(nncnn_unary(fam, st, NNCNN_Q_FORWARD, x, 4, shape, y2, 4, shape));
    CHECK(memcmp(x, y2, sizeof x) == 0, "Dropout2d.eval() forward is not the identity");
    mojolearn_member_free(fam, st);
}

/* ---- BasicBlock: zero convolution weights make it relu(x) (torchvision's block, batch norms of zero are zero) */

static void nncnn_block_case(void) {
    enum { N = 2, C = 3, H = 4, W = 4, COUNT = N * C * H * W, CW = C * C * 9 };
    static float x[COUNT], y[COUNT], g[COUNT], dx[COUNT], zeros[CW], ones[C], nulls[C];
    for (int i = 0; i < COUNT; i++) {
        x[i] = (float)((i * 37 % 17) - 8) / 4.0f;
        g[i] = 1.0f + (float)(i % 3);
    }
    for (int i = 0; i < C; i++) {
        ones[i] = 1.0f;
        nulls[i] = 0.0f;
    }
    nncnn_args a;
    memset(&a, 0, sizeof a);
    nncnn_int(&a, "inplanes", C);
    nncnn_int(&a, "planes", C);
    int64_t fam, st;
    OK(nncnn_new("BasicBlock", &a, &fam, &st));
    if (st == 0) return;
    {
        int64_t zero = 0;
        int64_t ws[4] = {C, C, 3, 3}, cs[1] = {C};
        const char *keys[12] = {"conv1.weight", "bn1.weight", "bn1.bias", "bn1.running_mean", "bn1.running_var",
                                "bn1.num_batches_tracked", "conv2.weight", "bn2.weight", "bn2.bias",
                                "bn2.running_mean", "bn2.running_var", "bn2.num_batches_tracked"};
        const void *arrays[12] = {zeros, ones, nulls, nulls, ones, &zero, zeros, ones, nulls, nulls, ones, &zero};
        int64_t ranks[12] = {4, 1, 1, 1, 1, 0, 4, 1, 1, 1, 1, 0};
        const int64_t *shapes[12] = {ws, cs, cs, cs, cs, NULL, ws, cs, cs, cs, cs, NULL};
        int64_t dtypes[12];
        for (int i = 0; i < 12; i++) dtypes[i] = (i == 5 || i == 11) ? MOJOLEARN_DTYPE_I64 : MOJOLEARN_DTYPE_F32;
        OK(nncnn_call(fam, st, NNCNN_Q_LOAD_STATE_DICT, 0, NULL, NULL, NULL, 12, keys, arrays, ranks, shapes, dtypes,
                      0, NULL, NULL, NULL, NULL, NULL));
    }
    int64_t shape[4] = {N, C, H, W};
    OK(nncnn_unary(fam, st, NNCNN_Q_FORWARD, x, 4, shape, y, 4, shape));
    for (int i = 0; i < COUNT; i++)
        if (y[i] != (x[i] > 0.0f ? x[i] : 0.0f)) {
            CHECK(0, "BasicBlock of zero convolutions: word %d is %g, relu(x) %g", i, y[i], x[i] > 0.0f ? x[i] : 0.0f);
            break;
        }
    OK(nncnn_unary(fam, st, NNCNN_Q_BACKWARD, g, 4, shape, dx, 4, shape));
    for (int i = 0; i < COUNT; i++)
        if (dx[i] != (x[i] > 0.0f ? g[i] : 0.0f)) {
            CHECK(0, "BasicBlock of zero convolutions: dx word %d is %g, g where x > 0 %g", i, dx[i],
                  x[i] > 0.0f ? g[i] : 0.0f);
            break;
        }
    mojolearn_member_free(fam, st);
    /* a strided block: (N, 4, 2, 2) out of (N, 3, 4, 4), and its state_dict's names */
    memset(&a, 0, sizeof a);
    nncnn_int(&a, "inplanes", C);
    nncnn_int(&a, "planes", 4);
    nncnn_int(&a, "stride", 2);
    OK(nncnn_new("BasicBlock", &a, &fam, &st));
    if (st == 0) return;
    static float y2[N * 4 * 2 * 2];
    int64_t oshape[4] = {N, 4, 2, 2};
    OK(nncnn_unary(fam, st, NNCNN_Q_FORWARD, x, 4, shape, y2, 4, oshape));
    int64_t result = 0;
    OK(nncnn_call(fam, st, NNCNN_Q_STATE_DICT, 0, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                  NULL, NULL, &result));
    if (result) {
        const char *names[3] = {"conv1.weight", "downsample.0.weight", "downsample.1.num_batches_tracked"};
        for (int i = 0; i < 3; i++) {
            int64_t rows = 0, cols = 0, dtype = 0;
            CHECK(mojolearn_result_get(result, names[i], NULL, 0, -1, &rows, &cols, &dtype) == 0,
                  "BasicBlock.state_dict has no %s: %s", names[i], last_error());
        }
        mojolearn_result_free(result);
    }
    mojolearn_member_free(fam, st);
}

/* ---- refusals, in the doors' words */

static void nncnn_refusal_case(void) {
    nncnn_args a;
    int64_t fam, st;
    memset(&a, 0, sizeof a);
    nncnn_int(&a, "in_channels", 3);
    nncnn_int(&a, "out_channels", 4);
    nncnn_int(&a, "kernel_size", 3);
    nncnn_int(&a, "groups", 2);
    CHECK(nncnn_new("Conv2d", &a, &fam, &st) != 0, "Conv2d(3, 4, 3, groups=2) was not refused");
    EXPECT_TEXT("ValueError: mojolearn: positive in_channels and out_channels must be divisible by groups");
    memset(&a, 0, sizeof a);
    nncnn_int(&a, "in_channels", 3);
    nncnn_int(&a, "out_channels", 4);
    nncnn_int(&a, "kernel_size", 3);
    OK(nncnn_new("Conv2d", &a, &fam, &st));
    if (st) {
        static float x[2 * 2 * 5 * 5], y[2 * 4 * 3 * 3];
        int64_t xs[4] = {2, 2, 5, 5}, ys[4] = {2, 4, 3, 3};
        CHECK(nncnn_unary(fam, st, NNCNN_Q_FORWARD, x, 4, xs, y, 4, ys) != 0, "a 2-channel input was not refused");
        EXPECT_TEXT("ValueError: mojolearn: input has 2 channels, the layer 3");
        static double x64[2 * 3 * 5 * 5];
        int64_t xs3[4] = {2, 3, 5, 5};
        const void *arrays[1] = {x64};
        int64_t ranks[1] = {4};
        const int64_t *shapes[1] = {xs3};
        int64_t dtypes[1] = {MOJOLEARN_DTYPE_F64};
        void *dsts[1] = {y};
        int64_t dst_ranks[1] = {4};
        const int64_t *dst_shapes[1] = {ys};
        int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_F32};
        CHECK(nncnn_call(fam, st, NNCNN_Q_FORWARD, 0, NULL, NULL, NULL, 1, NULL, arrays, ranks, shapes, dtypes, 1, dsts,
                         dst_ranks, dst_shapes, dst_dtypes, NULL) != 0, "a float64 input was not refused");
        EXPECT_TEXT("TypeError: mojolearn: x must be native float32; convert it yourself so the bits that ran are bits "
                    "you made");
        mojolearn_member_free(fam, st);
    }
    memset(&a, 0, sizeof a);
    nncnn_int(&a, "kernel_size", 2);
    OK(nncnn_new("MaxPool2d", &a, &fam, &st));
    if (st) {
        static float g[8], dx[32];
        int64_t gs[4] = {1, 2, 2, 2}, xs[4] = {1, 2, 4, 4};
        CHECK(nncnn_unary(fam, st, NNCNN_Q_BACKWARD, g, 4, gs, dx, 4, xs) != 0, "a backward before forward ran");
        EXPECT_TEXT("RuntimeError: pool backward requires forward first");
        CHECK(nncnn_unary(fam, st, NNCNN_Q_SET_WEIGHTS, g, 4, gs, dx, 4, xs) != 0, "MaxPool2d.set_weights ran");
        EXPECT_TEXT("AttributeError: 'MaxPool2d' object has no attribute 'set_weights'");
        mojolearn_member_free(fam, st);
    }
}

/* ---- lane nn-cnn2: pin_weights / unpin_weights served; a weight change after a pin reaches the next forward (the
   GPU column re-pins); input_shape read at the row input (as the doors read it); the device checked before the layer's
   arguments; the digest hashes the weights and running statistics, never the gradients, winners, mask or counter */

static int nncnn_digest(int64_t fam, int64_t st, char *text) {
    int64_t length = 0;
    return mojolearn_member_digest(fam, st, text, 65, &length) == 0;
}

static void nncnn_care_case(void) {
    nncnn_args a;
    int64_t fam, st;
    enum { N = 2, C = 2, H = 4, W = 4, OC = 3, XC = N * C * H * W, YC = N * OC * H * W, WC = OC * C * 9 };
    static float x[XC], y1[YC], y2[YC], g[YC], dx[XC], w0[WC], b0[OC];
    for (int i = 0; i < XC; i++) x[i] = (float)((i * 29 % 13) - 6) / 3.0f;
    for (int i = 0; i < YC; i++) g[i] = 0.25f * (float)(1 + i % 4);
    int64_t xs[4] = {N, C, H, W}, ys[4] = {N, OC, H, W};
    memset(&a, 0, sizeof a);
    nncnn_int(&a, "in_channels", C);
    nncnn_int(&a, "out_channels", OC);
    nncnn_int(&a, "kernel_size", 3);
    nncnn_int(&a, "padding", 1);
    OK(nncnn_new("Conv2d", &a, &fam, &st));
    if (st) {
        char d0[65] = {0}, d1[65] = {0};
        int has_digest = nncnn_digest(fam, st, d0);
        OK(nncnn_unary(fam, st, NNCNN_Q_FORWARD, x, 4, xs, y1, 4, ys));
        OK(nncnn_noargs(fam, st, NNCNN_Q_PIN));
        OK(nncnn_unary(fam, st, NNCNN_Q_FORWARD, x, 4, xs, y2, 4, ys));
        CHECK(memcmp(y1, y2, sizeof y1) == 0, "Conv2d: a forward after pin_weights differs from the one before");
        OK(nncnn_unary(fam, st, NNCNN_Q_BACKWARD, g, 4, ys, dx, 4, xs));
        if (has_digest) {
            /* the gradients and the kept input are not hashed (core/member_digest.mojo run records) */
            CHECK(nncnn_digest(fam, st, d1) && strcmp(d0, d1) == 0, "Conv2d: digest_ moved across a forward and backward");
        }
        OK(nncnn_noargs(fam, st, NNCNN_Q_UNPIN));
        /* set_weights(zeros, zeros) after the pin: the next forward runs the new weights (re-pinned on a GPU column) */
        int64_t ws[4] = {OC, C, 3, 3}, bs[1] = {OC};
        const void *arrays[2] = {w0, b0};
        int64_t ranks[2] = {4, 1};
        const int64_t *shapes[2] = {ws, bs};
        int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
        OK(nncnn_noargs(fam, st, NNCNN_Q_PIN));
        OK(nncnn_call(fam, st, NNCNN_Q_SET_WEIGHTS, 0, NULL, NULL, NULL, 2, NULL, arrays, ranks, shapes, dtypes, 0,
                      NULL, NULL, NULL, NULL, NULL));
        OK(nncnn_unary(fam, st, NNCNN_Q_FORWARD, x, 4, xs, y2, 4, ys));
        for (int i = 0; i < YC; i++)
            if (y2[i] != 0.0f) {
                CHECK(0, "Conv2d: after set_weights(0, 0) on pinned weights word %d is %g, not 0", i, y2[i]);
                break;
            }
        if (has_digest) CHECK(nncnn_digest(fam, st, d1) && strcmp(d0, d1) != 0, "Conv2d: digest_ ignores the weights");
        mojolearn_member_free(fam, st);
    }
    /* pin_weights of a layer without weights: Python's AttributeError */
    memset(&a, 0, sizeof a);
    nncnn_int(&a, "kernel_size", 2);
    OK(nncnn_new("MaxPool2d", &a, &fam, &st));
    if (st) {
        static float py[N * C * 2 * 2];
        int64_t ps[4] = {N, C, 2, 2};
        char d0[65] = {0}, d1[65] = {0};
        int has_digest = nncnn_digest(fam, st, d0);
        CHECK(nncnn_noargs(fam, st, NNCNN_Q_PIN) != 0, "MaxPool2d.pin_weights ran");
        EXPECT_TEXT("AttributeError: 'MaxPool2d' object has no attribute 'pin_weights'");
        OK(nncnn_unary(fam, st, NNCNN_Q_FORWARD, x, 4, xs, py, 4, ps));
        /* the winners are a record of the last call, not hashed (WIRING: indices_ a run record) */
        if (has_digest) CHECK(nncnn_digest(fam, st, d1) && strcmp(d0, d1) == 0, "MaxPool2d: digest_ hashed indices_");
        mojolearn_member_free(fam, st);
    }
    /* Dropout2d: two training forwards move calls_ and the mask, never digest_ (calls_ is training_digest_'s) */
    memset(&a, 0, sizeof a);
    nncnn_float(&a, "p", 0.5);
    nncnn_int(&a, "random_state", 7);
    OK(nncnn_new("Dropout2d", &a, &fam, &st));
    if (st) {
        static float dy[XC];
        char d0[65] = {0}, d1[65] = {0};
        int has_digest = nncnn_digest(fam, st, d0);
        OK(nncnn_unary(fam, st, NNCNN_Q_FORWARD, x, 4, xs, dy, 4, xs));
        OK(nncnn_unary(fam, st, NNCNN_Q_FORWARD, x, 4, xs, dy, 4, xs));
        if (has_digest)
            CHECK(nncnn_digest(fam, st, d1) && strcmp(d0, d1) == 0, "Dropout2d: digest_ hashed the mask or calls_");
        mojolearn_member_free(fam, st);
    }
    /* BasicBlock: two blocks of other seeds have other digests (the sublayers' weights are hashed) */
    {
        int64_t f1, s1, f2, s2;
        memset(&a, 0, sizeof a);
        nncnn_int(&a, "inplanes", C);
        nncnn_int(&a, "planes", C);
        nncnn_int(&a, "random_state", 1);
        OK(nncnn_new("BasicBlock", &a, &f1, &s1));
        memset(&a, 0, sizeof a);
        nncnn_int(&a, "inplanes", C);
        nncnn_int(&a, "planes", C);
        nncnn_int(&a, "random_state", 2);
        OK(nncnn_new("BasicBlock", &a, &f2, &s2));
        char d1[65] = {0}, d2[65] = {0};
        if (s1 && s2 && nncnn_digest(f1, s1, d1) && nncnn_digest(f2, s2, d2))
            CHECK(strcmp(d1, d2) != 0, "BasicBlock: digest_ of two seeds is one (the sublayers' weights are not hashed)");
        if (s1) mojolearn_member_free(f1, s1);
        if (s2) mojolearn_member_free(f2, s2);
    }
    /* input_shape is read at the row input's reshape, as the doors read it (conv door `_rows`, bn door `_bn_rows`) */
    memset(&a, 0, sizeof a);
    nncnn_int(&a, "in_channels", C);
    nncnn_int(&a, "out_channels", OC);
    nncnn_int(&a, "kernel_size", 3);
    nncnn_int(&a, "input_shape", 5);
    OK(nncnn_new("Conv2d", &a, &fam, &st));
    if (st) {
        static float rows[N * C * H * W], out[YC];
        int64_t rs[2] = {N, C * H * W}, os[2] = {N, OC * 2 * 2};
        CHECK(nncnn_unary(fam, st, NNCNN_Q_TRANSFORM, rows, 2, rs, out, 2, os) != 0,
              "Conv2d(input_shape=5).transform of rows ran");
        EXPECT_TEXT("TypeError: object of type 'int' has no len()");
        mojolearn_member_free(fam, st);
    }
    memset(&a, 0, sizeof a);
    nncnn_int(&a, "num_features", C);
    nncnn_int(&a, "input_shape", 5);
    OK(nncnn_new("BatchNorm2d", &a, &fam, &st));
    if (st) {
        static float rows[N * C * H * W], out[N * C * H * W];
        int64_t rs[2] = {N, C * H * W};
        CHECK(nncnn_unary(fam, st, NNCNN_Q_TRANSFORM, rows, 2, rs, out, 2, rs) != 0,
              "BatchNorm2d(input_shape=5).transform of rows ran");
        EXPECT_TEXT("TypeError: 'int' object is not iterable");
        mojolearn_member_free(fam, st);
    }
    /* the device is checked before the layer's arguments (the doors' `xcnn_device_word` first): the other column's
       device on a layer whose groups are also wrong is refused as a device */
    {
        int64_t device = -1;
        OK(mojolearn_core_column(&device, NULL, NULL));
        memset(&a, 0, sizeof a);
        nncnn_int(&a, "in_channels", 3);
        nncnn_int(&a, "out_channels", 4);
        nncnn_int(&a, "kernel_size", 3);
        nncnn_int(&a, "groups", 2);
        nncnn_text(&a, "device", device == MOJOLEARN_DEVICE_CPU ? "gpu" : "cpu");
        CHECK(nncnn_new("Conv2d", &a, &fam, &st) != 0, "Conv2d(groups=2, device=<the other column>) was not refused");
        CHECK(strstr(last_error(), "device") != NULL && strstr(last_error(), "divisible by groups") == NULL,
              "Conv2d: the device was not checked first: %s", last_error());
        if (st) mojolearn_member_free(fam, st);
    }
}

static void smoke_p3nncnn(void) {
    nncnn_oracle_case();
    nncnn_dropout_case();
    nncnn_block_case();
    nncnn_refusal_case();
    nncnn_care_case();
}

#endif

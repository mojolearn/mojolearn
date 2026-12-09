/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3nn3.h: the NN_BLOCK family (65) through the C library (lane NN3, pass 3 wave 2, 2026-12-07):
 * Mamba1Block, Mamba2Block, Mamba3Block, TransformerBlock, their decode sessions and state records. Included by
 * capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part "p3nn3".
 *
 * THE DECIDING TEST (docs/plans/C_LIBRARY_NN_SURFACE.md 14 row NN3): the C results equal the oracle fixtures
 * checks/oracle_fixtures/blocks/Mamba1Block.oracle, Mamba2Block.oracle and TransformerBlock.oracle (torch float64
 * transcriptions; each case's words and input slots drive the C calls, each output slot is compared within its own
 * rtol / atol), read HERE from the files (the format of tools/oracle/oracle_fixture.py, version 1; the reader below is
 * capi/tests/smoke_p3sigspec.h's with sixteen input slots, which the blocks' cases need). The smoke runs from the
 * repository root. Mamba3Block and the decode sessions have no oracle fixture: their cases are the properties the
 * classes' docstrings state (bindings/mojolearn/_mamba_impl.py:508-511 "decoding token by token gives the same bits
 * as prefilling the whole sequence"; :622-626 decode(x) "byte for byte what N calls to step give";
 * bindings/mojolearn/_transformer_impl.py:330-331 "In the identical mode, decoding token by token gives the same
 * bits as one prefill"), asserted bit for bit on an identical library, and the doors' refusal texts (file:line at
 * each case).
 *
 * The forms (core/schema/nn_blocks.json; mamba/nn_block_member.mojo module note): a block is made by name, then its
 * weights go in through load_state_dict (query 4) with a NAMED ARRAY BLOCK (the construction's second call, the
 * schema's "construct_with"); every method is mojolearn_member_call_named op TRANSFORM with flags = query + 1; x is
 * B rows of L * d_model float32 with MOJOLEARN_X_STEPS(L); y comes back in a rank-3 float32 dst; a state argument is
 * an ESTIMATOR value (integers[i] its handle); a new state (allocate_state, decode_session) comes back as [family,
 * handle] in a two-word int64 dst; data outputs (backward's gradients, state_dict) are a RESULT.
 */
#ifndef MOJOLEARN_SMOKE_P3NN3_H
#define MOJOLEARN_SMOKE_P3NN3_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef MOJOLEARN_FAMILY_NN_BLOCK
#define MOJOLEARN_FAMILY_NN_BLOCK 65 /* docs/plans/C_LIBRARY_NN_SURFACE.md 8; the header's line is the wiring lane's */
#endif

enum { NN3_SLOTS = 16, NN3_OUTS = 16, NN3_REC = 24, NN3_NAME = 48 };

enum { NN3_Q_FORWARD = 0, NN3_Q_STEP = 1, NN3_Q_BACKWARD = 2, NN3_Q_STATE_DICT = 3, NN3_Q_LOAD = 4,
       NN3_Q_ALLOCATE = 5, NN3_Q_SESSION = 6, NN3_Q_SESSION_INFO = 8 };
enum { NN3_S_STEP = 0, NN3_S_DECODE = 1, NN3_S_FORWARD = 2, NN3_S_CLOSE = 5 };

/* ---- the oracle fixture reader (version 1, sixteen input slots) -------------------------------------------- */

typedef struct {
    int found;
    int n_words;
    char word_names[NN3_REC][NN3_NAME];
    long long word_values[NN3_REC];
    int n_floats;
    char float_names[NN3_REC][NN3_NAME];
    double float_values[NN3_REC];
    int n_ins;
    long in_count[NN3_SLOTS];
    float *in32[NN3_SLOTS];
    int n_outs;
    long out_count[NN3_OUTS];
    double out_rtol[NN3_OUTS];
    double out_atol[NN3_OUTS];
    double *out_want[NN3_OUTS];
} nn3_case;

static double nn3_bits64(const char *tok) {
    long long bits = strtoll(tok, NULL, 10);
    double v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

static float nn3_bits32(const char *tok) {
    uint32_t bits = (uint32_t)strtoul(tok, NULL, 10);
    float v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

static void nn3_case_free(nn3_case *c) {
    for (int i = 0; i < c->n_ins; i++) free(c->in32[i]);
    for (int i = 0; i < c->n_outs; i++) free(c->out_want[i]);
    memset(c, 0, sizeof *c);
}

/* strtok_r's semantics in ISO C (capi/tests/smoke_p3sigspec.h p3ss_tok: the smoke builds with -std=c11) */
static char *nn3_tok(char *s, const char *delim, char **save) {
    char *p = s ? s : *save;
    if (!p) return NULL;
    p += strspn(p, delim);
    if (*p == '\0') {
        *save = p;
        return NULL;
    }
    char *end = p + strcspn(p, delim);
    if (*end != '\0') *end++ = '\0';
    *save = end;
    return p;
}

static int nn3_case_read(const char *path, const char *name, nn3_case *c) {
    memset(c, 0, sizeof *c);
    FILE *f = fopen(path, "rb");
    CHECK(f != NULL, "oracle fixture %s cannot be opened (run the smoke from the repository root)", path);
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *text = (char *)malloc((size_t)size + 1);
    if (!text) {
        fclose(f);
        return -1;
    }
    size_t got = fread(text, 1, (size_t)size, f);
    fclose(f);
    text[got] = '\0';
    int active = 0, done = 0;
    char *line = text;
    while (line && *line && !done) {
        char *next = strchr(line, '\n');
        if (next) *next++ = '\0';
        char *save = NULL;
        char *kind = nn3_tok(line, " \t\r", &save);
        if (kind && kind[0] != '#') {
            if (!strcmp(kind, "case")) {
                char *case_name = nn3_tok(NULL, " \t\r", &save);
                active = case_name && !strcmp(case_name, name);
                if (active) c->found = 1;
            } else if (active && !strcmp(kind, "end")) {
                done = 1;
            } else if (active && (!strcmp(kind, "word") || !strcmp(kind, "float"))) {
                char *key = nn3_tok(NULL, " \t\r", &save);
                char *val = nn3_tok(NULL, " \t\r", &save);
                if (key && val && !strcmp(kind, "word") && c->n_words < NN3_REC) {
                    snprintf(c->word_names[c->n_words], NN3_NAME, "%s", key);
                    c->word_values[c->n_words++] = strtoll(val, NULL, 10);
                } else if (key && val && c->n_floats < NN3_REC) {
                    snprintf(c->float_names[c->n_floats], NN3_NAME, "%s", key);
                    c->float_values[c->n_floats++] = nn3_bits64(val);
                }
            } else if (active && !strcmp(kind, "in") && c->n_ins < NN3_SLOTS) {
                long count = strtol(nn3_tok(NULL, " \t\r", &save), NULL, 10);
                (void)nn3_tok(NULL, " \t\r", &save); /* the stride */
                int k = c->n_ins++;
                c->in_count[k] = count;
                c->in32[k] = (float *)malloc(sizeof(float) * (size_t)(count > 0 ? count : 1));
                for (long i = 0; i < count; i++) {
                    char *tok = nn3_tok(NULL, " \t\r", &save);
                    if (!tok) break;
                    c->in32[k][i] = nn3_bits32(tok);
                }
            } else if (active && !strcmp(kind, "out") && c->n_outs < NN3_OUTS) {
                long count = strtol(nn3_tok(NULL, " \t\r", &save), NULL, 10);
                (void)nn3_tok(NULL, " \t\r", &save); /* the stride */
                (void)nn3_tok(NULL, " \t\r", &save); /* the comparison mode: plain in these files */
                int k = c->n_outs++;
                c->out_count[k] = count;
                c->out_rtol[k] = nn3_bits64(nn3_tok(NULL, " \t\r", &save));
                c->out_atol[k] = nn3_bits64(nn3_tok(NULL, " \t\r", &save));
                c->out_want[k] = (double *)malloc(sizeof(double) * (size_t)(count > 0 ? count : 1));
                for (long i = 0; i < count; i++) {
                    char *tok = nn3_tok(NULL, " \t\r", &save);
                    c->out_want[k][i] = tok ? nn3_bits64(tok) : NAN;
                }
            }
        }
        line = next;
    }
    free(text);
    CHECK(c->found, "oracle fixture %s has no case %s", path, name);
    return c->found ? 0 : -1;
}

static long long nn3_word(const nn3_case *c, const char *name, long long fallback) {
    for (int i = 0; i < c->n_words; i++)
        if (!strcmp(c->word_names[i], name)) return c->word_values[i];
    return fallback;
}

static double nn3_float(const nn3_case *c, const char *name, double fallback) {
    for (int i = 0; i < c->n_floats; i++)
        if (!strcmp(c->float_names[i], name)) return c->float_values[i];
    return fallback;
}

static void nn3_compare(const char *what, const nn3_case *c, int out, const float *got, long count) {
    CHECK(out < c->n_outs, "%s: the fixture has no output slot %d", what, out);
    if (out >= c->n_outs) return;
    CHECK(count == c->out_count[out], "%s: %ld values, the fixture's slot %d holds %ld", what, count, out,
          c->out_count[out]);
    if (count != c->out_count[out]) return;
    long bad = 0, first = -1;
    for (long i = 0; i < count; i++) {
        double want = c->out_want[out][i];
        double v = (double)got[i];
        int ok = isnan(want) ? isnan(v) : (isinf(want) ? v == want
                                                       : fabs(v - want) <= c->out_atol[out] + c->out_rtol[out] * fabs(want));
        if (!ok) {
            if (first < 0) first = i;
            bad++;
        }
    }
    CHECK(bad == 0, "%s: %ld of %ld values outside the oracle's tolerance (first at %ld: got %.9g, want %.9g)", what,
          bad, count, first, first >= 0 ? (double)got[first] : 0.0, first >= 0 ? c->out_want[out][first] : 0.0);
}

/* ---- the C calls ----------------------------------------------------------------------------------------- */

static int nn3_identical(void) {
    int64_t device = -1, vendor = -1, mode = -1;
    mojolearn_core_column(&device, &vendor, &mode);
    return mode == 1;
}

static int64_t nn3_new(const char *name, int n, const char *const *keys, const int64_t *kinds, const double *numbers,
                       const int64_t *integers, const double *const *tuples, int64_t *family, int64_t *state) {
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(name, n, n ? keys : NULL, n ? kinds : NULL, n ? numbers : NULL,
                                         n ? integers : NULL, NULL, n ? tuples : NULL, family, state);
}

/* a method by its query: x (B x L x d) and y (backward's grad_output) or none, keywords, a named array block, one
   dst (rank 3 float32 y, or the two int64 words of a new state), *result the RESULT (0: none) */
static int64_t nn3_call(int64_t family, int64_t state, int64_t query, const float *x, int64_t b, int64_t l, int64_t d,
                        const float *y, int nk, const char *const *keys, const int64_t *kinds, const double *numbers,
                        const int64_t *integers, int64_t n_arrays, const char *const *array_keys,
                        const void *const *arrays, const int64_t *ranks, const int64_t *const *shapes, void *dst,
                        int64_t dst_rank, const int64_t *dst_shape, int64_t dst_dtype, int64_t *result) {
    int64_t x_dtype = MOJOLEARN_DTYPE_F32 | MOJOLEARN_X_STEPS(l);
    void *dsts[1] = {dst};
    int64_t dst_ranks[1] = {dst_rank};
    const int64_t *dst_shapes[1] = {dst_shape};
    int64_t dst_dtypes[1] = {dst_dtype};
    int64_t *array_dtypes = NULL;
    int64_t f32_dtypes[24];
    if (n_arrays > 0) {
        for (int64_t i = 0; i < n_arrays && i < 24; i++) f32_dtypes[i] = MOJOLEARN_DTYPE_F32;
        array_dtypes = f32_dtypes;
    }
    double value = 0.0;
    int64_t kept = 0;
    int64_t rc = mojolearn_member_call_named(
        family, state, MOJOLEARN_OP_TRANSFORM, x, x ? b : 0, x ? l * d : 0, x_dtype, y, y ? b : 0, y ? l * d : 0,
        x_dtype, NULL, 0, MOJOLEARN_DTYPE_F32, nk, nk ? keys : NULL, nk ? kinds : NULL, nk ? numbers : NULL,
        nk ? integers : NULL, NULL, NULL, NULL, n_arrays, n_arrays ? array_keys : NULL, n_arrays ? arrays : NULL,
        n_arrays ? ranks : NULL, n_arrays ? shapes : NULL, array_dtypes, dst ? 1 : 0, dst ? dsts : NULL,
        dst ? dst_ranks : NULL, dst ? dst_shapes : NULL, dst ? dst_dtypes : NULL, query + 1, &value, &kept);
    if (result) *result = rc == 0 ? kept : 0;
    else if (kept > 0) mojolearn_result_free(kept);
    return rc;
}

/* y = forward(x[, state]) (state 0: none); query NN3_Q_FORWARD / NN3_Q_STEP, or a session's step / decode */
static int64_t nn3_run(int64_t family, int64_t state, int64_t query, const float *x, int64_t b, int64_t l, int64_t d,
                       int64_t with_state, float *y) {
    const char *keys[1] = {"state"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    double numbers[1] = {0.0};
    int64_t integers[1] = {with_state};
    int64_t shape[3] = {b, l, d};
    return nn3_call(family, state, query, x, b, l, d, NULL, with_state ? 1 : 0, keys, kinds, numbers, integers, 0, NULL,
                    NULL, NULL, NULL, y, 3, shape, MOJOLEARN_DTYPE_F32, NULL);
}

/* a new state of a method's state output (allocate_state, decode_session): its handle (0 refused) */
static int64_t nn3_made(int64_t family, int64_t state, int64_t query, int nk, const char *const *keys,
                        const int64_t *kinds, const int64_t *integers) {
    int64_t words[2] = {-1, 0};
    int64_t shape[1] = {2};
    double numbers[4] = {0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < nk && i < 4; i++) numbers[i] = (double)integers[i];
    int64_t rc = nn3_call(family, state, query, NULL, 0, 0, 0, NULL, nk, keys, kinds, numbers, integers, 0, NULL, NULL,
                          NULL, NULL, words, 1, shape, MOJOLEARN_DTYPE_I64, NULL);
    CHECK(rc == 0, "a state output (query %lld) was refused: %s", (long long)query, last_error());
    if (rc != 0) return 0;
    CHECK(words[0] == MOJOLEARN_FAMILY_NN_BLOCK, "a state output's family is %lld (NN_BLOCK 65)", (long long)words[0]);
    return words[1];
}

static int64_t nn3_allocate(int64_t family, int64_t block, int64_t b, int64_t max_tokens) {
    const char *keys[2] = {"batch_size", "max_tokens"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    int64_t integers[2] = {b, max_tokens};
    return nn3_made(family, block, NN3_Q_ALLOCATE, max_tokens > 0 ? 2 : 1, keys, kinds, integers);
}

static int64_t nn3_session(int64_t family, int64_t block, int64_t state) {
    const char *keys[1] = {"state"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    int64_t integers[1] = {state};
    return nn3_made(family, block, NN3_Q_SESSION, 1, keys, kinds, integers);
}

/* load_state_dict(weights): `count` named float32 arrays. Norms and the Mamba blocks' arrays go as rank 1 (the core
   checks each element count); a Transformer projection ("*_proj.weight") goes as its rank-2 torch shape, (out, d_model)
   and down_proj (d_model, d_ff), d_model the length of input_layernorm.weight: origin/main's door read the
   intermediate size from shape[0] of a rank-2 projection and refused another rank (lane leftovers-a: the rank-1 form
   made the core read 1 row, "gate_proj.weight has the wrong shape") */
static int64_t nn3_load(int64_t family, int64_t state, int count, const char *const *names, float *const *w,
                        const long *n) {
    const void *arrays[24];
    int64_t ranks[24];
    int64_t extents[24][2];
    const int64_t *shapes[24];
    long d = 0;
    for (int i = 0; i < count && i < 24; i++)
        if (strcmp(names[i], "input_layernorm.weight") == 0)
            d = n[i];
    for (int i = 0; i < count && i < 24; i++) {
        arrays[i] = w[i];
        size_t len = strlen(names[i]);
        int proj = d > 0 && len > 12 && strcmp(names[i] + len - 12, "_proj.weight") == 0 && n[i] % d == 0;
        if (proj && strcmp(names[i], "down_proj.weight") == 0) {
            ranks[i] = 2;
            extents[i][0] = d;
            extents[i][1] = n[i] / d;
        } else if (proj) {
            ranks[i] = 2;
            extents[i][0] = n[i] / d;
            extents[i][1] = d;
        } else {
            ranks[i] = 1;
            extents[i][0] = n[i];
        }
        shapes[i] = extents[i];
    }
    return nn3_call(family, state, NN3_Q_LOAD, NULL, 0, 0, 0, NULL, 0, NULL, NULL, NULL, NULL, count, names, arrays,
                    ranks, shapes, NULL, 0, NULL, MOJOLEARN_DTYPE_F32, NULL);
}

static long nn3_attribute(const char *estimator, int64_t state, const char *name, float *dst, long cap) {
    int64_t rows = -1, cols = -1, dtype = -1;
    int64_t rc = mojolearn_estimator_attribute(estimator, state, name, dst, cap * 4, MOJOLEARN_DTYPE_F32, &rows, &cols,
                                               &dtype);
    CHECK(rc == 0, "%s.%s was refused: %s", estimator, name, last_error());
    return rc == 0 ? (long)(rows * (cols > 0 ? cols : 1)) : -1;
}

static long nn3_field(int64_t result, const char *name, float *dst, long cap) {
    int64_t rows = -1, cols = -1, stored = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &stored) != 0) {
        CHECK(0, "RESULT field %s is missing: %s", name, last_error());
        return -1;
    }
    long count = (long)(rows * (cols > 0 ? cols : 1));
    CHECK(count <= cap, "RESULT field %s has %ld values (room for %ld)", name, count, cap);
    if (count > cap || count <= 0) return count;
    OK(mojolearn_result_get(result, name, dst, count * 4, MOJOLEARN_DTYPE_F32, &rows, &cols, &stored));
    return count;
}

/* x[:, t0:t1] of a (B, L, d) buffer, contiguous */
static void nn3_slice(const float *x, int64_t b, int64_t l, int64_t d, int64_t t0, int64_t t1, float *dst) {
    for (int64_t r = 0; r < b; r++) memcpy(dst + r * (t1 - t0) * d, x + (r * l + t0) * d, (size_t)((t1 - t0) * d) * 4);
}

/* dst[:, t0:t1] = part (the inverse of nn3_slice) */
static void nn3_unslice(const float *part, int64_t b, int64_t l, int64_t d, int64_t t0, int64_t t1, float *dst) {
    for (int64_t r = 0; r < b; r++) memcpy(dst + (r * l + t0) * d, part + r * (t1 - t0) * d, (size_t)((t1 - t0) * d) * 4);
}

/* a light deterministic weight (integer arithmetic, no random generator): small values around zero */
static void nn3_ramp(float *w, long n, int salt) {
    for (long k = 0; k < n; k++) w[k] = (float)((int)((k * 37 + salt * 11) % 17) - 8) / 256.0f;
}

static const char *const NN3_M1_NAMES[10] = {"norm.weight", "in_proj.weight", "conv1d.weight", "conv1d.bias",
                                             "x_proj.weight", "dt_proj.weight", "dt_proj.bias", "A_log", "D",
                                             "out_proj.weight"};
static const char *const NN3_M2_NAMES[9] = {"block_norm.weight", "in_proj.weight", "conv1d.weight", "conv1d.bias",
                                            "dt_bias", "A_log", "D", "norm.weight", "out_proj.weight"};
static const char *const NN3_M3_NAMES[9] = {"block_norm.weight", "in_proj.weight", "dt_bias", "B_norm.weight",
                                            "C_norm.weight", "B_bias", "C_bias", "D", "out_proj.weight"};
static const char *const NN3_TF_NAMES[9] = {"input_layernorm.weight", "post_attention_layernorm.weight",
                                            "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
                                            "gate_proj.weight", "up_proj.weight", "down_proj.weight"};

/* a block made by name and loaded with the case's input slots first .. first + count - 1 (the oracle's weights) */
static int64_t nn3_block(const char *name, int nk, const char *const *keys, const int64_t *kinds, const double *numbers,
                         const int64_t *integers, const double *const *tuples, const char *const *names, int count,
                         const nn3_case *c, int first, int64_t *family) {
    int64_t state = 0;
    OK(nn3_new(name, nk, keys, kinds, numbers, integers, tuples, family, &state));
    if (state == 0) return 0;
    float *w[24];
    long n[24];
    for (int i = 0; i < count; i++) {
        w[i] = c->in32[first + i];
        n[i] = c->in_count[first + i];
    }
    OK(nn3_load(*family, state, count, names, w, n));
    return state;
}

/* ---- Mamba1Block: the oracle's forward cases (a state given by its arrays) and backward cases --------------- */

static void nn3_mamba1_forward_case(const char *name) {
    const char *path = "src/checks/oracle_fixtures/blocks/Mamba1Block.oracle";
    nn3_case c;
    if (nn3_case_read(path, name, &c) != 0) return;
    int64_t b = nn3_word(&c, "B", 0), l = nn3_word(&c, "L", 0), d = nn3_word(&c, "DM", 0), family = -1;
    int64_t block = nn3_block("Mamba1Block", 0, NULL, NULL, NULL, NULL, NULL, NN3_M1_NAMES, 10, &c, 1, &family);
    /* the case's state: Mamba1State(conv_window, h) from slots 11 and 12 (ARRAY values: float64 elements) */
    double *conv = (double *)malloc(sizeof(double) * (size_t)c.in_count[11]);
    double *h = (double *)malloc(sizeof(double) * (size_t)c.in_count[12]);
    for (long i = 0; i < c.in_count[11]; i++) conv[i] = c.in32[11][i];
    for (long i = 0; i < c.in_count[12]; i++) h[i] = c.in32[12][i];
    const char *keys[2] = {"conv_window", "h"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_ARRAY};
    double numbers[2] = {4.0, 16.0};
    int64_t integers[2] = {c.in_count[11], c.in_count[12]};
    const double *tuples[2] = {conv, h};
    int64_t sfamily = -1, st = 0;
    OK(nn3_new("Mamba1State", 2, keys, kinds, numbers, integers, tuples, &sfamily, &st));
    float *y = (float *)calloc((size_t)(b * l * d), sizeof(float));
    if (block && st) {
        OK(nn3_run(family, block, NN3_Q_FORWARD, c.in32[0], b, l, d, st, y));
        nn3_compare(name, &c, 0, y, (long)(b * l * d));
        float *buf = (float *)malloc(sizeof(float) * (size_t)c.in_count[12]);
        nn3_compare(name, &c, 1, buf, nn3_attribute("Mamba1State", st, "conv_window", buf, c.in_count[12]));
        nn3_compare(name, &c, 2, buf, nn3_attribute("Mamba1State", st, "h", buf, c.in_count[12]));
        free(buf);
    }
    if (st) mojolearn_member_free(sfamily, st);
    if (block) mojolearn_member_free(family, block);
    free(y);
    free(conv);
    free(h);
    nn3_case_free(&c);
}

/* backward(x, grad_output): the RESULT's "x" and one gradient per weight against the case's outputs */
static void nn3_backward_case(const char *path, const char *name, const char *estimator, const char *const *names,
                              int count, int nk, const char *const *keys, const int64_t *kinds, const double *numbers,
                              const int64_t *integers, int dims_from_case) {
    nn3_case c;
    if (nn3_case_read(path, name, &c) != 0) return;
    int64_t b = nn3_word(&c, "B", 0), l = nn3_word(&c, "L", 0), d = nn3_word(&c, "DM", 0), family = -1;
    int64_t tf_integers[4] = {nn3_word(&c, "NH", 0), nn3_word(&c, "NKV", 0), nn3_word(&c, "HD", 0),
                              nn3_word(&c, "WINDOW", 0)};
    double tf_numbers[4] = {(double)tf_integers[0], (double)tf_integers[1], (double)tf_integers[2],
                            (double)tf_integers[3]};
    int64_t block = dims_from_case
        ? nn3_block(estimator, nk, keys, kinds, tf_numbers, tf_integers, NULL, names, count, &c, 1, &family)
        : nn3_block(estimator, nk, keys, kinds, numbers, integers, NULL, names, count, &c, 1, &family);
    if (block) {
        int64_t result = 0;
        OK(nn3_call(family, block, NN3_Q_BACKWARD, c.in32[0], b, l, d, c.in32[1 + count], 0, NULL, NULL, NULL, NULL, 0,
                    NULL, NULL, NULL, NULL, NULL, 0, NULL, MOJOLEARN_DTYPE_F32, &result));
        if (result) {
            long cap = 1;
            for (int k = 0; k < c.n_outs; k++)
                if (c.out_count[k] > cap) cap = c.out_count[k];
            float *buf = (float *)malloc(sizeof(float) * (size_t)cap);
            char what[160];
            snprintf(what, sizeof what, "%s %s grad x", estimator, name);
            nn3_compare(what, &c, 0, buf, nn3_field(result, "x", buf, cap));
            for (int k = 0; k < count && k + 1 < c.n_outs; k++) {
                snprintf(what, sizeof what, "%s %s grad %s", estimator, name, names[k]);
                nn3_compare(what, &c, k + 1, buf, nn3_field(result, names[k], buf, cap));
            }
            free(buf);
            mojolearn_result_free(result);
        }
        mojolearn_member_free(family, block);
    }
    nn3_case_free(&c);
}

/* ---- Mamba2Block: fresh (y and h_last_), dt_limit, a carried state over two calls, backward ---------------- */

static void nn3_mamba2_case(const char *name) {
    const char *path = "src/checks/oracle_fixtures/blocks/Mamba2Block.oracle";
    nn3_case c;
    if (nn3_case_read(path, name, &c) != 0) return;
    int64_t b = nn3_word(&c, "B", 0), l = nn3_word(&c, "L", 0), d = nn3_word(&c, "DM", 0);
    int64_t l1 = nn3_word(&c, "L1", 0), family = -1;
    double limit[2] = {nn3_float(&c, "DT_LO", 0.0), nn3_float(&c, "DT_HI", INFINITY)};
    const char *keys[1] = {"dt_limit"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_NUMBERS};
    double numbers[1] = {0.0};
    int64_t integers[1] = {2};
    const double *tuples[1] = {limit};
    int64_t block = nn3_block("Mamba2Block", 1, keys, kinds, numbers, integers, tuples, NN3_M2_NAMES, 9, &c, 1, &family);
    float *y = (float *)calloc((size_t)(b * l * d), sizeof(float));
    if (block && l1 == 0) {
        OK(nn3_run(family, block, NN3_Q_FORWARD, c.in32[0], b, l, d, 0, y));
        nn3_compare(name, &c, 0, y, (long)(b * l * d));
        if (c.n_outs > 1) {
            float *h = (float *)malloc(sizeof(float) * (size_t)c.out_count[1]);
            nn3_compare(name, &c, 1, h, nn3_attribute("Mamba2Block", block, "h_last_", h, c.out_count[1]));
            free(h);
        }
    } else if (block) {
        /* forward(x[:, :L1], state) then forward(x[:, L1:], state): the whole sequence's y */
        int64_t st = nn3_allocate(family, block, b, 0);
        float *part = (float *)malloc(sizeof(float) * (size_t)(b * l * d));
        float *got = (float *)malloc(sizeof(float) * (size_t)(b * l * d));
        nn3_slice(c.in32[0], b, l, d, 0, l1, part);
        OK(nn3_run(family, block, NN3_Q_FORWARD, part, b, l1, d, st, got));
        nn3_unslice(got, b, l, d, 0, l1, y);
        nn3_slice(c.in32[0], b, l, d, l1, l, part);
        OK(nn3_run(family, block, NN3_Q_FORWARD, part, b, l - l1, d, st, got));
        nn3_unslice(got, b, l, d, l1, l, y);
        nn3_compare(name, &c, 0, y, (long)(b * l * d));
        free(part);
        free(got);
        if (st) mojolearn_member_free(family, st);
    }
    if (block) mojolearn_member_free(family, block);
    free(y);
    nn3_case_free(&c);
}

/* ---- TransformerBlock: fresh forwards, a cache continued over two calls, backward ------------------------- */

static void nn3_transformer_case(const char *name) {
    const char *path = "src/checks/oracle_fixtures/blocks/TransformerBlock.oracle";
    nn3_case c;
    if (nn3_case_read(path, name, &c) != 0) return;
    int64_t b = nn3_word(&c, "B", 0), l = nn3_word(&c, "L", 0), d = nn3_word(&c, "DM", 0);
    int64_t l1 = nn3_word(&c, "L1", 0), family = -1;
    const char *keys[4] = {"n_heads", "n_kv_heads", "head_dim", "window"};
    int64_t kinds[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    int64_t integers[4] = {nn3_word(&c, "NH", 0), nn3_word(&c, "NKV", 0), nn3_word(&c, "HD", 0),
                           nn3_word(&c, "WINDOW", 0)};
    double numbers[4] = {(double)integers[0], (double)integers[1], (double)integers[2], (double)integers[3]};
    int64_t block = nn3_block("TransformerBlock", 4, keys, kinds, numbers, integers, NULL, NN3_TF_NAMES, 9, &c, 1,
                              &family);
    float *y = (float *)calloc((size_t)(b * l * d), sizeof(float));
    if (block && l1 == 0) {
        OK(nn3_run(family, block, NN3_Q_FORWARD, c.in32[0], b, l, d, 0, y));
        nn3_compare(name, &c, 0, y, (long)(b * l * d));
    } else if (block) {
        int64_t st = nn3_allocate(family, block, b, l);
        float *part = (float *)malloc(sizeof(float) * (size_t)(b * l * d));
        float *got = (float *)malloc(sizeof(float) * (size_t)(b * l * d));
        nn3_slice(c.in32[0], b, l, d, 0, l1, part);
        OK(nn3_run(family, block, NN3_Q_FORWARD, part, b, l1, d, st, got));
        nn3_unslice(got, b, l, d, 0, l1, y);
        nn3_slice(c.in32[0], b, l, d, l1, l, part);
        OK(nn3_run(family, block, NN3_Q_FORWARD, part, b, l - l1, d, st, got));
        nn3_unslice(got, b, l, d, l1, l, y);
        nn3_compare(name, &c, 0, y, (long)(b * l * d));
        free(part);
        free(got);
        if (st) mojolearn_member_free(family, st);
    }
    if (block) mojolearn_member_free(family, block);
    free(y);
    nn3_case_free(&c);
}

/* ---- the properties: decoding equals prefilling (identical), a session's decode equals its steps ----------- */

/* a block of `name` with ramp weights of the given element counts */
static int64_t nn3_ramp_block(const char *name, int nk, const char *const *keys, const int64_t *kinds,
                              const double *numbers, const int64_t *integers, const char *const *names, int count,
                              const long *n, int64_t *family) {
    int64_t state = 0;
    OK(nn3_new(name, nk, keys, kinds, numbers, integers, NULL, family, &state));
    if (state == 0) return 0;
    float *w[24];
    for (int i = 0; i < count; i++) {
        w[i] = (float *)malloc(sizeof(float) * (size_t)n[i]);
        nn3_ramp(w[i], n[i], i);
    }
    /* the norms near one, as a trained block's are */
    for (long k = 0; k < n[0]; k++) w[0][k] += 1.0f;
    OK(nn3_load(*family, state, count, names, w, n));
    for (int i = 0; i < count; i++) free(w[i]);
    return state;
}

static int nn3_same(const float *a, const float *b, long n) { return memcmp(a, b, (size_t)n * 4) == 0; }

/* prefill(x) == forward(x[:, :k], st) ++ step(x[:, k]) ++ ...; session: decode(x) == prefill; refusals */
static void nn3_property(const char *what, int64_t family, int64_t block, int64_t b, int64_t l, int64_t d,
                         int64_t max_tokens, int transformer, int session_ok) {
    long n = (long)(b * l * d);
    float *x = (float *)malloc(sizeof(float) * (size_t)n);
    float *fresh = (float *)calloc((size_t)n, sizeof(float));
    float *carried = (float *)calloc((size_t)n, sizeof(float));
    float *part = (float *)malloc(sizeof(float) * (size_t)n);
    float *got = (float *)malloc(sizeof(float) * (size_t)n);
    for (long k = 0; k < n; k++) x[k] = (float)((int)((k * 29) % 23) - 11) / 16.0f;
    OK(nn3_run(family, block, NN3_Q_FORWARD, x, b, l, d, 0, fresh));
    for (long k = 0; k < n; k++) CHECK(isfinite(fresh[k]), "%s: forward gave a non-finite value at %ld", what, k);
    /* a carried state: the first l - 2 tokens, then two steps */
    int64_t st = nn3_allocate(family, block, b, max_tokens);
    int64_t k0 = l - 2;
    nn3_slice(x, b, l, d, 0, k0, part);
    OK(nn3_run(family, block, NN3_Q_FORWARD, part, b, k0, d, st, got));
    nn3_unslice(got, b, l, d, 0, k0, carried);
    for (int64_t t = k0; t < l; t++) {
        nn3_slice(x, b, l, d, t, t + 1, part);
        OK(nn3_run(family, block, NN3_Q_STEP, part, b, 1, d, st, got));
        nn3_unslice(got, b, l, d, t, t + 1, carried);
    }
    if (nn3_identical())
        CHECK(nn3_same(fresh, carried, n), "%s: forward + steps on a carried state differ from one prefill "
              "(identical mode: the same bits)", what);
    /* a decode session on a fresh state: decode(x) is N steps, the same bits as the prefill (identical) */
    int64_t st2 = nn3_allocate(family, block, b, max_tokens);
    int64_t session = st2 && session_ok ? nn3_session(family, block, st2) : 0;
    if (session) {
        float *decoded = (float *)calloc((size_t)n, sizeof(float));
        OK(nn3_run(family, session, NN3_S_DECODE, x, b, l, d, 0, decoded));
        if (nn3_identical())
            CHECK(nn3_same(fresh, decoded, n), "%s: a session's decode differs from one prefill (identical mode)",
                  what);
        /* the held state is refused by the block while the session is open (the door's words) */
        REFUSED(nn3_run(family, block, NN3_Q_STEP, x, b, 1, d, st2, got), "a state held by an open session");
        OK(nn3_call(family, session, NN3_S_CLOSE, NULL, 0, 0, 0, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL,
                    NULL, NULL, 0, NULL, MOJOLEARN_DTYPE_F32, NULL));
        /* closed twice: nothing; a step on a closed session: refused */
        OK(nn3_call(family, session, NN3_S_CLOSE, NULL, 0, 0, 0, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL,
                    NULL, NULL, 0, NULL, MOJOLEARN_DTYPE_F32, NULL));
        nn3_slice(x, b, l, d, 0, 1, part);
        REFUSED(nn3_run(family, session, NN3_S_STEP, part, b, 1, d, 0, got), "a step on a closed session");
        mojolearn_member_free(family, session);
        free(decoded);
    }
    if (st2 && !session_ok) {
        /* the CPU column has no fixed15_v1 decode session: the door's words (transformer_decode_pyapi_door.mojo:793) */
        const char *keys[1] = {"state"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
        int64_t integers[1] = {st2};
        double numbers[1] = {0.0};
        int64_t words[2] = {-1, 0};
        int64_t shape[1] = {2};
        REFUSED(nn3_call(family, block, NN3_Q_SESSION, NULL, 0, 0, 0, NULL, 1, keys, kinds, numbers, integers, 0, NULL,
                         NULL, NULL, NULL, words, 1, shape, MOJOLEARN_DTYPE_I64, NULL), "a CPU fixed15_v1 session");
        CHECK(strstr(last_error(), "NotImplementedError: TransformerDecodeSession fixed15_v1 needs its GPU resident "
                     "session entry") != NULL, "fixed15 session refusal text: %s", last_error());
    }
    /* a step without a state: the door's words (bindings/neural_block_public_door.mojo:1277) */
    nn3_slice(x, b, l, d, 0, 1, part);
    REFUSED(nn3_run(family, block, NN3_Q_STEP, part, b, 1, d, 0, got), "step without a state");
    (void)transformer;
    if (st2) mojolearn_member_free(family, st2);
    if (st) mojolearn_member_free(family, st);
    free(x);
    free(fresh);
    free(carried);
    free(part);
    free(got);
}

static void nn3_properties(void) {
    int64_t family = -1;
    /* Mamba1Block d_model 8: d_inner 16, dt_rank 1 */
    long m1[10] = {8, 32 * 8, 16 * 4, 16, 33 * 16, 16, 16, 16 * 16, 16, 8 * 16};
    int64_t m1b = nn3_ramp_block("Mamba1Block", 0, NULL, NULL, NULL, NULL, NN3_M1_NAMES, 10, m1, &family);
    if (m1b) {
        nn3_property("Mamba1Block", family, m1b, 2, 6, 8, 0, 0, 1);
        /* load_state_dict(strict=False) and a missing weight: the door's words */
        const char *keys[1] = {"strict"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL};
        double numbers[1] = {0.0};
        int64_t integers[1] = {0};
        float one = 1.0f;
        const void *arrays[1] = {&one};
        const char *names[1] = {"norm.weight"};
        int64_t ranks[1] = {1}, extent = 1;
        const int64_t *shapes[1] = {&extent};
        REFUSED(nn3_call(family, m1b, NN3_Q_LOAD, NULL, 0, 0, 0, NULL, 1, keys, kinds, numbers, integers, 1, names,
                         arrays, ranks, shapes, NULL, 0, NULL, MOJOLEARN_DTYPE_F32, NULL), "load_state_dict(strict=False)");
        EXPECT_TEXT("ValueError: neural block: load_state_dict needs strict=True: the block is rebuilt from one "
                    "complete set of weights (call state_dict(), update it, and load the whole dictionary)");
        REFUSED(nn3_call(family, m1b, NN3_Q_LOAD, NULL, 0, 0, 0, NULL, 0, NULL, NULL, NULL, NULL, 1, names, arrays,
                         ranks, shapes, NULL, 0, NULL, MOJOLEARN_DTYPE_F32, NULL), "load_state_dict missing tensors");
        /* the door's words (bindings/causal_lm_construct_door.mojo:705), after the class word the core prefixes */
        CHECK(strstr(last_error(), "CausalLM: weight dict mismatch; missing block tensor in_proj.weight; the exact key "
                     "set is ('norm.weight', 'in_proj.weight', 'conv1d.weight', 'conv1d.bias', 'x_proj.weight', "
                     "'dt_proj.weight', 'dt_proj.bias', 'A_log', 'D', 'out_proj.weight')") != NULL,
              "missing tensor refusal text: %s", last_error());
        /* state_dict gives back the loaded weights bit for bit */
        int64_t result = 0;
        OK(nn3_call(family, m1b, NN3_Q_STATE_DICT, NULL, 0, 0, 0, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL,
                    NULL, NULL, 0, NULL, MOJOLEARN_DTYPE_F32, &result));
        if (result) {
            float buf[512], want[512];
            long got = nn3_field(result, "in_proj.weight", buf, 512);
            nn3_ramp(want, m1[1], 1);
            CHECK(got == m1[1] && nn3_same(buf, want, m1[1]), "Mamba1Block.state_dict: in_proj.weight differs from "
                  "the loaded weight");
            mojolearn_result_free(result);
        }
        mojolearn_member_free(family, m1b);
    }
    /* Mamba2Block d_model 32: d_inner 64, H 1, CD 320; a d_model of 16 is refused in the door's words */
    long m2[9] = {32, (2 * 64 + 256 + 1) * 32, 320 * 4, 320, 1, 1, 1, 64, 32 * 64};
    int64_t m2b = nn3_ramp_block("Mamba2Block", 0, NULL, NULL, NULL, NULL, NN3_M2_NAMES, 9, m2, &family);
    if (m2b) {
        nn3_property("Mamba2Block", family, m2b, 1, 5, 32, 0, 0, 1);
        long bad[9] = {16, (2 * 32 + 256 + 0) * 16, 288 * 4, 288, 0, 0, 0, 32, 16 * 32};
        float *w[9];
        for (int i = 0; i < 9; i++) w[i] = (float *)calloc((size_t)(bad[i] > 0 ? bad[i] : 1), sizeof(float));
        long one_each[9];
        for (int i = 0; i < 9; i++) one_each[i] = bad[i] > 0 ? bad[i] : 1;
        REFUSED(nn3_load(family, m2b, 9, NN3_M2_NAMES, w, one_each), "Mamba2Block d_model 16");
        CHECK(strstr(last_error(), "CausalLM: Mamba2 d_model must be a multiple of 32") != NULL,
              "Mamba2 d_model refusal text: %s", last_error());  /* bindings/causal_lm_construct_run.mojo:281 */
        for (int i = 0; i < 9; i++) free(w[i]);
        mojolearn_member_free(family, m2b);
    }
    /* Mamba3Block d_model 32: d_inner 64, H 1, d_in_proj 2*64+256+3+32 = 419 */
    long m3[9] = {32, 419 * 32, 1, 128, 128, 128, 128, 1, 32 * 64};
    int64_t m3b = nn3_ramp_block("Mamba3Block", 0, NULL, NULL, NULL, NULL, NN3_M3_NAMES, 9, m3, &family);
    if (m3b) {
        nn3_property("Mamba3Block", family, m3b, 1, 5, 32, 0, 0, 1);
        /* session_info(): None on the CPU column (no prefill session: every field absent); the six counters of the
           block's prefill session on a GPU identical column (bindings/mamba_public_native_door.mojo:331) */
        int64_t info = 0;
        OK(nn3_call(family, m3b, NN3_Q_SESSION_INFO, NULL, 0, 0, 0, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                    NULL, NULL, NULL, 0, NULL, MOJOLEARN_DTYPE_F32, &info));
        int64_t device = -1;
        mojolearn_core_column(&device, NULL, NULL);
        int64_t rows = -1, cols = -1, stored = -1;
        int present = info != 0 && mojolearn_result_get(info, "weight_uploads", NULL, 0, -1, &rows, &cols, &stored) == 0;
        if (device == MOJOLEARN_DEVICE_CPU)
            CHECK(!present, "Mamba3Block.session_info() on the CPU column: want None (no counters)");
        else if (nn3_identical())
            CHECK(present, "Mamba3Block.session_info() on a GPU identical column: want the prefill session's counters");
        if (info > 0) mojolearn_result_free(info);
        mojolearn_member_free(family, m3b);
    }
    /* TransformerBlock d_model 8, 2 heads of 4, intermediate 16 */
    const char *keys[1] = {"n_heads"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {2.0};
    int64_t integers[1] = {2};
    long tf[9] = {8, 8, 64, 64, 64, 64, 128, 128, 128};
    int64_t tfb = nn3_ramp_block("TransformerBlock", 1, keys, kinds, numbers, integers, NN3_TF_NAMES, 9, tf, &family);
    if (tfb) {
        nn3_property("TransformerBlock", family, tfb, 2, 6, 8, 16, 1, 1);
        mojolearn_member_free(family, tfb);
    }
    /* numeric_profile='fixed15_v1' (lane nn3b): decode equals prefill bit for bit on both columns (CPU: forward +
       steps on a carried state; a GPU column also its resident OPEN15 session); backward refused in the door's
       words (bindings/neural_block_public_door.mojo:1614-1620) */
    const char *fx_keys[2] = {"n_heads", "numeric_profile"};
    int64_t fx_kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double fx_numbers[2] = {2.0, 0.0};
    int64_t fx_integers[2] = {2, 0};
    const char *fx_texts[2] = {NULL, "fixed15_v1"};
    int64_t fxb = 0;
    OK(mojolearn_estimator_new_named("TransformerBlock", 2, fx_keys, fx_kinds, fx_numbers, fx_integers, fx_texts, NULL,
                                     &family, &fxb));
    if (fxb) {
        float *w[9];
        for (int i = 0; i < 9; i++) {
            w[i] = (float *)malloc(sizeof(float) * (size_t)tf[i]);
            nn3_ramp(w[i], tf[i], i);
        }
        for (long k = 0; k < tf[0]; k++) w[0][k] += 1.0f;
        OK(nn3_load(family, fxb, 9, NN3_TF_NAMES, w, tf));
        int64_t device = -1;
        mojolearn_core_column(&device, NULL, NULL);
        nn3_property("TransformerBlock fixed15_v1", family, fxb, 2, 6, 8, 16, 1, device != MOJOLEARN_DEVICE_CPU);
        float x[2 * 3 * 8], dy[2 * 3 * 8];
        for (int k = 0; k < 48; k++) {
            x[k] = (float)((k * 7) % 11 - 5) / 8.0f;
            dy[k] = 0.25f;
        }
        REFUSED(nn3_call(family, fxb, NN3_Q_BACKWARD, x, 2, 3, 8, dy, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL,
                         NULL, NULL, 0, NULL, MOJOLEARN_DTYPE_F32, NULL), "a fixed15_v1 backward");
        CHECK(strstr(last_error(), "NotImplementedError: TransformerBlock.backward requires default float32 block "
                     "options (the default block options only); numeric_profile=fixed15_v1, norm='rmsnorm'") != NULL,
              "fixed15 backward refusal text: %s", last_error());
        for (int i = 0; i < 9; i++) free(w[i]);
        mojolearn_member_free(family, fxb);
    }
}

static void smoke_p3nn3(void) {
    const char *m1_forward[5] = {"fresh", "carried_state", "one_token_step", "wide_rank2", "long_fresh"};
    for (int i = 0; i < 5; i++) nn3_mamba1_forward_case(m1_forward[i]);
    nn3_backward_case("src/checks/oracle_fixtures/blocks/Mamba1Block.oracle", "bwd", "Mamba1Block", NN3_M1_NAMES, 10, 0,
                      NULL, NULL, NULL, NULL, 0);
    nn3_backward_case("src/checks/oracle_fixtures/blocks/Mamba1Block.oracle", "bwd_one_row", "Mamba1Block", NN3_M1_NAMES,
                      10, 0, NULL, NULL, NULL, NULL, 0);
    const char *m2[3] = {"fresh", "dt_limit", "carried_decode"};
    for (int i = 0; i < 3; i++) nn3_mamba2_case(m2[i]);
    nn3_backward_case("src/checks/oracle_fixtures/blocks/Mamba2Block.oracle", "bwd", "Mamba2Block", NN3_M2_NAMES, 9, 0,
                      NULL, NULL, NULL, NULL, 0);
    const char *tf[7] = {"mha", "gqa", "window", "one_token", "one_row_long", "carried_5_3", "carried_decode"};
    for (int i = 0; i < 7; i++) nn3_transformer_case(tf[i]);
    const char *tf_keys[4] = {"n_heads", "n_kv_heads", "head_dim", "window"};
    int64_t tf_kinds[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    nn3_backward_case("src/checks/oracle_fixtures/blocks/TransformerBlock.oracle", "bwd_mha", "TransformerBlock",
                      NN3_TF_NAMES, 9, 4, tf_keys, tf_kinds, NULL, NULL, 1);
    nn3_backward_case("src/checks/oracle_fixtures/blocks/TransformerBlock.oracle", "bwd_gqa_window", "TransformerBlock",
                      NN3_TF_NAMES, 9, 4, tf_keys, tf_kinds, NULL, NULL, 1);
    nn3_properties();
}

#endif /* MOJOLEARN_SMOKE_P3NN3_H */

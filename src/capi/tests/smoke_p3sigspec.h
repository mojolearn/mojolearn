/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3sigspec.h: DiffusionMap (SPECTRAL kind 2), signal.Pelt and signal.WaveletPacket (SIGNAL, 60) and
 * the four spherical harmonic transform plans (FFT, 61) through the C library (lane N-SIGSPEC, pass 3, 2026-12-06),
 * included by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part "p3sigspec".
 *
 * THE DECIDING TEST (C_LIBRARY_PASS3_SPEC.md 7.1 row N-SIGSPEC): the C results equal the oracle fixtures
 * checks/oracle_fixtures/signal (ruptures 1.1.10 Pelt, PyWavelets 1.8.0 WaveletPacket) and checks/oracle_fixtures/sht
 * (torch-harmonics), read HERE from the files (the format of tools/oracle/oracle_fixture.py, version 1; the Mojo
 * reader is checks/native_tests/oracle_fixture.mojo): each case's words and input slots drive the C calls, each
 * output slot is compared within its own rtol / atol (|got - want| <= atol + rtol |want|). The smoke runs from the
 * repository root (tools/ops/capi_smoke.sh, capi_smoke_each.sh: `cd` there first). DiffusionMap has no oracle
 * fixture in the repository: its case asserts properties (a connected graph's first eigenvalue 1 to float32
 * rounding, decreasing eigenvalues, fit_transform equal to embedding_ word for word, two fits equal, the
 * pseudotime's root 0 and its maximum 1) and the door's refusal texts (bindings/cfb_spectral_door.mojo :537-545,
 * :640-666, file:line beside each).
 *
 * The forms (core/schema/spectral.json, signal.json, fft.json):
 *   DiffusionMap   fit(X n x n connectivities); embedding_ / eigenvalues_ attributes; pseudotime: op PREDICT, query
 *                  80 (flags 81), X-less, keywords root / n_dcs / n_branchings, dst n float32
 *   Pelt           fit(X n x d signal, read as given: float64, column-major too); predict: op PREDICT, X-less,
 *                  keyword pen (a number or a numeric str), RESULT "breakpoints" (int64); fit_predict: op FIT through
 *                  mojolearn_member_call_named, query field MOJOLEARN_OP_PREDICT, keyword pen, the same RESULT
 *   WaveletPacket  fit(X: the data, each row a signal for axis -1); get_level (query 80) RESULT "data" (2**level rows)
 *                  and "natural_index"; __getitem__ (query 81) keyword path, RESULT "data"; reconstruct (query 82)
 *                  RESULT "data"; attributes maxlevel, data
 *   *SHT           made by name (the plan); __call__ = op TRANSFORM, one field per row of X; complex values as
 *                  complex64 (MOJOLEARN_DTYPE_C64, Python's default) or, with pairs=True, float32 (re, im) pairs
 */
#ifndef MOJOLEARN_SMOKE_P3SIGSPEC_H
#define MOJOLEARN_SMOKE_P3SIGSPEC_H

#include <stdint.h>
#include <string.h>

/* ---- the oracle fixture reader (version 1) ---------------------------------------------------------------- */

enum { P3SS_REC = 24, P3SS_SLOTS = 8, P3SS_OUTS = 80, P3SS_NAME = 48 };

typedef struct {
    int found;
    int n_words;
    char word_names[P3SS_REC][P3SS_NAME];
    long long word_values[P3SS_REC];
    int n_floats;
    char float_names[P3SS_REC][P3SS_NAME];
    double float_values[P3SS_REC];
    int n_ins;
    long in_count[P3SS_SLOTS];
    float *in32[P3SS_SLOTS]; /* an `in` slot: float32 words (uint32 bit patterns in the file) */
    double *in64[P3SS_SLOTS]; /* an `in64` slot: float64 values (int64 bit patterns) */
    int n_outs;
    long out_count[P3SS_OUTS];
    double out_rtol[P3SS_OUTS];
    double out_atol[P3SS_OUTS];
    double *out_want[P3SS_OUTS];
} p3ss_case;

static double p3ss_bits64(const char *tok) {
    long long bits = strtoll(tok, NULL, 10);
    double v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

static float p3ss_bits32(const char *tok) {
    uint32_t bits = (uint32_t)strtoul(tok, NULL, 10);
    float v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

static void p3ss_case_free(p3ss_case *c) {
    for (int i = 0; i < c->n_ins; i++) {
        free(c->in32[i]);
        free(c->in64[i]);
    }
    for (int i = 0; i < c->n_outs; i++) free(c->out_want[i]);
    memset(c, 0, sizeof *c);
}

/* strtok_r's semantics in ISO C (lane SFIX-BIO): the smoke builds with -std=c11 (tools/ops/capi_smoke.sh), where
 * glibc declares no strtok_r; its implicit int declaration truncated the returned pointer to 32 bits and the first
 * fixture read crashed the p3sigspec part (signal 11; smoke.log: "implicit declaration of function 'strtok_r'") */
static char *p3ss_tok(char *s, const char *delim, char **save) {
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

/* case `name` of the fixture file at `path` (relative to the repository root) into *c; 0 when read */
static int p3ss_case_read(const char *path, const char *name, p3ss_case *c) {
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
        char *kind = p3ss_tok(line, " \t\r", &save);
        if (kind && kind[0] != '#') {
            if (!strcmp(kind, "case")) {
                char *case_name = p3ss_tok(NULL, " \t\r", &save);
                active = case_name && !strcmp(case_name, name);
                if (active) c->found = 1;
            } else if (active && !strcmp(kind, "end")) {
                done = 1;
            } else if (active && (!strcmp(kind, "word") || !strcmp(kind, "float"))) {
                char *key = p3ss_tok(NULL, " \t\r", &save);
                char *val = p3ss_tok(NULL, " \t\r", &save);
                if (key && val && !strcmp(kind, "word") && c->n_words < P3SS_REC) {
                    snprintf(c->word_names[c->n_words], P3SS_NAME, "%s", key);
                    c->word_values[c->n_words++] = strtoll(val, NULL, 10);
                } else if (key && val && c->n_floats < P3SS_REC) {
                    snprintf(c->float_names[c->n_floats], P3SS_NAME, "%s", key);
                    c->float_values[c->n_floats++] = p3ss_bits64(val);
                }
            } else if (active && (!strcmp(kind, "in") || !strcmp(kind, "in64")) && c->n_ins < P3SS_SLOTS) {
                long count = strtol(p3ss_tok(NULL, " \t\r", &save), NULL, 10);
                (void)p3ss_tok(NULL, " \t\r", &save); /* the stride */
                int wide = !strcmp(kind, "in64");
                int k = c->n_ins++;
                c->in_count[k] = count;
                if (wide) c->in64[k] = (double *)malloc(sizeof(double) * (size_t)(count > 0 ? count : 1));
                else c->in32[k] = (float *)malloc(sizeof(float) * (size_t)(count > 0 ? count : 1));
                for (long i = 0; i < count; i++) {
                    char *tok = p3ss_tok(NULL, " \t\r", &save);
                    if (!tok) break;
                    if (wide) c->in64[k][i] = p3ss_bits64(tok);
                    else c->in32[k][i] = p3ss_bits32(tok);
                }
            } else if (active && !strcmp(kind, "out") && c->n_outs < P3SS_OUTS) {
                long count = strtol(p3ss_tok(NULL, " \t\r", &save), NULL, 10);
                (void)p3ss_tok(NULL, " \t\r", &save); /* the stride */
                (void)p3ss_tok(NULL, " \t\r", &save); /* the comparison mode: plain in these files */
                int k = c->n_outs++;
                c->out_count[k] = count;
                c->out_rtol[k] = p3ss_bits64(p3ss_tok(NULL, " \t\r", &save));
                c->out_atol[k] = p3ss_bits64(p3ss_tok(NULL, " \t\r", &save));
                c->out_want[k] = (double *)malloc(sizeof(double) * (size_t)(count > 0 ? count : 1));
                for (long i = 0; i < count; i++) {
                    char *tok = p3ss_tok(NULL, " \t\r", &save);
                    c->out_want[k][i] = tok ? p3ss_bits64(tok) : NAN;
                }
            }
        }
        line = next;
    }
    free(text);
    CHECK(c->found, "oracle fixture %s has no case %s", path, name);
    return c->found ? 0 : -1;
}

static long long p3ss_word(const p3ss_case *c, const char *name, long long fallback) {
    for (int i = 0; i < c->n_words; i++)
        if (!strcmp(c->word_names[i], name)) return c->word_values[i];
    return fallback;
}

static double p3ss_float(const p3ss_case *c, const char *name, double fallback) {
    for (int i = 0; i < c->n_floats; i++)
        if (!strcmp(c->float_names[i], name)) return c->float_values[i];
    return fallback;
}

/* output slot `out` of the case against `count` values (float32 `got32` or float64 `got64`): the oracle's rule */
static void p3ss_compare(const char *what, const p3ss_case *c, int out, const float *got32, const double *got64,
                         long count) {
    CHECK(out < c->n_outs, "%s: the fixture has no output slot %d", what, out);
    if (out >= c->n_outs) return;
    CHECK(count == c->out_count[out], "%s: %ld values, the fixture's slot %d holds %ld", what, count, out,
          c->out_count[out]);
    if (count != c->out_count[out]) return;
    long bad = 0, first = -1;
    for (long i = 0; i < count; i++) {
        double want = c->out_want[out][i];
        double v = got32 ? (double)got32[i] : got64[i];
        int ok;
        if (isnan(want)) ok = isnan(v);
        else if (isinf(want)) ok = v == want;
        else ok = fabs(v - want) <= c->out_atol[out] + c->out_rtol[out] * fabs(want);
        if (!ok) {
            if (first < 0) first = i;
            bad++;
        }
    }
    CHECK(bad == 0, "%s: %ld of %ld values outside the oracle's tolerance (first at %ld: got %.9g, want %.9g)", what,
          bad, count, first, first >= 0 ? (got32 ? (double)got32[first] : got64[first]) : 0.0,
          first >= 0 ? c->out_want[out][first] : 0.0);
}

/* ---- the C calls ------------------------------------------------------------------------------------------ */

static int64_t p3ss_new(const char *name, int n, const char *const *keys, const int64_t *kinds, const double *numbers,
                        const char *const *texts, int64_t *family, int64_t *state) {
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(name, n, n ? keys : NULL, n ? kinds : NULL, n ? numbers : NULL, NULL,
                                         texts, NULL, family, state);
}

static int64_t p3ss_fit(int64_t family, int64_t state, const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
                        int64_t fit_output, void *dst, int64_t dst_rows, int64_t dst_cols) {
    return mojolearn_member_fit(family, state, x, rows, cols, x_dtype, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, fit_output, dst, dst_rows, dst_cols, MOJOLEARN_DTYPE_F32, 0,
                                NULL, NULL, NULL, NULL, NULL, NULL);
}

/* a method by its op and query (-1 none) with up to 4 keywords; one float32 dst of rank `dst_rank` (dst NULL: none);
   *result the RESULT handle (0 none) */
static int64_t p3ss_call(int64_t family, int64_t state, int64_t op, int64_t query, int nk, const char *const *keys,
                         const int64_t *kinds, const double *numbers, const char *const *texts, void *dst,
                         int64_t dst_rank, const int64_t *dst_shape, int64_t *result) {
    void *dsts[1] = {dst};
    int64_t ranks[1] = {dst_rank};
    const int64_t *shapes[1] = {dst_shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    double value = 0.0;
    int64_t kept = 0;
    int64_t rc = mojolearn_member_call_named(family, state, op, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                             MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, nk,
                                             nk ? keys : NULL, nk ? kinds : NULL, nk ? numbers : NULL, NULL, texts,
                                             NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, dst ? 1 : 0,
                                             dst ? dsts : NULL, dst ? ranks : NULL, dst ? shapes : NULL,
                                             dst ? dtypes : NULL, query >= 0 ? query + 1 : 0, &value, &kept);
    if (result) *result = rc == 0 ? kept : 0;
    else if (kept > 0) mojolearn_result_free(kept);
    return rc;
}

/* p3ss_call with an X (x_dtype its dtype and layout) and a dst of dtype dst_dtype (audit N-SIGSPEC: fit_predict's
   FIT with a RESULT, query = the fit_output; the SHT calls with pairs / complex dtypes) */
static int64_t p3ss_call_x(int64_t family, int64_t state, int64_t op, int64_t query, int nk, const char *const *keys,
                           const int64_t *kinds, const double *numbers, const char *const *texts, const void *x,
                           int64_t rows, int64_t cols, int64_t x_dtype, void *dst, int64_t dst_rank,
                           const int64_t *dst_shape, int64_t dst_dtype, int64_t *result) {
    void *dsts[1] = {dst};
    int64_t ranks[1] = {dst_rank};
    const int64_t *shapes[1] = {dst_shape};
    int64_t dtypes[1] = {dst_dtype};
    double value = 0.0;
    int64_t kept = 0;
    int64_t rc = mojolearn_member_call_named(family, state, op, x, rows, cols, x_dtype, NULL, 0, 0,
                                             MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, nk,
                                             nk ? keys : NULL, nk ? kinds : NULL, nk ? numbers : NULL, NULL, texts,
                                             NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, dst ? 1 : 0,
                                             dst ? dsts : NULL, dst ? ranks : NULL, dst ? shapes : NULL,
                                             dst ? dtypes : NULL,
                                             /* lane SFIX2: a FIT's flags word is the method's fit_output itself (the
                                                op constant, mojolearn_estimator_method's *fit_output: RandomTrees-
                                                Embedding passes MOJOLEARN_OP_TRANSFORM, smoke_p3trees.h), not a
                                                family query + 1; MOJOLEARN_OP_PREDICT + 1 = 5 was refused ("Pelt
                                                has no fit method with fit_output 5") */
                                             op == MOJOLEARN_OP_FIT ? query : (query >= 0 ? query + 1 : 0), &value,
                                             &kept);
    if (result) *result = rc == 0 ? kept : 0;
    else if (kept > 0) mojolearn_result_free(kept);
    return rc;
}

/* RESULT field `name` into buf (cap elements of `dtype`): its element count, -1 when refused */
static int64_t p3ss_field(int64_t result, const char *name, void *buf, int64_t cap, int64_t dtype,
                          int64_t *rows_out, int64_t *cols_out) {
    int64_t rows = -1, cols = -1, stored = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &stored) != 0) return -1;
    int64_t count = rows * (cols > 0 ? cols : 1);
    if (rows_out) *rows_out = rows;
    if (cols_out) *cols_out = cols;
    CHECK(stored == dtype, "RESULT field %s has dtype %lld (expected %lld)", name, (long long)stored, (long long)dtype);
    CHECK(count >= 0 && count <= cap, "RESULT field %s has %lld elements (room for %lld)", name, (long long)count,
          (long long)cap);
    if (count < 0 || count > cap) return -1;
    int64_t size = dtype == MOJOLEARN_DTYPE_F32 ? 4 : 8;
    if (count > 0 && mojolearn_result_get(result, name, buf, count * size, -1, &rows, &cols, &stored) != 0) return -1;
    return count;
}

/* ---- DiffusionMap (SPECTRAL kind 2) ----------------------------------------------------------------------- */

enum { P3SS_DM_N = 8 };

/* a path graph of 8 nodes, weights 1.0 / 0.5 alternating (symmetric, nonnegative, connected, one zero diagonal) */
static void p3ss_dm_graph(float *w) {
    memset(w, 0, sizeof(float) * P3SS_DM_N * P3SS_DM_N);
    for (int i = 0; i + 1 < P3SS_DM_N; i++) {
        float v = (i % 2 == 0) ? 1.0f : 0.5f;
        w[i * P3SS_DM_N + i + 1] = v;
        w[(i + 1) * P3SS_DM_N + i] = v;
    }
}

static void p3ss_diffmap(void) {
    const char *est = "DiffusionMap";
    float w[P3SS_DM_N * P3SS_DM_N];
    p3ss_dm_graph(w);
    const char *keys[2] = {"n_comps", "random_state"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double numbers[2] = {3.0, 7.0};
    int64_t family = -1, state = 0;
    OK(p3ss_new(est, 2, keys, kinds, numbers, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_SPECTRAL, "DiffusionMap family %lld", (long long)family);
    if (state == 0) return;
    /* pseudotime before fit: the door's NotFittedError words (bindings/cfb_spectral_door.mojo:648-649) */
    {
        const char *pk[1] = {"root"};
        int64_t pkind[1] = {MOJOLEARN_VALUE_INT};
        double pnum[1] = {0.0};
        float pt[P3SS_DM_N];
        int64_t shape[1] = {P3SS_DM_N};
        REFUSED(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, 80, 1, pk, pkind, pnum, NULL, pt, 1, shape, NULL),
                "DiffusionMap.pseudotime before fit");
        EXPECT_TEXT("NotFittedError: This DiffusionMap instance is not fitted yet. Call 'fit' with appropriate "
                    "arguments before using pseudotime.");
    }
    /* fit_transform, then fit again: the same words (identical mode, a fixed seed) */
    float first[P3SS_DM_N * 3], embedding[P3SS_DM_N * 3], eigen[3];
    OK(p3ss_fit(family, state, w, P3SS_DM_N, P3SS_DM_N, MOJOLEARN_DTYPE_F32, MOJOLEARN_OP_TRANSFORM, first,
                P3SS_DM_N, 3));
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_estimator_attribute(est, state, "embedding_", embedding, (int64_t)sizeof embedding, -1, &rows, &cols,
                                     &dtype));
    CHECK(rows == P3SS_DM_N && cols == 3 && dtype == MOJOLEARN_DTYPE_F32, "embedding_ %lld x %lld dtype %lld",
          (long long)rows, (long long)cols, (long long)dtype);
    CHECK(memcmp(first, embedding, sizeof first) == 0, "fit_transform's output differs from embedding_");
    OK(mojolearn_estimator_attribute(est, state, "eigenvalues_", eigen, (int64_t)sizeof eigen, -1, &rows, &cols,
                                     &dtype));
    CHECK(rows * (cols > 0 ? cols : 1) == 3, "eigenvalues_ holds %lld values", (long long)(rows * cols));
    /* Scanpy's stationary component (bindings/mojolearn/_spectral_impl.py:793-794): eigenvalue 1 on a connected
       graph, then decreasing */
    CHECK(fabsf(eigen[0] - 1.0f) <= 1e-4f, "DiffusionMap first eigenvalue %.9g (a connected graph: 1)", eigen[0]);
    CHECK(eigen[0] >= eigen[1] && eigen[1] >= eigen[2], "eigenvalues not decreasing: %g %g %g", eigen[0], eigen[1],
          eigen[2]);
    for (int i = 0; i < P3SS_DM_N * 3; i++) CHECK(isfinite(embedding[i]), "embedding_[%d] is not finite", i);
    OK(p3ss_fit(family, state, w, P3SS_DM_N, P3SS_DM_N, MOJOLEARN_DTYPE_F32, 0, NULL, 0, 0));
    OK(mojolearn_estimator_attribute(est, state, "embedding_", embedding, (int64_t)sizeof embedding, -1, &rows, &cols,
                                     &dtype));
    CHECK(memcmp(first, embedding, sizeof first) == 0, "two DiffusionMap fits with one seed differ");
    int64_t nodes = attr_i64(est, state, "n_features_in_");
    CHECK(nodes == P3SS_DM_N, "n_features_in_ %lld", (long long)nodes);
    /* pseudotime(root=0): 0 at the root, 1 at the farthest node, every value in [0, 1] */
    {
        const char *pk[2] = {"root", "n_dcs"};
        int64_t pkind[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double pnum[2] = {0.0, 3.0};
        float pt[P3SS_DM_N];
        int64_t shape[1] = {P3SS_DM_N};
        OK(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, 80, 2, pk, pkind, pnum, NULL, pt, 1, shape, NULL));
        float most = 0.0f;
        for (int i = 0; i < P3SS_DM_N; i++) {
            CHECK(pt[i] >= 0.0f && pt[i] <= 1.0f, "pseudotime[%d] = %g outside [0, 1]", i, pt[i]);
            if (pt[i] > most) most = pt[i];
        }
        CHECK(pt[0] == 0.0f && most == 1.0f, "pseudotime root %g, maximum %g (want 0 and 1)", pt[0], most);
        /* the door's refusals (bindings/cfb_spectral_door.mojo:642-644, :658-660, :664-666) */
        double big[1] = {(double)P3SS_DM_N};
        REFUSED(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, 80, 1, pk, pkind, big, NULL, pt, 1, shape, NULL),
                "pseudotime root out of range");
        EXPECT_TEXT("ValueError: diffusion_pseudotime: root=8 is not a cell of the map (it has 8)");
        double dcs[2] = {0.0, 4.0};
        REFUSED(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, 80, 2, pk, pkind, dcs, NULL, pt, 1, shape, NULL),
                "pseudotime n_dcs above n_comps");
        EXPECT_TEXT("ValueError: diffusion_pseudotime: n_dcs=4 must be in [1, 3], the map's components; compute the "
                    "map with more components first");
        const char *bk[2] = {"root", "n_branchings"};
        double branch[2] = {0.0, 1.0};
        REFUSED(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, 80, 2, bk, pkind, branch, NULL, pt, 1, shape, NULL),
                "pseudotime n_branchings=1");
        EXPECT_TEXT("NotImplementedError: diffusion_pseudotime: n_branchings=1 (branch detection, Scanpy's tl.dpt "
                    "n_branchings > 0) is not implemented; pass 0");
    }
    /* the connectivities' refusals, in the door's words (bindings/cfb_spectral_door.mojo:541-545) */
    w[1] = -1.0f;
    w[P3SS_DM_N] = -1.0f;
    REFUSED(p3ss_fit(family, state, w, P3SS_DM_N, P3SS_DM_N, MOJOLEARN_DTYPE_F32, 0, NULL, 0, 0), "negative entry");
    EXPECT_TEXT("ValueError: mojolearn DiffusionMap: the connectivity matrix has a negative entry");
    p3ss_dm_graph(w);
    REFUSED(p3ss_fit(family, state, w, P3SS_DM_N, P3SS_DM_N - 1, MOJOLEARN_DTYPE_F32, 0, NULL, 0, 0), "not square");
    EXPECT_TEXT("mojolearn DiffusionMap: with affinity='precomputed', X must be a square affinity matrix or a SciPy "
                "sparse matrix, got shape (8, 7)");
    OK(mojolearn_member_free(family, state));
    /* n_comps not below the node count (bindings/cfb_spectral_door.mojo:543-545) */
    double too_many[2] = {8.0, 0.0};
    OK(p3ss_new(est, 2, keys, kinds, too_many, NULL, &family, &state));
    if (state != 0) {
        REFUSED(p3ss_fit(family, state, w, P3SS_DM_N, P3SS_DM_N, MOJOLEARN_DTYPE_F32, 0, NULL, 0, 0), "n_comps=8");
        EXPECT_TEXT("ValueError: mojolearn DiffusionMap: n_comps=8 must be below the number of nodes (8)");
        OK(mojolearn_member_free(family, state));
    }
    /* CLOSED FORM (audit N-SIGSPEC): the path 0 - 1 - 2 with unit weights. Scanpy's diffusion operator: degrees
       q = (1, 2, 1), density-normalized K = W / (q q^T) (K01 = K12 = 1/2), its row sums z = (1/2, 1, 1/2), the
       symmetric T = D_z^-1/2 K D_z^-1/2 = (1 / sqrt 2) A(P3), and A(P3) has eigenvalues sqrt 2, 0, -sqrt 2: T's are
       EXACTLY 1, 0, -1. n_comps = 2 = n - 1 is the solver's direct dense eigensolve
       (spectral/host/spectral_oracle.mojo `oracle_embedding_capped`: k == n - 1), n_comps = 1 its Lanczos on the full
       space (n = 3 > k + 1: ncv = n, exact after one build; the same rule the 3-node conformance fixture "square"
       meets, spectral/impl/preprocessing/detail/spectral_embedding.mojo:543-544 on the device). */
    {
        float p3[9] = {0, 1, 0, 1, 0, 1, 0, 1, 0};
        float values[2] = {-9.0f, -9.0f};
        for (int comps = 1; comps <= 2; comps++) {
            double cn[2] = {(double)comps, 0.0};
            OK(p3ss_new(est, 2, keys, kinds, cn, NULL, &family, &state));
            if (state == 0) continue;
            OK(p3ss_fit(family, state, p3, 3, 3, MOJOLEARN_DTYPE_F32, 0, NULL, 0, 0));
            int64_t er = 0, ec = 0, ed = -1;
            OK(mojolearn_estimator_attribute(est, state, "eigenvalues_", values, (int64_t)sizeof values, -1, &er, &ec,
                                             &ed));
            CHECK(er * (ec > 0 ? ec : 1) == comps, "P3 n_comps=%d: %lld eigenvalues", comps, (long long)(er * ec));
            CHECK(fabsf(values[0] - 1.0f) <= 1e-4f, "P3 n_comps=%d: eigenvalue 0 = %.9g, closed form 1", comps,
                  values[0]);
            if (comps == 2)
                CHECK(fabsf(values[1]) <= 1e-4f, "P3 n_comps=2: eigenvalue 1 = %.9g, closed form 0", values[1]);
            OK(mojolearn_member_free(family, state));
        }
    }
}

/* ---- Pelt (SIGNAL kind 0): checks/oracle_fixtures/signal/Pelt.oracle ------------------------------------------ */

static void p3ss_pelt_case(const char *name) {
    p3ss_case c;
    if (p3ss_case_read("src/checks/oracle_fixtures/signal/Pelt.oracle", name, &c) != 0) {
        p3ss_case_free(&c);
        return;
    }
    long long n = p3ss_word(&c, "N", 1), d = p3ss_word(&c, "D", 1);
    const char *keys[2] = {"min_size", "jump"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double numbers[2] = {(double)p3ss_word(&c, "MIN_SIZE", 2), (double)p3ss_word(&c, "JUMP", 5)};
    int64_t family = -1, state = 0;
    OK(p3ss_new("Pelt", 2, keys, kinds, numbers, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_SIGNAL, "Pelt family %lld", (long long)family);
    if (state != 0 && c.n_ins > 0 && c.in64[0] && c.in_count[0] == n * d) {
        /* the signal as the fixture holds it: float64 n x d (SHARED NEED of the lane: the core keeps float64 X) */
        OK(p3ss_fit(family, state, c.in64[0], n, d, MOJOLEARN_DTYPE_F64, 0, NULL, 0, 0));
        const char *pk[1] = {"pen"};
        int64_t pkind[1] = {MOJOLEARN_VALUE_FLOAT};
        double pen[1] = {p3ss_float(&c, "PEN", 0.0)};
        int64_t result = 0;
        OK(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, -1, 1, pk, pkind, pen, NULL, NULL, 0, NULL, &result));
        int64_t bkps[512];
        int64_t count = result > 0 ? p3ss_field(result, "breakpoints", bkps, 512, MOJOLEARN_DTYPE_I64, NULL, NULL) : -1;
        if (count >= 0) {
            /* the fixture's slot: [count, breakpoints...] as float64 (checks/native_tests/oracle_signal.mojo `_pelt`) */
            double got[513];
            got[0] = (double)count;
            for (int64_t i = 0; i < count; i++) got[1 + i] = (double)bkps[i];
            char what[96];
            snprintf(what, sizeof what, "Pelt %s", name);
            p3ss_compare(what, &c, 0, NULL, got, (long)count + 1);
        }
        if (result > 0) mojolearn_result_free(result);
        /* audit N-SIGSPEC: the same signal COLUMN-MAJOR (R's matrices; the member reads X as given and transposes
           it in its one pass) and fit_predict(signal, pen) in ONE call (a FIT whose output is the RESULT) give the
           fixture's breakpoints too */
        double *colmajor = (double *)malloc(sizeof(double) * (size_t)(n * d));
        for (int pass = 0; pass < 2 && colmajor; pass++) {
            const void *x = c.in64[0];
            int64_t dtype = MOJOLEARN_DTYPE_F64;
            if (pass == 0) {
                for (long long i = 0; i < n; i++)
                    for (long long j = 0; j < d; j++) colmajor[i + j * n] = c.in64[0][i * d + j];
                x = colmajor;
                dtype = MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR;
            }
            int64_t made = 0, fam = -1;
            OK(p3ss_new("Pelt", 2, keys, kinds, numbers, NULL, &fam, &made));
            if (made == 0) continue;
            int64_t res = 0;
            OK(p3ss_call_x(fam, made, MOJOLEARN_OP_FIT, MOJOLEARN_OP_PREDICT, 1, pk, pkind, pen, NULL, x, n, d, dtype,
                           NULL, 0, NULL, MOJOLEARN_DTYPE_F32, &res));
            int64_t got_count = res > 0 ? p3ss_field(res, "breakpoints", bkps, 512, MOJOLEARN_DTYPE_I64, NULL, NULL)
                                        : -1;
            if (got_count >= 0) {
                double got[513];
                got[0] = (double)got_count;
                for (int64_t i = 0; i < got_count; i++) got[1 + i] = (double)bkps[i];
                char what[96];
                snprintf(what, sizeof what, "Pelt %s fit_predict%s", name, pass == 0 ? " (column-major X)" : "");
                p3ss_compare(what, &c, 0, NULL, got, (long)got_count + 1);
            }
            if (res > 0) mojolearn_result_free(res);
            OK(mojolearn_member_free(fam, made));
        }
        free(colmajor);
    }
    if (state != 0) OK(mojolearn_member_free(family, state));
    p3ss_case_free(&c);
}

static void p3ss_pelt(void) {
    p3ss_pelt_case("two_steps");
    p3ss_pelt_case("defaults_d3");
    p3ss_pelt_case("jump1_min5");
    p3ss_pelt_case("no_change");
    p3ss_pelt_case("min_size_equals_jump");
    /* pen as float() reads it (bindings/signal_door.mojo:2034 `_float`): the str '3' is 3.0, two_steps' penalty
       (its PEN word 4613937818241073152 is the float64 3.0), and gives the fixture's breakpoints; an unparsable str
       is refused in the door's TypeError words */
    {
        p3ss_case c;
        if (p3ss_case_read("src/checks/oracle_fixtures/signal/Pelt.oracle", "two_steps", &c) == 0 && c.n_ins > 0
            && c.in64[0] && p3ss_float(&c, "PEN", 0.0) == 3.0) {
            int64_t fam = -1, made = 0;
            const char *sk[2] = {"min_size", "jump"};
            int64_t skind[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
            double snum[2] = {(double)p3ss_word(&c, "MIN_SIZE", 2), (double)p3ss_word(&c, "JUMP", 5)};
            OK(p3ss_new("Pelt", 2, sk, skind, snum, NULL, &fam, &made));
            if (made != 0) {
                OK(p3ss_fit(fam, made, c.in64[0], p3ss_word(&c, "N", 1), p3ss_word(&c, "D", 1), MOJOLEARN_DTYPE_F64, 0,
                            NULL, 0, 0));
                const char *tk[1] = {"pen"};
                int64_t tkind[1] = {MOJOLEARN_VALUE_TEXT};
                double tnum[1] = {0.0};
                const char *three[1] = {"3"};
                int64_t res = 0;
                OK(p3ss_call(fam, made, MOJOLEARN_OP_PREDICT, -1, 1, tk, tkind, tnum, three, NULL, 0, NULL, &res));
                int64_t bk[512];
                int64_t count = res > 0 ? p3ss_field(res, "breakpoints", bk, 512, MOJOLEARN_DTYPE_I64, NULL, NULL) : -1;
                if (count >= 0) {
                    double got[513];
                    got[0] = (double)count;
                    for (int64_t i = 0; i < count; i++) got[1 + i] = (double)bk[i];
                    p3ss_compare("Pelt two_steps pen='3'", &c, 0, NULL, got, (long)count + 1);
                }
                if (res > 0) mojolearn_result_free(res);
                const char *abc[1] = {"abc"};
                REFUSED(p3ss_call(fam, made, MOJOLEARN_OP_PREDICT, -1, 1, tk, tkind, tnum, abc, NULL, 0, NULL, NULL),
                        "pen='abc'");
                EXPECT_TEXT("TypeError: mojolearn.signal.Pelt: pen must be a real number, got 'abc'");
                OK(mojolearn_member_free(fam, made));
            }
        }
        p3ss_case_free(&c);
    }
    /* refusals in the door's words (bindings/signal_door.mojo:2010, :2030, :2036) */
    int64_t family = -1, state = 0;
    const char *mk[1] = {"model"};
    int64_t mkind[1] = {MOJOLEARN_VALUE_TEXT};
    double mnum[1] = {0.0};
    const char *mtext[1] = {"RBF"};
    OK(p3ss_new("Pelt", 1, mk, mkind, mnum, mtext, &family, &state));
    if (state == 0) return;
    float x[12] = {0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3};
    REFUSED(p3ss_fit(family, state, x, 12, 1, MOJOLEARN_DTYPE_F32, 0, NULL, 0, 0), "model='RBF'");
    EXPECT_TEXT("ValueError: mojolearn.signal.Pelt: model='rbf' is not available; use model='l2'");
    OK(mojolearn_member_free(family, state));
    OK(p3ss_new("Pelt", 0, NULL, NULL, NULL, NULL, &family, &state));
    if (state == 0) return;
    const char *pk[1] = {"pen"};
    int64_t pkind[1] = {MOJOLEARN_VALUE_FLOAT};
    double pen[1] = {1.0};
    REFUSED(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, -1, 1, pk, pkind, pen, NULL, NULL, 0, NULL, NULL),
            "predict before fit");
    EXPECT_TEXT("ValueError: Pelt.predict: call fit(signal) first");
    /* fit_predict without pen: Python's binding words (bindings/mojolearn/_signal_api.py:1043) */
    REFUSED(p3ss_call_x(family, state, MOJOLEARN_OP_FIT, MOJOLEARN_OP_PREDICT, 0, NULL, NULL, NULL, NULL, x, 12, 1,
                        MOJOLEARN_DTYPE_F32, NULL, 0, NULL, MOJOLEARN_DTYPE_F32, NULL), "fit_predict without pen");
    EXPECT_TEXT("TypeError: Pelt.fit_predict() missing 1 required positional argument: 'pen'");
    OK(p3ss_fit(family, state, x, 12, 1, MOJOLEARN_DTYPE_F32, 0, NULL, 0, 0));
    double negative[1] = {-1.0};
    REFUSED(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, -1, 1, pk, pkind, negative, NULL, NULL, 0, NULL, NULL),
            "pen=-1");
    EXPECT_TEXT("ValueError: mojolearn.signal.Pelt.predict: pen must be a non-negative number");
    OK(mojolearn_member_free(family, state));
}

/* ---- WaveletPacket (SIGNAL kind 1): checks/oracle_fixtures/signal/WaveletPacket.oracle -------------------------- */

static const char *p3ss_wavelet(long long order) {
    static const char *names[9] = {"", "haar", "db2", "db3", "db4", "db5", "db6", "db7", "db8"};
    return (order >= 1 && order <= 8) ? names[order] : "haar";
}

static const char *p3ss_mode(long long code) {
    static const char *names[6] = {"zero", "constant", "symmetric", "reflect", "periodic", "antisymmetric"};
    return (code >= 0 && code <= 5) ? names[code] : "symmetric";
}

enum { P3SS_WP_CAP = 4096 };

static void p3ss_wp_case(const char *name) {
    p3ss_case c;
    if (p3ss_case_read("src/checks/oracle_fixtures/signal/WaveletPacket.oracle", name, &c) != 0) {
        p3ss_case_free(&c);
        return;
    }
    long long outer = p3ss_word(&c, "OUTER", 1), n = p3ss_word(&c, "N", 1), inner = p3ss_word(&c, "INNER", 1);
    long long maxlevel = p3ss_word(&c, "MAXLEVEL", -1);
    CHECK(inner == 1, "WaveletPacket %s: this smoke maps OUTER x N lines to the rows of X (INNER 1 only)", name);
    const char *keys[3] = {"wavelet", "mode", "maxlevel"};
    int64_t kinds[3] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT};
    double numbers[3] = {0.0, 0.0, (double)maxlevel};
    const char *texts[3] = {p3ss_wavelet(p3ss_word(&c, "WAVELET", 1)), p3ss_mode(p3ss_word(&c, "MODE", 2)), NULL};
    if (maxlevel < 0) kinds[2] = MOJOLEARN_VALUE_NONE;
    int64_t family = -1, state = 0;
    OK(p3ss_new("WaveletPacket", 3, keys, kinds, numbers, texts, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_SIGNAL, "WaveletPacket family %lld", (long long)family);
    if (state != 0 && inner == 1 && c.n_ins > 0 && c.in32[0] && c.in_count[0] == outer * n) {
        /* the data: OUTER signals of N samples, one per row (axis -1) */
        OK(p3ss_fit(family, state, c.in32[0], outer, n, MOJOLEARN_DTYPE_F32, 0, NULL, 0, 0));
        int64_t levels = attr_i64("WaveletPacket", state, "maxlevel");
        CHECK(c.n_outs == (1 << levels) + 1, "WaveletPacket %s: maxlevel %lld, the fixture holds %d slots", name,
              (long long)levels, c.n_outs);
        /* every leaf at maxlevel, natural order: get_level(maxlevel) */
        const char *lk[1] = {"level"};
        int64_t lkind[1] = {MOJOLEARN_VALUE_INT};
        double level[1] = {(double)levels};
        int64_t result = 0;
        OK(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, 80, 1, lk, lkind, level, NULL, NULL, 0, NULL, &result));
        static float rows_buf[P3SS_WP_CAP];
        int64_t rows = 0, cols = 0;
        int64_t count = result > 0 ? p3ss_field(result, "data", rows_buf, P3SS_WP_CAP, MOJOLEARN_DTYPE_F32, &rows,
                                                &cols) : -1;
        if (count >= 0 && rows == (1 << levels)) {
            for (int64_t i = 0; i < rows && i < c.n_outs - 1; i++) {
                char what[96];
                snprintf(what, sizeof what, "WaveletPacket %s leaf %lld", name, (long long)i);
                p3ss_compare(what, &c, (int)i, rows_buf + i * cols, NULL, (long)cols);
            }
        }
        if (result > 0) mojolearn_result_free(result);
        /* the frequency order is the same rows, reordered by natural_index (pywt's Gray code) */
        if (levels >= 2) {
            const char *ok2[2] = {"level", "order"};
            int64_t okind[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
            const char *otext[2] = {NULL, "freq"};
            double onum[2] = {(double)levels, 0.0};
            OK(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, 80, 2, ok2, okind, onum, otext, NULL, 0, NULL,
                         &result));
            static float freq_buf[P3SS_WP_CAP];
            int64_t index[1024];
            int64_t fr = 0, fc = 0;
            int64_t fcount = result > 0 ? p3ss_field(result, "data", freq_buf, P3SS_WP_CAP, MOJOLEARN_DTYPE_F32, &fr,
                                                     &fc) : -1;
            int64_t icount = result > 0 ? p3ss_field(result, "natural_index", index, 1024, MOJOLEARN_DTYPE_I64, NULL,
                                                     NULL) : -1;
            if (fcount == count && icount == rows) {
                for (int64_t i = 0; i < rows; i++)
                    CHECK(memcmp(freq_buf + i * fc, rows_buf + index[i] * cols, sizeof(float) * (size_t)cols) == 0,
                          "WaveletPacket %s: freq row %lld is not natural row %lld", name, (long long)i,
                          (long long)index[i]);
                CHECK(index[1] == 1 && index[rows - 1] == rows / 2,
                      "WaveletPacket %s: freq order ends %lld, %lld (pywt: 'a...ad' second, 'd...a' last)", name,
                      (long long)index[1], (long long)index[rows - 1]);
            }
            if (result > 0) mojolearn_result_free(result);
        }
        /* reconstruct(): the fixture's last slot */
        OK(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, 82, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, &result));
        count = result > 0 ? p3ss_field(result, "data", rows_buf, P3SS_WP_CAP, MOJOLEARN_DTYPE_F32, &rows, &cols) : -1;
        if (count >= 0) {
            char what[96];
            snprintf(what, sizeof what, "WaveletPacket %s reconstruct", name);
            p3ss_compare(what, &c, c.n_outs - 1, rows_buf, NULL, (long)count);
        }
        if (result > 0) mojolearn_result_free(result);
        /* tree[path]: the first leaf is get_level's row 0; a path that is no node, in the door's words */
        if (levels >= 1) {
            char path[64];
            memset(path, 'a', (size_t)levels);
            path[levels] = '\0';
            const char *pk[1] = {"path"};
            int64_t pkind[1] = {MOJOLEARN_VALUE_TEXT};
            double pnum[1] = {0.0};
            const char *ptext[1] = {path};
            OK(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, 81, 1, pk, pkind, pnum, ptext, NULL, 0, NULL, &result));
            count = result > 0 ? p3ss_field(result, "data", rows_buf, P3SS_WP_CAP, MOJOLEARN_DTYPE_F32, NULL, NULL)
                               : -1;
            if (count >= 0) {
                char what[96];
                snprintf(what, sizeof what, "WaveletPacket %s tree['%s']", name, path);
                p3ss_compare(what, &c, 0, rows_buf, NULL, (long)count);
            }
            if (result > 0) mojolearn_result_free(result);
            const char *bad[1] = {"ax"};
            REFUSED(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, 81, 1, pk, pkind, pnum, bad, NULL, 0, NULL, NULL),
                    "tree['ax']");
            char want[128];
            snprintf(want, sizeof want, "IndexError: Path 'ax' is not a node of this tree (maxlevel %lld)",
                     (long long)levels);
            EXPECT_TEXT(want);
            double beyond[1] = {(double)levels + 1.0};
            REFUSED(p3ss_call(family, state, MOJOLEARN_OP_PREDICT, 80, 1, lk, lkind, beyond, NULL, NULL, 0, NULL,
                              NULL), "get_level above maxlevel");
            snprintf(want, sizeof want, "ValueError: The level must be between 1 and maxlevel=%lld, got %lld",
                     (long long)levels, (long long)levels + 1);
            EXPECT_TEXT(want);
        }
    }
    if (state != 0) OK(mojolearn_member_free(family, state));
    p3ss_case_free(&c);
}

static void p3ss_wavelet_packet(void) {
    p3ss_wp_case("db2_level3");
    p3ss_wp_case("haar_default");
    p3ss_wp_case("db3_level2_odd");
    /* the wavelet's refusals at construction (bindings/signal_door.mojo:1454-1458) */
    int64_t family = -1, state = 0;
    const char *wk[1] = {"wavelet"};
    int64_t wkind[1] = {MOJOLEARN_VALUE_TEXT};
    double wnum[1] = {0.0};
    const char *db20[1] = {"db20"};
    REFUSED(p3ss_new("WaveletPacket", 1, wk, wkind, wnum, db20, &family, &state), "wavelet='db20'");
    EXPECT_TEXT("ValueError: mojolearn.signal.WaveletPacket: the wavelet 'db20' is not available (its filter is not "
                "derived here); the discrete wavelets are haar, db1 .. db8, sym2 and sym3");
    const char *foo[1] = {"foo"};
    REFUSED(p3ss_new("WaveletPacket", 1, wk, wkind, wnum, foo, &family, &state), "wavelet='foo'");
    EXPECT_TEXT("ValueError: Unknown wavelet name 'foo', check wavelist() for the list of available builtin "
                "wavelets.");
}

/* ---- the spherical harmonic transforms (FFT): checks/oracle_fixtures/sht ------------------------------------- */

static const char *p3ss_grid(long long code) {
    return code == 1 ? "legendre-gauss" : (code == 2 ? "lobatto" : "equiangular");
}

static const char *p3ss_norm(long long code) {
    return code == 1 ? "four-pi" : (code == 2 ? "schmidt" : "ortho");
}

enum { P3SS_SHT_CAP = 16384 };

static void p3ss_sht_case(const char *est, const char *name) {
    char path[128];
    snprintf(path, sizeof path, "src/checks/oracle_fixtures/sht/%s.oracle", est);
    p3ss_case c;
    if (p3ss_case_read(path, name, &c) != 0) {
        p3ss_case_free(&c);
        return;
    }
    const char *keys[7] = {"nlat", "nlon", "lmax", "mmax", "grid", "norm", "csphase"};
    int64_t kinds[7] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT,
                        MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_BOOL};
    double numbers[7] = {(double)p3ss_word(&c, "NLAT", 1), (double)p3ss_word(&c, "NLON", 1),
                         (double)p3ss_word(&c, "LMAX", 0), (double)p3ss_word(&c, "MMAX", 0), 0.0, 0.0,
                         (double)p3ss_word(&c, "CSPHASE", 1)};
    const char *texts[7] = {NULL, NULL, NULL, NULL, p3ss_grid(p3ss_word(&c, "GRID", 0)),
                            p3ss_norm(p3ss_word(&c, "NORM", 0)), NULL};
    int64_t family = -1, state = 0;
    OK(p3ss_new(est, 7, keys, kinds, numbers, texts, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_FFT, "%s family %lld", est, (long long)family);
    long long batch = p3ss_word(&c, "BATCH", 1);
    if (state != 0 && c.n_ins > 0 && c.in32[0] && c.n_outs > 0 && batch > 0 && c.in_count[0] % batch == 0
        && c.out_count[0] % batch == 0 && c.out_count[0] <= P3SS_SHT_CAP) {
        long words_in = c.in_count[0] / batch, words_out = c.out_count[0] / batch;
        int inverse = strncmp(est, "Inverse", 7) == 0;
        /* Python's default form (audit N-SIGSPEC): a forward transform's complex64 coefficients (MOJOLEARN_DTYPE_C64,
           11 in mojolearn_core.h; lane SFIX2: the literal 9 written here is MOJOLEARN_DTYPE_U32; the complex count a
           row), an inverse transform's float32 fields */
        int64_t asked_rows = 0, asked_cols = 0, asked_dtype = -1;
        OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_TRANSFORM, 0, batch, words_in, 0, &asked_rows,
                                    &asked_cols, &asked_dtype));
        long want_cols = inverse ? words_out : words_out / 2;
        CHECK(asked_rows == batch && asked_cols == want_cols
                  && asked_dtype == (inverse ? MOJOLEARN_DTYPE_F32 : MOJOLEARN_DTYPE_C64),
              "%s %s: sized %lld x %lld dtype %lld, the fixture's %lld x %ld", est, name, (long long)asked_rows,
              (long long)asked_cols, (long long)asked_dtype, batch, want_cols);
        static float out[P3SS_SHT_CAP];
        /* the float32 (re, im) pair form: pairs=True (the fixture's words are the pairs) */
        const char *pk[1] = {"pairs"};
        int64_t pkind[1] = {MOJOLEARN_VALUE_BOOL};
        double ptrue[1] = {1.0};
        int64_t shape[2] = {batch, words_out};
        OK(p3ss_call_x(family, state, MOJOLEARN_OP_TRANSFORM, -1, 1, pk, pkind, ptrue, NULL, c.in32[0], batch,
                       words_in, MOJOLEARN_DTYPE_F32, out, 2, shape, MOJOLEARN_DTYPE_F32, NULL));
        char what[96];
        snprintf(what, sizeof what, "%s %s (pairs=True)", est, name);
        p3ss_compare(what, &c, 0, out, NULL, c.out_count[0]);
        /* without pairs Python refuses a real input to an inverse transform, in the door's words
           (bindings/x_fft_door.mojo:227-230) */
        if (inverse) {
            REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, c.in32[0], batch, words_in,
                                          MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                          MOJOLEARN_DTYPE_F32, out, batch, words_out, MOJOLEARN_DTYPE_F32, 0, NULL),
                    "an inverse transform of real X without pairs");
            char want[256];
            snprintf(want, sizeof want, "TypeError: mojolearn.fft.%s: a is real ('<f4'); this transform takes complex "
                     "coefficients (complex64), or float32 (re, im) pairs with pairs=True", est);
            EXPECT_TEXT(want);
        }
#ifdef MOJOLEARN_DTYPE_C64
        /* the complex64 form (pairs=False, Python's default): the same words, read / written as C64 values */
        static float again[P3SS_SHT_CAP];
        if (inverse)
            OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, c.in32[0], batch, words_in / 2,
                                     MOJOLEARN_DTYPE_C64, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32,
                                     again, batch, words_out, MOJOLEARN_DTYPE_F32, 0, NULL));
        else
            OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, c.in32[0], batch, words_in,
                                     MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32,
                                     again, batch, words_out / 2, MOJOLEARN_DTYPE_C64, 0, NULL));
        CHECK(memcmp(out, again, sizeof(float) * (size_t)c.out_count[0]) == 0,
              "%s %s: the complex64 form's words differ from the pairs form's", est, name);
#endif
        int64_t lmax = attr_i64(est, state, "lmax");
        CHECK(lmax == p3ss_word(&c, "LMAX", 0), "%s %s: lmax_ %lld", est, name, (long long)lmax);
    }
    if (state != 0) OK(mojolearn_member_free(family, state));
    p3ss_case_free(&c);
}

static void p3ss_sht(void) {
    const char *ests[4] = {"RealSHT", "InverseRealSHT", "RealVectorSHT", "InverseRealVectorSHT"};
    for (int e = 0; e < 4; e++) {
        p3ss_sht_case(ests[e], "lg_ortho_6x12");
        p3ss_sht_case(ests[e], "eq_ortho_9x16");
        p3ss_sht_case(ests[e], "lob_ortho_7x14");
    }
    /* the sizes' refusals at construction, in the door's words (x_fft/fft_door_plan.mojo:315-333) */
    int64_t family = -1, state = 0;
    const char *keys[3] = {"nlat", "nlon", "mmax"};
    int64_t kinds[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double big_m[3] = {6.0, 12.0, 8.0};
    REFUSED(p3ss_new("RealSHT", 3, keys, kinds, big_m, NULL, &family, &state), "mmax=8 for nlon=12");
    EXPECT_TEXT("ValueError: mojolearn.fft: mmax must be between 1 and nlon // 2 + 1 = 7, got 8");
    double no_lat[2] = {0.0, 12.0};
    REFUSED(p3ss_new("RealSHT", 2, keys, kinds, no_lat, NULL, &family, &state), "nlat=0");
    EXPECT_TEXT("ValueError: mojolearn.fft: nlat and nlon must be positive, got 0 and 12");
}

static void smoke_p3sigspec(void) {
    p3ss_diffmap();
    p3ss_pelt();
    p3ss_wavelet_packet();
    p3ss_sht();
}

#endif /* MOJOLEARN_SMOKE_P3SIGSPEC_H */

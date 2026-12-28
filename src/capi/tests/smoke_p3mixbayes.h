/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3mixbayes.h: THE MIXEDMODELS (48) AND BAYES (49) FAMILIES THROUGH C (lane N-MIXBAYES, pass 3, 2026-12-06;
 * C_LIBRARY_PASS3_SPEC.md 7.1 row N-MIXBAYES, its deciding test). Included by capi/tests/capi_smoke.c AFTER its macros
 * (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and called as `smoke_p3mixbayes();` from main. capi_smoke runs from the
 * repository root (tools/ops/capi_smoke.sh: cd "$(dirname "$0")/../.."), so the oracle fixtures are read by their
 * repository paths; a fixture that cannot be read FAILS the case (never a silent skip).
 *
 * MIXEDMODELS against checks/oracle_fixtures/mixedmodels (statsmodels 0.15.0 GEE / MixedLM, lme4's Laplace objective in
 * float64 numpy for MixedGLM; tools/oracle/gen_mixed.py), each output compared as the fixture says
 * (|got - want| <= atol + rtol |want|, the tolerances its `out` lines carry):
 *   GEE      every case of GEE.oracle (3 families x 3 working correlations), made BY NAME with the arrays as values,
 *            family / cov_struct as their names, fit(maxiter=60, ctol=1e-8): params, bse (robust), cov_naive, scale,
 *            dep_params (gen_mixed.py:85-91)
 *   MixedLM  intercept_reml, intercept_ml, slope_reml: fe_params, cov_re, scale, bse_fe, llf (gen_mixed.py:113-120)
 *   MixedGLM binomial_intercept, poisson_intercept, poisson_slope: fe_params, cov_re, llf (gen_mixed.py:223-227)
 * and on the first GEE case: the SPECIFICATION handles (Gaussian(), Exchangeable() by name, freed before the fit) give
 * the same bits as the names; cov_params' RESULT is cov_params_default's bits; conf_int brackets params symmetrically;
 * predict() (the model's own rows) is finite, one value per row; two fits give the same bits (the digest's property;
 * digest_ itself is lane M-DIGEST's); the refusals in the doors' words (file:line beside each).
 * BAYES (MCMC): checks/oracle_fixtures/bayes holds the diagnostics' fixtures (rhat / ess / mcse / summary: lane F6b's
 * functions); MCMC's case is the properties its Python source states: chain c reads its own stream of the seed, so the
 * draws do not depend on how many chains run (bindings/mojolearn/bayes.py:328-329: 2 chains are the first 2 of 4,
 * bit for bit); the same seed gives the same draws, another seed others; every draw finite; diverging is 0 / 1 per draw;
 * last_state's three items; the refusals in the door's words. audit-p3-n-mixbayes (served where the lane refused):
 * group_by_chain=True's rank-3 shape over the flat words, run(extra_fields=...) and get_extra_fields' fields and order,
 * MCMC.summary's columns and var_names, a sampler's bad value refused at the run (Python's stage), GEE groups as exact
 * integers and as TEXT labels (the same bits, groups_ in their dtype), Results.model, conf_int's schema default.
 * Needs W1C (MOJOLEARN_VALUE_INTEGERS / _TEXTS, mojolearn_estimator_result, mojolearn_result_shape) and the SHARED
 * NEEDS of audit-p3-n-mixbayes-RESULT.md.
 */
#ifndef MOJOLEARN_SMOKE_P3MIXBAYES_H
#define MOJOLEARN_SMOKE_P3MIXBAYES_H

#define P3MB_SLOTS 8
#define P3MB_MAXP 8

typedef struct {
    int64_t rows, cols, re_cols, reml, family, cov, maxiter;
    double ctol;
    int n_in;
    int64_t in_n[P3MB_SLOTS];
    double *in[P3MB_SLOTS];
    int n_out;
    int64_t out_n[P3MB_SLOTS];
    double rtol[P3MB_SLOTS], atol[P3MB_SLOTS];
    double *out[P3MB_SLOTS];
} p3mb_case;

static char *p3mb_slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = n >= 0 ? (char *)malloc((size_t)n + 1) : NULL;
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    buf[got] = '\0';
    return buf;
}

static double p3mb_from_bits(long long v) {
    double d;
    memcpy(&d, &v, sizeof d);
    return d;
}

/* one float64 slot of an `in64` / `out` line: count values (int64 bit patterns) from `q` */
static double *p3mb_values(char **q, int64_t count) {
    double *v = (double *)calloc((size_t)(count > 0 ? count : 1), sizeof(double));
    for (int64_t i = 0; i < count; i++) v[i] = p3mb_from_bits(strtoll(*q, q, 10));
    return v;
}

/* case `name` of the oracle fixture at `path` (tools/oracle/oracle_fixture.py's format): 1 when read */
static int p3mb_read(const char *path, const char *name, p3mb_case *c) {
    memset(c, 0, sizeof *c);
    c->maxiter = -1;
    c->reml = -1;
    c->family = -1;
    c->cov = -1;
    c->re_cols = 1;
    c->ctol = NAN;
    char *text = p3mb_slurp(path);
    if (text == NULL) return 0;
    char needle[96];
    snprintf(needle, sizeof needle, "\ncase %s\n", name);
    char *at = strstr(text, needle);
    if (at == NULL) {
        free(text);
        return 0;
    }
    char *p = at + strlen(needle);
    while (*p) {
        char *eol = strchr(p, '\n');
        if (eol == NULL) eol = p + strlen(p);
        char word[16] = "";
        if (sscanf(p, "%15s", word) == 1) {
            if (strcmp(word, "end") == 0) break;
            char key[32] = "";
            long long v = 0;
            if (strcmp(word, "word") == 0 && sscanf(p, "word %31s %lld", key, &v) == 2) {
                if (strcmp(key, "ROWS") == 0) c->rows = v;
                if (strcmp(key, "COLS") == 0) c->cols = v;
                if (strcmp(key, "RE_COLS") == 0) c->re_cols = v;
                if (strcmp(key, "REML") == 0) c->reml = v;
                if (strcmp(key, "FAMILY") == 0) c->family = v;
                if (strcmp(key, "COV") == 0) c->cov = v;
                if (strcmp(key, "MAXITER") == 0) c->maxiter = v;
            } else if (strcmp(word, "float") == 0 && sscanf(p, "float %31s %lld", key, &v) == 2) {
                if (strcmp(key, "CTOL") == 0) c->ctol = p3mb_from_bits(v);
            } else if (strcmp(word, "in64") == 0 && c->n_in < P3MB_SLOTS) {
                char *q = p + 4;
                int64_t count = strtoll(q, &q, 10);
                (void)strtoll(q, &q, 10); /* the stride */
                c->in_n[c->n_in] = count;
                c->in[c->n_in++] = p3mb_values(&q, count);
            } else if (strcmp(word, "out") == 0 && c->n_out < P3MB_SLOTS) {
                char *q = p + 3;
                int64_t count = strtoll(q, &q, 10);
                (void)strtoll(q, &q, 10); /* the stride */
                while (*q == ' ') q++;
                while (*q && *q != ' ') q++; /* the mode: every mixed-models output is "plain" */
                c->rtol[c->n_out] = p3mb_from_bits(strtoll(q, &q, 10));
                c->atol[c->n_out] = p3mb_from_bits(strtoll(q, &q, 10));
                c->out_n[c->n_out] = count;
                c->out[c->n_out++] = p3mb_values(&q, count);
            }
        }
        p = *eol ? eol + 1 : eol;
    }
    free(text);
    return 1;
}

static void p3mb_free_case(p3mb_case *c) {
    for (int i = 0; i < c->n_in; i++) free(c->in[i]);
    for (int i = 0; i < c->n_out; i++) free(c->out[i]);
}

/* the fixture's comparison: |got - want| <= atol + rtol |want| (oracle_fixture.py:45) */
static int p3mb_near(const double *got, const double *want, int64_t n, double rtol, double atol, const char *what,
                     const char *where) {
    int ok = 1;
    for (int64_t i = 0; i < n; i++) {
        double tol = atol + rtol * fabs(want[i]);
        if (!(fabs(got[i] - want[i]) <= tol)) {
            CHECK(0, "%s %s[%lld]: got %.17g, want %.17g (rtol %g, atol %g)", where, what, (long long)i, got[i],
                  want[i], rtol, atol);
            ok = 0;
            break;
        }
    }
    return ok;
}

/* a fitted attribute as float64 (copied in that dtype); its element count into *count */
static int p3mb_attr(const char *est, int64_t state, const char *name, double *dst, int64_t cap, int64_t *count) {
    int64_t rows = 0, cols = 0, dtype = -1;
    int64_t rc = mojolearn_estimator_attribute(est, state, name, dst, cap * (int64_t)sizeof(double),
                                               MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype);
    CHECK(rc == 0, "%s.%s: %s", est, name, last_error());
    *count = rows * cols;
    return rc == 0;
}

/* an X-less query of a fitted state (a RESULT method: conf_int, cov_params, predict, get_samples, ...) with keywords */
static int64_t p3mb_query(const char *est, int64_t family, int64_t state, const char *method, int64_t n,
                          const char *const *keys, const int64_t *kinds, const double *numbers, const int64_t *integers,
                          const double *const *tuples, int64_t *result) {
    int64_t op = -1, query = -1;
    OK(mojolearn_estimator_method(est, method, 0, NULL, 0, NULL, &op, NULL, NULL, NULL, NULL, NULL, &query));
    double value = NAN;
    *result = 0;
    return mojolearn_member_call_named(family, state, op, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, n, keys, kinds, numbers,
                                       integers, NULL, tuples, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                                       NULL, NULL, query >= 0 ? query + 1 : 0, &value, result);
}

/* `p3mb_query` with text keywords (a TEXTS value: var_names) */
static int64_t p3mb_query_t(const char *est, int64_t family, int64_t state, const char *method, int64_t n,
                            const char *const *keys, const int64_t *kinds, const double *numbers,
                            const int64_t *integers, const char *const *texts, int64_t *result) {
    int64_t op = -1, query = -1;
    OK(mojolearn_estimator_method(est, method, 0, NULL, 0, NULL, &op, NULL, NULL, NULL, NULL, NULL, &query));
    double value = NAN;
    *result = 0;
    return mojolearn_member_call_named(family, state, op, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, n, keys, kinds, numbers,
                                       integers, texts, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                                       NULL, NULL, query >= 0 ? query + 1 : 0, &value, result);
}

/* a fit without data (the model's arrays are its constructor's) with keywords */
static int64_t p3mb_fit(int64_t family, int64_t state, int64_t n, const char *const *keys, const int64_t *kinds,
                        const double *numbers, const int64_t *integers, const char *const *texts) {
    return mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F64, NULL, 0, 0, MOJOLEARN_DTYPE_F64, NULL,
                                0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, n, keys, kinds, numbers, integers, texts,
                                NULL);
}

static const char *const P3MB_FAMILY_NAMES[3] = {"gaussian", "binomial", "poisson"};
static const char *const P3MB_COV_NAMES[3] = {"independence", "exchangeable", "autoregressive"};

/* a mixed model made BY NAME: endog, exog, groups (and exog_re when given) as ARRAY values, plus up to two text
 * parameters (family / cov_struct) or estimator handles */
static int64_t p3mb_model(const char *est, const p3mb_case *c, const double *exog_re, int64_t n_extra,
                          const char *const *extra_keys, const int64_t *extra_kinds, const char *const *extra_texts,
                          const int64_t *extra_handles, int64_t *family, int64_t *state) {
    const char *keys[6] = {"endog", "exog", "groups", NULL, NULL, NULL};
    int64_t kinds[6] = {MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_ARRAY, 0, 0, 0};
    double numbers[6] = {0.0, (double)c->cols, 0.0, 0.0, 0.0, 0.0};
    int64_t integers[6] = {c->rows, c->rows * c->cols, c->rows, 0, 0, 0};
    const char *texts[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    const double *tuples[6] = {c->in[0], c->in[1], c->in[2], NULL, NULL, NULL};
    int64_t n = 3;
    if (exog_re != NULL) {
        keys[n] = "exog_re";
        kinds[n] = MOJOLEARN_VALUE_ARRAY;
        numbers[n] = (double)c->re_cols;
        integers[n] = c->rows * c->re_cols;
        tuples[n] = exog_re;
        n++;
    }
    for (int64_t i = 0; i < n_extra && n < 6; i++, n++) {
        keys[n] = extra_keys[i];
        kinds[n] = extra_kinds[i];
        texts[n] = extra_texts != NULL ? extra_texts[i] : NULL;
        integers[n] = extra_handles != NULL ? extra_handles[i] : 0;
    }
    return mojolearn_estimator_new_with_handles(est, n, keys, kinds, numbers, integers, texts, tuples, NULL, family,
                                                state);
}

/* ---------------------------------------------------------------- GEE */

static void p3mb_gee_fit(int64_t family, int64_t state, double ctol) {
    const char *fk[2] = {"maxiter", "ctol"};
    int64_t fkinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT};
    double fnum[2] = {60.0, ctol};
    int64_t fint[2] = {60, 0};
    OK(p3mb_fit(family, state, 2, fk, fkinds, fnum, fint, NULL));
}

static double ctol_of(const p3mb_case *c) { return c->ctol; }

/* a GEE made BY NAME whose groups (or endog) is given in another value form: `gkind` / `gnumber` / `ginteger` /
 * `gtext` / `gtuple` the groups value (MOJOLEARN_VALUE_*), `endog_none` endog given as None (audit-p3-n-mixbayes) */
static int64_t p3mb_gee_with(const p3mb_case *c, int64_t gkind, double gnumber, int64_t ginteger, const char *gtext,
                             const double *gtuple, int endog_none, int64_t *family, int64_t *state) {
    const char *keys[5] = {"endog", "exog", "groups", "family", "cov_struct"};
    int64_t kinds[5] = {endog_none ? MOJOLEARN_VALUE_NONE : MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_ARRAY, gkind,
                        MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
    double numbers[5] = {0.0, (double)c->cols, gnumber, 0.0, 0.0};
    int64_t integers[5] = {endog_none ? 0 : c->rows, c->rows * c->cols, ginteger, 0, 0};
    const char *texts[5] = {NULL, NULL, gtext, P3MB_FAMILY_NAMES[c->family], P3MB_COV_NAMES[c->cov]};
    const double *tuples[5] = {endog_none ? NULL : c->in[0], c->in[1], gtuple, NULL, NULL};
    return mojolearn_estimator_new_with_handles("GEE", 5, keys, kinds, numbers, integers, texts, tuples, NULL, family,
                                                state);
}

/* the audit's cases (audit-p3-n-mixbayes), on the first GEE case: groups as exact integers and as TEXT labels fit the
 * same bits as the float labels and answer groups_ in their own dtype (Python keeps the labels' type: bindings/
 * mixedmodels_gee_door.mojo:200); ONE str and a scalar refused in the label encoder's words; endog None in
 * classical_input's words; conf_int without keywords equals alpha=0.05 (the schema's default, S1); Results.model is a
 * new unfitted state that fits to the same bits (decision (d)). Each fails when the form is wrong. */
static void p3mb_gee_audit_cases(const p3mb_case *c, int64_t family, int64_t state, double ctol, const double *params,
                                 int64_t np) {
    int64_t n = c->rows;
    int64_t f2 = -1, s2 = 0, rows = 0, cols = 0, dtype = -1;
    double again[P3MB_MAXP];
    int64_t na = 0;
    /* INTEGERS groups: the exact int64 labels */
    int64_t *ints = (int64_t *)calloc((size_t)n, sizeof(int64_t));
    for (int64_t i = 0; i < n; i++) ints[i] = (int64_t)c->in[2][i];
    OK(p3mb_gee_with(c, MOJOLEARN_VALUE_INTEGERS, 0.0, n, NULL, (const double *)(const void *)ints, 0, &f2, &s2));
    p3mb_gee_fit(f2, s2, ctol);
    if (p3mb_attr("GEE", s2, "params", again, P3MB_MAXP, &na))
        CHECK(na == np && memcmp(again, params, (size_t)np * sizeof(double)) == 0,
              "GEE integer groups fit other bits than the float labels");
    int64_t g_int[64];
    OK(mojolearn_estimator_attribute("GEE", s2, "groups_", g_int, (int64_t)sizeof g_int, -1, &rows, &cols, &dtype));
    CHECK(dtype == MOJOLEARN_DTYPE_I64, "GEE groups_ of integer labels: dtype %lld (Python keeps ints)", (long long)dtype);
    for (int64_t k = 1; k < rows * cols && dtype == MOJOLEARN_DTYPE_I64; k++)
        CHECK(g_int[k - 1] < g_int[k], "GEE groups_ not sorted at %lld", (long long)k);
    OK(mojolearn_member_free(f2, s2));
    /* TEXTS groups: labels whose code-point order is the numeric order ("g0007" < "g0012"), so the codes and the fit
     * are the float labels' */
    char *labels = (char *)calloc((size_t)n * 8 + 1, 1);
    for (int64_t i = 0; i < n; i++) snprintf(labels + 6 * i, 7, "g%04lld", (long long)ints[i]);
    OK(p3mb_gee_with(c, MOJOLEARN_VALUE_TEXTS, 0.0, n, labels, NULL, 0, &f2, &s2));
    p3mb_gee_fit(f2, s2, ctol);
    if (p3mb_attr("GEE", s2, "params", again, P3MB_MAXP, &na))
        CHECK(na == np && memcmp(again, params, (size_t)np * sizeof(double)) == 0,
              "GEE text groups fit other bits than the float labels");
    char g_text[1024];
    OK(mojolearn_estimator_attribute("GEE", s2, "groups_", g_text, (int64_t)sizeof g_text, -1, &rows, &cols, &dtype));
    CHECK(dtype == MOJOLEARN_DTYPE_TEXT && cols > 0 && cols <= (int64_t)sizeof g_text && g_text[0] == 'g'
              && g_text[cols - 1] == '\0',
          "GEE groups_ of text labels: dtype %lld, %lld bytes", (long long)dtype, (long long)cols);
    OK(mojolearn_member_free(f2, s2));
    free(labels);
    free(ints);
    /* ONE str: not a sequence of labels (bindings/classical_labels_door.mojo:470-471) */
    OK(p3mb_gee_with(c, MOJOLEARN_VALUE_TEXT, 0.0, 0, "abc", NULL, 0, &f2, &s2));
    REFUSED(p3mb_fit(f2, s2, 0, NULL, NULL, NULL, NULL, NULL), "GEE groups='abc'");
    EXPECT_TEXT("ValueError: mojolearn: y must be a sequence of labels");
    OK(mojolearn_member_free(f2, s2));
    /* a scalar: `_label_list`'s words with its type (:458) */
    OK(p3mb_gee_with(c, MOJOLEARN_VALUE_INT, 3.0, 3, NULL, NULL, 0, &f2, &s2));
    REFUSED(p3mb_fit(f2, s2, 0, NULL, NULL, NULL, NULL, NULL), "GEE groups=3");
    EXPECT_TEXT("TypeError: mojolearn: y must be a list, tuple, array or native buffer of labels, not int");
    OK(mojolearn_member_free(f2, s2));
    /* endog None: classical_input's sequence capture (bindings/sequential_inputs_door.mojo:170-171) */
    OK(p3mb_gee_with(c, MOJOLEARN_VALUE_ARRAY, 0.0, n, NULL, c->in[2], 1, &f2, &s2));
    REFUSED(p3mb_fit(f2, s2, 0, NULL, NULL, NULL, NULL, NULL), "GEE endog=None");
    EXPECT_TEXT("TypeError: inputs must contain numeric scalars");
    OK(mojolearn_member_free(f2, s2));
    /* conf_int() without keywords: the schema's alpha 0.05, packed by the host (S1) */
    int64_t r1 = 0, r2 = 0;
    double ci_default[2 * P3MB_MAXP], ci_given[2 * P3MB_MAXP];
    const char *ak[1] = {"alpha"};
    int64_t akinds[1] = {MOJOLEARN_VALUE_FLOAT};
    double anum[1] = {0.05};
    OK(p3mb_query("GEE", family, state, "conf_int", 0, NULL, NULL, NULL, NULL, NULL, &r1));
    OK(mojolearn_result_get(r1, "conf_int", ci_default, (int64_t)sizeof ci_default, MOJOLEARN_DTYPE_F64, &rows, &cols,
                            &dtype));
    OK(p3mb_query("GEE", family, state, "conf_int", 1, ak, akinds, anum, NULL, NULL, &r2));
    OK(mojolearn_result_get(r2, "conf_int", ci_given, (int64_t)sizeof ci_given, MOJOLEARN_DTYPE_F64, &rows, &cols,
                            &dtype));
    CHECK(rows * cols == 2 * np && memcmp(ci_default, ci_given, (size_t)(2 * np) * sizeof(double)) == 0,
          "GEE conf_int() differs from conf_int(alpha=0.05)");
    OK(mojolearn_result_free(r1));
    OK(mojolearn_result_free(r2));
    /* Results.model: a NEW unfitted state of the same words, which fits to the same bits */
    int64_t mr = 0, handle = 0, mfam = -1;
    OK(mojolearn_estimator_result(state, "model", &mr));
    OK(mojolearn_result_get(mr, "model", &handle, (int64_t)sizeof handle, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype));
    OK(mojolearn_result_get(mr, "family", &mfam, (int64_t)sizeof mfam, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype));
    OK(mojolearn_result_free(mr));
    CHECK(handle != 0 && handle != state, "GEE.model: handle %lld", (long long)handle);
    if (handle != 0) {
        p3mb_gee_fit(mfam, handle, ctol);
        if (p3mb_attr("GEE", handle, "params", again, P3MB_MAXP, &na))
            CHECK(na == np && memcmp(again, params, (size_t)np * sizeof(double)) == 0,
                  "GEE.model fits other bits than the model");
        OK(mojolearn_member_free(mfam, handle));
    }
}

static void p3mb_gee_case(const char *name, int extras) {
    p3mb_case c;
    const char *path = "src/checks/oracle_fixtures/mixedmodels/GEE.oracle";
    if (!p3mb_read(path, name, &c)) {
        CHECK(0, "GEE fixture %s case %s could not be read (run from the repository root)", path, name);
        return;
    }
    CHECK(c.n_in == 3 && c.n_out == 5 && c.family >= 0 && c.family < 3 && c.cov >= 0 && c.cov < 3,
          "GEE fixture case %s: %d inputs, %d outputs", name, c.n_in, c.n_out);
    if (c.n_in != 3 || c.n_out != 5 || c.family < 0 || c.family > 2 || c.cov < 0 || c.cov > 2) {
        p3mb_free_case(&c);
        return;
    }
    const char *ek[2] = {"family", "cov_struct"};
    int64_t ekinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
    const char *etexts[2] = {P3MB_FAMILY_NAMES[c.family], P3MB_COV_NAMES[c.cov]};
    int64_t family = -1, state = 0;
    OK(p3mb_model("GEE", &c, NULL, 2, ek, ekinds, etexts, NULL, &family, &state));
    p3mb_gee_fit(family, state, c.ctol);
    double params[P3MB_MAXP], bse[P3MB_MAXP], naive[P3MB_MAXP * P3MB_MAXP], scale[1], dep[1];
    int64_t np = 0, nb = 0, nn = 0, ns = 0, nd = 0;
    if (p3mb_attr("GEE", state, "params", params, P3MB_MAXP, &np) && np == c.out_n[0])
        p3mb_near(params, c.out[0], np, c.rtol[0], c.atol[0], "params", name);
    if (p3mb_attr("GEE", state, "bse", bse, P3MB_MAXP, &nb) && nb == c.out_n[1])
        p3mb_near(bse, c.out[1], nb, c.rtol[1], c.atol[1], "bse", name);
    if (p3mb_attr("GEE", state, "cov_naive", naive, P3MB_MAXP * P3MB_MAXP, &nn) && nn == c.out_n[2])
        p3mb_near(naive, c.out[2], nn, c.rtol[2], c.atol[2], "cov_naive", name);
    if (p3mb_attr("GEE", state, "scale", scale, 1, &ns))
        p3mb_near(scale, c.out[3], 1, c.rtol[3], c.atol[3], "scale", name);
    if (p3mb_attr("GEE", state, "dep_params", dep, 1, &nd))
        p3mb_near(dep, c.out[4], 1, c.rtol[4], c.atol[4], "dep_params", name);
    CHECK(np == c.out_n[0] && nb == c.out_n[1] && nn == c.out_n[2], "GEE %s: %lld params, %lld bse, %lld cov_naive",
          name, (long long)np, (long long)nb, (long long)nn);
    if (extras) {
        /* two fits, the same bits (the digest's property) */
        double again[P3MB_MAXP];
        int64_t na = 0;
        p3mb_gee_fit(family, state, c.ctol);
        if (p3mb_attr("GEE", state, "params", again, P3MB_MAXP, &na))
            CHECK(na == np && memcmp(again, params, (size_t)np * sizeof(double)) == 0, "GEE %s: a second fit differs",
                  name);
        /* the specifications by handle, freed before the fit: the same bits as the names */
        static const char *const spec_names[2][3] = {{"Gaussian", "Binomial", "Poisson"},
                                                     {"Independence", "Exchangeable", "Autoregressive"}};
        int64_t sf = -1, fam_spec = 0, cf = -1, cov_spec = 0;
        OK(mojolearn_estimator_new_named(spec_names[0][c.family], 0, NULL, NULL, NULL, NULL, NULL, NULL, &sf, &fam_spec));
        OK(mojolearn_estimator_new_named(spec_names[1][c.cov], 0, NULL, NULL, NULL, NULL, NULL, NULL, &cf, &cov_spec));
        int64_t hkinds[2] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_ESTIMATOR};
        int64_t handles[2] = {fam_spec, cov_spec};
        int64_t f2 = -1, s2 = 0;
        OK(p3mb_model("GEE", &c, NULL, 2, ek, hkinds, NULL, handles, &f2, &s2));
        OK(mojolearn_member_free(sf, fam_spec));
        OK(mojolearn_member_free(cf, cov_spec));
        p3mb_gee_fit(f2, s2, c.ctol);
        double by_handle[P3MB_MAXP];
        int64_t nh = 0;
        if (p3mb_attr("GEE", s2, "params", by_handle, P3MB_MAXP, &nh))
            CHECK(nh == np && memcmp(by_handle, params, (size_t)np * sizeof(double)) == 0,
                  "GEE %s: the specification handles fit other bits than the names", name);
        OK(mojolearn_member_free(f2, s2));
        /* cov_params(): cov_params_default's bits (bindings/mojolearn/mixedmodels.py:98-105) */
        int64_t result = 0, rows = 0, cols = 0, dtype = -1;
        double cov[P3MB_MAXP * P3MB_MAXP], cov_default[P3MB_MAXP * P3MB_MAXP];
        int64_t ncd = 0;
        OK(p3mb_query("GEE", family, state, "cov_params", 0, NULL, NULL, NULL, NULL, NULL, &result));
        OK(mojolearn_result_get(result, "cov_params", cov, (int64_t)sizeof cov, MOJOLEARN_DTYPE_F64, &rows, &cols,
                                &dtype));
        if (p3mb_attr("GEE", state, "cov_params_default", cov_default, P3MB_MAXP * P3MB_MAXP, &ncd))
            CHECK(rows * cols == ncd && memcmp(cov, cov_default, (size_t)ncd * sizeof(double)) == 0,
                  "GEE %s: cov_params() differs from cov_params_default", name);
        OK(mojolearn_result_free(result));
        /* conf_int(alpha=0.1): params -/+ z bse (bindings/mixedmodels_results_door.mojo:38-64) */
        const char *ak[1] = {"alpha"};
        int64_t akinds[1] = {MOJOLEARN_VALUE_FLOAT};
        double anum[1] = {0.1};
        double ci[2 * P3MB_MAXP];
        OK(p3mb_query("GEE", family, state, "conf_int", 1, ak, akinds, anum, NULL, NULL, &result));
        OK(mojolearn_result_get(result, "conf_int", ci, (int64_t)sizeof ci, MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype));
        CHECK(rows == np && cols == 2, "GEE %s conf_int: %lld x %lld", name, (long long)rows, (long long)cols);
        for (int64_t k = 0; k < np && rows == np && cols == 2; k++) {
            double lo = params[k] - ci[2 * k], hi = ci[2 * k + 1] - params[k];
            CHECK(lo > 0.0 && hi > 0.0 && fabs(lo - hi) <= 1e-12 * fabs(lo) + 1e-300,
                  "GEE %s conf_int row %lld: %g .. %g around %g", name, (long long)k, ci[2 * k], ci[2 * k + 1],
                  params[k]);
        }
        OK(mojolearn_result_free(result));
        anum[0] = 1.5; /* the door's own range words (bindings/mixedmodels_results_door.mojo:46-47) */
        REFUSED(p3mb_query("GEE", family, state, "conf_int", 1, ak, akinds, anum, NULL, NULL, &result),
                "conf_int alpha outside (0, 1)");
        EXPECT_TEXT("ValueError: conf_int: alpha must be in (0, 1)");
        /* predict(): the model's own rows */
        double *mu = (double *)calloc((size_t)c.rows, sizeof(double));
        OK(p3mb_query("GEE", family, state, "predict", 0, NULL, NULL, NULL, NULL, NULL, &result));
        OK(mojolearn_result_get(result, "predict", mu, c.rows * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64, &rows,
                                &cols, &dtype));
        CHECK(rows * (cols > 0 ? cols : 1) == c.rows, "GEE %s predict: %lld values for %lld rows", name,
              (long long)rows, (long long)c.rows);
        for (int64_t i = 0; i < c.rows; i++) CHECK(isfinite(mu[i]), "GEE %s predict[%lld] %g", name, (long long)i, mu[i]);
        free(mu);
        OK(mojolearn_result_free(result));
        /* the doors' refusals, word for word */
        const char *rk[1] = {"cov_type"};
        int64_t rkinds[1] = {MOJOLEARN_VALUE_TEXT};
        const char *rtexts[1] = {"jackknife"};
        /* keys, kinds and numbers hold n values (capi/mojolearn_core.h; a TEXT value's number is not read) */
        double ctnum[1] = {0.0};
        REFUSED(p3mb_fit(family, state, 1, rk, rkinds, ctnum, NULL, rtexts), "cov_type='jackknife'");
        EXPECT_TEXT("ValueError: GEE: cov_type must be 'robust', 'naive' or 'bias_reduced'");
        const char *gk[1] = {"family"};
        const char *gtexts[1] = {"gamma"};
        int64_t f3 = -1, s3 = 0;
        OK(p3mb_model("GEE", &c, NULL, 1, gk, rkinds, gtexts, NULL, &f3, &s3));
        REFUSED(p3mb_fit(f3, s3, 0, NULL, NULL, NULL, NULL, NULL), "family='gamma'");
        EXPECT_TEXT("ValueError: GEE: family must be Gaussian, Binomial or Poisson (got gamma)");
        OK(mojolearn_member_free(f3, s3));
        /* a specification's link judged by the model at its fit (bindings/mixedmodels_unpack.mojo:134-140) */
        const char *lk[1] = {"link"};
        int64_t lkinds[1] = {MOJOLEARN_VALUE_TEXT};
        const char *ltexts[1] = {"probit"};
        int64_t lf = -1, lspec = 0;
        double lnum[1] = {0.0};
        OK(mojolearn_estimator_new_named("Gaussian", 1, lk, lkinds, lnum, NULL, ltexts, NULL, &lf, &lspec));
        int64_t one_kind[1] = {MOJOLEARN_VALUE_ESTIMATOR};
        int64_t one_handle[1] = {lspec};
        OK(p3mb_model("GEE", &c, NULL, 1, gk, one_kind, NULL, one_handle, &f3, &s3));
        REFUSED(p3mb_fit(f3, s3, 0, NULL, NULL, NULL, NULL, NULL), "Gaussian(link='probit')");
        EXPECT_TEXT("ValueError: GEE: only the canonical link is available (identity for gaussian; got probit)");
        OK(mojolearn_member_free(f3, s3));
        OK(mojolearn_member_free(lf, lspec));
        /* Autoregressive(grid=False) (bindings/mixedmodels_unpack.mojo:157-162) */
        const char *qk[1] = {"grid"};
        int64_t qkinds[1] = {MOJOLEARN_VALUE_BOOL};
        double qnum[1] = {0.0};
        int64_t af = -1, aspec = 0;
        OK(mojolearn_estimator_new_named("Autoregressive", 1, qk, qkinds, qnum, NULL, NULL, NULL, &af, &aspec));
        const char *ck[1] = {"cov_struct"};
        one_handle[0] = aspec;
        OK(p3mb_model("GEE", &c, NULL, 1, ck, one_kind, NULL, one_handle, &f3, &s3));
        REFUSED(p3mb_fit(f3, s3, 0, NULL, NULL, NULL, NULL, NULL), "Autoregressive(grid=False)");
        EXPECT_TEXT("ValueError: GEE: Autoregressive(grid=False) is not available; the moment estimator of the "
                    "autoregressive parameter is used: pass Autoregressive(grid=True)");
        OK(mojolearn_member_free(f3, s3));
        OK(mojolearn_member_free(af, aspec));
        /* a specification is a value, never fitted (Python's object has no fit) */
        int64_t xf = -1, xspec = 0;
        OK(mojolearn_estimator_new_named("Exchangeable", 0, NULL, NULL, NULL, NULL, NULL, NULL, &xf, &xspec));
        REFUSED(p3mb_fit(xf, xspec, 0, NULL, NULL, NULL, NULL, NULL), "fit of a specification");
        OK(mojolearn_member_free(xf, xspec));
        p3mb_gee_audit_cases(&c, family, state, ctol_of(&c), params, np);
    }
    OK(mojolearn_member_free(family, state));
    p3mb_free_case(&c);
}

/* ---------------------------------------------------------------- MixedLM and MixedGLM */

static void p3mb_mixed_case(const char *est, const char *name) {
    p3mb_case c;
    char path[128];
    snprintf(path, sizeof path, "src/checks/oracle_fixtures/mixedmodels/%s.oracle", est);
    if (!p3mb_read(path, name, &c)) {
        CHECK(0, "%s fixture %s case %s could not be read (run from the repository root)", est, path, name);
        return;
    }
    int glmm = strcmp(est, "MixedGLM") == 0;
    int want_out = glmm ? 3 : 5;
    int want_in = c.re_cols > 1 ? 4 : 3;
    CHECK(c.n_in == want_in && c.n_out == want_out, "%s fixture case %s: %d inputs, %d outputs", est, name, c.n_in,
          c.n_out);
    if (c.n_in != want_in || c.n_out != want_out || (glmm && (c.family < 1 || c.family > 2))) {
        p3mb_free_case(&c);
        return;
    }
    const char *ek[1] = {"family"};
    int64_t ekinds[1] = {MOJOLEARN_VALUE_TEXT};
    const char *etexts[1] = {glmm ? P3MB_FAMILY_NAMES[c.family] : NULL};
    int64_t family = -1, state = 0;
    OK(p3mb_model(est, &c, c.re_cols > 1 ? c.in[3] : NULL, glmm ? 1 : 0, ek, ekinds, etexts, NULL, &family, &state));
    if (glmm) {
        OK(p3mb_fit(family, state, 0, NULL, NULL, NULL, NULL, NULL));
    } else {
        const char *fk[2] = {"reml", "method"}; /* the fixtures' tolerances are the simplex's */
        int64_t fkinds[2] = {MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_TEXT};
        double fnum[2] = {c.reml != 0 ? 1.0 : 0.0, 0.0};
        const char *ftext[2] = {NULL, "nm"};
        OK(p3mb_fit(family, state, 2, fk, fkinds, fnum, NULL, ftext));
    }
    double fe[P3MB_MAXP], cov_re[P3MB_MAXP * P3MB_MAXP], scalar[1], bse[P3MB_MAXP];
    int64_t nf = 0, nr = 0, ns = 0, nb = 0;
    if (p3mb_attr(est, state, "fe_params", fe, P3MB_MAXP, &nf) && nf == c.out_n[0])
        p3mb_near(fe, c.out[0], nf, c.rtol[0], c.atol[0], "fe_params", name);
    if (p3mb_attr(est, state, "cov_re", cov_re, P3MB_MAXP * P3MB_MAXP, &nr) && nr == c.out_n[1])
        p3mb_near(cov_re, c.out[1], nr, c.rtol[1], c.atol[1], "cov_re", name);
    CHECK(nf == c.out_n[0] && nr == c.out_n[1], "%s %s: %lld fe_params, %lld cov_re", est, name, (long long)nf,
          (long long)nr);
    int llf_at = glmm ? 2 : 4;
    if (!glmm) {
        if (p3mb_attr(est, state, "scale", scalar, 1, &ns))
            p3mb_near(scalar, c.out[2], 1, c.rtol[2], c.atol[2], "scale", name);
        if (p3mb_attr(est, state, "bse_fe", bse, P3MB_MAXP, &nb) && nb == c.out_n[3])
            p3mb_near(bse, c.out[3], nb, c.rtol[3], c.atol[3], "bse_fe", name);
    }
    if (p3mb_attr(est, state, "llf", scalar, 1, &ns))
        p3mb_near(scalar, c.out[llf_at], 1, c.rtol[llf_at], c.atol[llf_at], "llf", name);
    /* two fits, the same bits */
    double again[P3MB_MAXP];
    int64_t na = 0;
    if (glmm) {
        OK(p3mb_fit(family, state, 0, NULL, NULL, NULL, NULL, NULL));
    } else {
        const char *fk[2] = {"reml", "method"}; /* the fixtures' tolerances are the simplex's */
        int64_t fkinds[2] = {MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_TEXT};
        double fnum[2] = {c.reml != 0 ? 1.0 : 0.0, 0.0};
        const char *ftext[2] = {NULL, "nm"};
        OK(p3mb_fit(family, state, 2, fk, fkinds, fnum, NULL, ftext));
    }
    if (p3mb_attr(est, state, "fe_params", again, P3MB_MAXP, &na))
        CHECK(na == nf && memcmp(again, fe, (size_t)nf * sizeof(double)) == 0, "%s %s: a second fit differs", est, name);
    OK(mojolearn_member_free(family, state));
    p3mb_free_case(&c);
}

static void p3mb_mixed_refusals(void) {
    p3mb_case c;
    if (!p3mb_read("src/checks/oracle_fixtures/mixedmodels/MixedGLM.oracle", "binomial_intercept", &c)) {
        CHECK(0, "MixedGLM fixture binomial_intercept could not be read");
        return;
    }
    /* MixedGLM's family None is Gaussian, refused (bindings/mixedmodels_lmm_door.mojo:235-237) */
    int64_t family = -1, state = 0;
    OK(p3mb_model("MixedGLM", &c, NULL, 0, NULL, NULL, NULL, NULL, &family, &state));
    REFUSED(p3mb_fit(family, state, 0, NULL, NULL, NULL, NULL, NULL), "MixedGLM family None");
    EXPECT_TEXT("ValueError: MixedGLM: family must be Binomial or Poisson (use MixedLM for a Gaussian response)");
    OK(mojolearn_member_free(family, state));
    /* MixedLM's method (bindings/mixedmodels_lmm_door.mojo:93-99), fe_pen (:142-143), a missing endog (Python's
     * call words: the constructor's required arguments) */
    OK(p3mb_model("MixedLM", &c, NULL, 0, NULL, NULL, NULL, NULL, &family, &state));
    const char *mk[1] = {"method"};
    int64_t mkinds[1] = {MOJOLEARN_VALUE_TEXT};
    const char *mtexts[1] = {"newton"};
    double mtnum[1] = {0.0};
    REFUSED(p3mb_fit(family, state, 1, mk, mkinds, mtnum, NULL, mtexts), "MixedLM method='newton'");
    EXPECT_TEXT("ValueError: MixedLM: method must be 'bfgs', 'lbfgs', 'cg' or 'nm'; got newton");
    const char *pk[1] = {"fe_pen"};
    int64_t pkinds[1] = {MOJOLEARN_VALUE_FLOAT};
    double pnum[1] = {-1.0};
    REFUSED(p3mb_fit(family, state, 1, pk, pkinds, pnum, NULL, NULL), "MixedLM fe_pen -1");
    EXPECT_TEXT("ValueError: MixedLM: fe_pen must not be negative");
    OK(mojolearn_member_free(family, state));
    family = -1;
    state = 0;
    /* exog and groups given, endog not: Python's one missing argument (with several missing Python names them all,
     * which the reader's words do not: a doubt in the lane's RESULT) */
    const char *xk[2] = {"exog", "groups"};
    int64_t xkinds[2] = {MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_ARRAY};
    double xnum[2] = {(double)c.cols, 0.0};
    int64_t xint[2] = {c.rows * c.cols, c.rows};
    const double *xtup[2] = {c.in[1], c.in[2]};
    REFUSED(mojolearn_estimator_new_named("MixedLM", 2, xk, xkinds, xnum, xint, NULL, xtup, &family, &state),
            "MixedLM without endog");
    EXPECT_TEXT("TypeError: MixedLM.__init__() missing 1 required positional argument: 'endog'");
    p3mb_free_case(&c);
}

/* ---------------------------------------------------------------- MCMC */

/* an MCMC over NUTS(MultivariateNormalModel(0, I)) with `chains` chains, run with `seed`; its state (the spec handles
 * are freed before the run: their words were copied at construction) */
static int64_t p3mb_mcmc(int64_t chains, int64_t seed, int64_t *family) {
    static const double loc[2] = {0.0, 0.0};
    static const double cov[4] = {1.0, 0.0, 0.0, 1.0};
    const char *mk[2] = {"loc", "covariance_matrix"};
    int64_t mkinds[2] = {MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_ARRAY};
    double mnum[2] = {0.0, 2.0};
    int64_t mint[2] = {2, 4};
    const double *mtup[2] = {loc, cov};
    int64_t mf = -1, model = 0, sf = -1, sampler = 0, state = 0;
    OK(mojolearn_estimator_new_named("MultivariateNormalModel", 2, mk, mkinds, mnum, mint, NULL, mtup, &mf, &model));
    const char *sk[1] = {"model"};
    int64_t skinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    double snum[1] = {0.0};
    int64_t sint[1] = {model};
    OK(mojolearn_estimator_new_with_handles("NUTS", 1, sk, skinds, snum, sint, NULL, NULL, NULL, &sf, &sampler));
    const char *ck[4] = {"sampler", "num_warmup", "num_samples", "num_chains"};
    int64_t ckinds[4] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double cnum[4] = {0.0, 100.0, 100.0, (double)chains};
    int64_t cint[4] = {sampler, 100, 100, chains};
    OK(mojolearn_estimator_new_with_handles("MCMC", 4, ck, ckinds, cnum, cint, NULL, NULL, NULL, family, &state));
    OK(mojolearn_member_free(mf, model));
    OK(mojolearn_member_free(sf, sampler));
    const char *rk[1] = {"rng_key"};
    int64_t rkinds[1] = {MOJOLEARN_VALUE_INT};
    double rnum[1] = {(double)seed};
    int64_t rint[1] = {seed};
    OK(p3mb_fit(*family, state, 1, rk, rkinds, rnum, rint, NULL));
    return state;
}

/* the flat draws of site `name` (rows x cols float32) into a new buffer */
static float *p3mb_draws(int64_t family, int64_t state, const char *name, int64_t *rows, int64_t *cols) {
    int64_t result = 0, dtype = -1;
    *rows = 0;
    *cols = 0;
    OK(p3mb_query("MCMC", family, state, "get_samples", 0, NULL, NULL, NULL, NULL, NULL, &result));
    OK(mojolearn_result_get(result, name, NULL, 0, -1, rows, cols, &dtype));
    int64_t n = *rows * (*cols > 0 ? *cols : 1);
    float *v = (float *)calloc((size_t)(n > 0 ? n : 1), sizeof(float));
    OK(mojolearn_result_get(result, name, v, n * (int64_t)sizeof(float), MOJOLEARN_DTYPE_F32, rows, cols, &dtype));
    OK(mojolearn_result_free(result));
    return v;
}

static void p3mb_mcmc_case(void) {
    int64_t f2 = -1, f4 = -1, f4b = -1, f4c = -1;
    int64_t s2 = p3mb_mcmc(2, 7, &f2);
    int64_t s4 = p3mb_mcmc(4, 7, &f4);
    int64_t s4b = p3mb_mcmc(4, 7, &f4b);
    int64_t s4c = p3mb_mcmc(4, 8, &f4c);
    int64_t r2 = 0, c2 = 0, r4 = 0, c4 = 0, rb = 0, cb = 0, rc = 0, cc = 0;
    float *x2 = p3mb_draws(f2, s2, "x", &r2, &c2);
    float *x4 = p3mb_draws(f4, s4, "x", &r4, &c4);
    float *x4b = p3mb_draws(f4b, s4b, "x", &rb, &cb);
    float *x4c = p3mb_draws(f4c, s4c, "x", &rc, &cc);
    CHECK(r2 == 200 && c2 == 2 && r4 == 400 && c4 == 2, "MCMC x: %lld x %lld (2 chains), %lld x %lld (4 chains)",
          (long long)r2, (long long)c2, (long long)r4, (long long)c4);
    if (r2 == 200 && c2 == 2 && r4 == 400 && c4 == 2 && rb == 400 && rc == 400) {
        /* chain c reads its own stream: 2 chains are the first 2 of 4, bit for bit (bindings/mojolearn/bayes.py:328) */
        CHECK(memcmp(x2, x4, 400 * sizeof(float)) == 0, "MCMC: the draws of 2 chains are not the first 2 of 4");
        CHECK(memcmp(x4, x4b, 800 * sizeof(float)) == 0, "MCMC: the same seed gave other draws");
        CHECK(memcmp(x4, x4c, 800 * sizeof(float)) != 0, "MCMC: another seed gave the same draws");
        for (int i = 0; i < 800; i++) CHECK(isfinite(x4[i]), "MCMC x[%d] = %g", i, (double)x4[i]);
    }
    free(x2);
    free(x4);
    free(x4b);
    free(x4c);
    /* a site the target has not is absent (Python's dict has no such key): SHARED NEED R1-E */
    int64_t result = 0, rows = 0, cols = 0, dtype = -1;
    OK(p3mb_query("MCMC", f4, s4, "get_samples", 0, NULL, NULL, NULL, NULL, NULL, &result));
    int64_t count = -1;
    OK(mojolearn_result_count(result, &count));
    CHECK(count == 1, "MCMC get_samples of MultivariateNormalModel: %lld names (Python: one, 'x')", (long long)count);
    OK(mojolearn_result_free(result));
    /* get_extra_fields: 'diverging' (NumPyro's default), 0 or 1 per draw */
    OK(p3mb_query("MCMC", f4, s4, "get_extra_fields", 0, NULL, NULL, NULL, NULL, NULL, &result));
    int64_t div[400];
    OK(mojolearn_result_get(result, "diverging", div, (int64_t)sizeof div, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype));
    CHECK(rows * (cols > 0 ? cols : 1) == 400, "MCMC diverging: %lld values", (long long)(rows * (cols > 0 ? cols : 1)));
    for (int i = 0; i < 400; i++) CHECK(div[i] == 0 || div[i] == 1, "MCMC diverging[%d] = %lld", i, (long long)div[i]);
    OK(mojolearn_result_free(result));
    /* last_state: z, step_size, inverse_mass_matrix */
    int64_t items = -1;
    OK(mojolearn_estimator_attribute_items("MCMC", s4, "last_state", &items));
    CHECK(items == 3, "MCMC last_state: %lld items", (long long)items);
    float z[8];
    OK(mojolearn_estimator_attribute_item("MCMC", s4, "last_state", 0, z, (int64_t)sizeof z, -1, &rows, &cols, &dtype));
    CHECK(rows == 4 && cols == 2, "MCMC last_state z: %lld x %lld", (long long)rows, (long long)cols);
    /* audit-p3-n-mixbayes: served where the lane refused. THE SHAPES (bindings/bayes_mcmc_door.mojo:552-592): flat
     * x is (chains * draws, 2), diverging (chains * draws,); group_by_chain=True (chains, draws, 2) and (chains,
     * draws), the same chain-major words */
    int64_t rank = -1, shape[8] = {0};
    OK(p3mb_query("MCMC", f4, s4, "get_samples", 0, NULL, NULL, NULL, NULL, NULL, &result));
    OK(mojolearn_result_shape(result, "x", &rank, shape));
    CHECK(rank == 2 && shape[0] == 400 && shape[1] == 2, "MCMC flat x: rank %lld (%lld, %lld)", (long long)rank,
          (long long)shape[0], (long long)shape[1]);
    float flat[800], grouped[800];
    OK(mojolearn_result_get(result, "x", flat, (int64_t)sizeof flat, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
    OK(mojolearn_result_free(result));
    const char *gk[1] = {"group_by_chain"};
    int64_t gkinds[1] = {MOJOLEARN_VALUE_BOOL};
    double gnum[1] = {1.0};
    OK(p3mb_query("MCMC", f4, s4, "get_samples", 1, gk, gkinds, gnum, NULL, NULL, &result));
    OK(mojolearn_result_shape(result, "x", &rank, shape));
    CHECK(rank == 3 && shape[0] == 4 && shape[1] == 100 && shape[2] == 2, "MCMC grouped x: rank %lld (%lld, %lld, %lld)",
          (long long)rank, (long long)shape[0], (long long)shape[1], (long long)shape[2]);
    OK(mojolearn_result_get(result, "x", grouped, (int64_t)sizeof grouped, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
    CHECK(memcmp(flat, grouped, sizeof flat) == 0, "MCMC grouped x holds other words than the flat draws");
    OK(mojolearn_result_free(result));
    OK(p3mb_query("MCMC", f4, s4, "get_extra_fields", 1, gk, gkinds, gnum, NULL, NULL, &result));
    OK(mojolearn_result_shape(result, "diverging", &rank, shape));
    CHECK(rank == 2 && shape[0] == 4 && shape[1] == 100, "MCMC grouped diverging: rank %lld", (long long)rank);
    OK(mojolearn_result_free(result));
    OK(p3mb_query("MCMC", f4, s4, "get_extra_fields", 0, NULL, NULL, NULL, NULL, NULL, &result));
    OK(mojolearn_result_shape(result, "diverging", &rank, shape));
    CHECK(rank == 1 && shape[0] == 400, "MCMC flat diverging: rank %lld", (long long)rank);
    OK(mojolearn_result_free(result));
    /* run(extra_fields=('tree_depth', 'accept_prob')): get_extra_fields answers diverging and these, in the door's
     * fixed order accept_prob, potential_energy, diverging, num_steps, tree_depth (:578-591) */
    const char *ek[2] = {"rng_key", "extra_fields"};
    int64_t ekinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXTS};
    double enum_[2] = {7.0, 0.0};
    int64_t eint[2] = {7, 2};
    static const char fields[] = "tree_depth\0accept_prob";
    const char *etexts[2] = {NULL, fields};
    OK(p3mb_fit(f4, s4, 2, ek, ekinds, enum_, eint, etexts));
    OK(p3mb_query("MCMC", f4, s4, "get_extra_fields", 0, NULL, NULL, NULL, NULL, NULL, &result));
    OK(mojolearn_result_count(result, &count));
    CHECK(count == 3, "MCMC get_extra_fields after extra_fields=(2 names): %lld fields", (long long)count);
    char fname[32];
    int64_t flen = 0;
    OK(mojolearn_result_name(result, 0, fname, (int64_t)sizeof fname, &flen));
    CHECK(strcmp(fname, "accept_prob") == 0, "MCMC get_extra_fields' first field: %s", fname);
    OK(mojolearn_result_name(result, 2, fname, (int64_t)sizeof fname, &flen));
    CHECK(strcmp(fname, "tree_depth") == 0, "MCMC get_extra_fields' last field: %s", fname);
    OK(mojolearn_result_free(result));
    static const char bogus[] = "bogus";
    etexts[1] = bogus;
    eint[1] = 1;
    REFUSED(p3mb_fit(f4, s4, 2, ek, ekinds, enum_, eint, etexts), "extra_fields=('bogus',)");
    EXPECT_TEXT("ValueError: MCMC.run: unknown extra field bogus; the fields are accept_prob, potential_energy, "
                "diverging, num_steps and tree_depth");
    /* MCMC.summary: the target's one site, seven columns of its two parameters (rank 1), each finite */
    OK(p3mb_fit(f4, s4, 1, ek, ekinds, enum_, eint, NULL));
    OK(p3mb_query("MCMC", f4, s4, "summary", 0, NULL, NULL, NULL, NULL, NULL, &result));
    OK(mojolearn_result_count(result, &count));
    CHECK(count == 7, "MCMC.summary of one site: %lld fields", (long long)count);
    double col[2];
    /* lane adapters-thin (row 10): the dict of dicts by DOTTED names, the RESULT's one nesting grammar (was "x__mean") */
    static const char *const columns[7] = {"x.mean", "x.sd", "x.mcse_mean", "x.mcse_sd", "x.ess_bulk", "x.ess_tail",
                                           "x.r_hat"};
    for (int k = 0; k < 7; k++) {
        OK(mojolearn_result_get(result, columns[k], col, (int64_t)sizeof col, MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype));
        CHECK(rows * (cols > 0 ? cols : 1) == 2 && isfinite(col[0]) && isfinite(col[1]), "MCMC.summary %s", columns[k]);
    }
    OK(mojolearn_result_free(result));
    const char *vk[1] = {"var_names"};
    int64_t vkinds[1] = {MOJOLEARN_VALUE_TEXTS};
    int64_t vint[1] = {1};
    static const char coef[] = "coef";
    const char *vtexts[1] = {coef};
    double vnum[1] = {0.0};
    REFUSED(p3mb_query_t("MCMC", f4, s4, "summary", 1, vk, vkinds, vnum, vint, vtexts, &result),
            "summary(var_names=['coef'])");
    EXPECT_TEXT("ValueError: mojolearn.bayes.summary: var_names names coef, which is not in the data");
    /* the door's refusals: rng_key < 0 (bindings/bayes_mcmc_door.mojo:388-389), num_samples < 1 (:331, `_int`) */
    const char *rk[1] = {"rng_key"};
    int64_t rkinds[1] = {MOJOLEARN_VALUE_INT};
    double rnum[1] = {-1.0};
    int64_t rint[1] = {-1};
    REFUSED(p3mb_fit(f4, s4, 1, rk, rkinds, rnum, rint, NULL), "rng_key=-1");
    EXPECT_TEXT("ValueError: MCMC.run: rng_key must be a non-negative integer seed");
    OK(mojolearn_member_free(f2, s2));
    OK(mojolearn_member_free(f4, s4));
    OK(mojolearn_member_free(f4b, s4b));
    OK(mojolearn_member_free(f4c, s4c));
    /* num_samples=0, read at run */
    int64_t mf = -1, model = 0, sf = -1, sampler = 0, family = -1, state = 0;
    static const double loc[1] = {0.0};
    static const double cov[1] = {1.0};
    const char *mk[2] = {"loc", "covariance_matrix"};
    int64_t mkinds[2] = {MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_ARRAY};
    double mnum[2] = {0.0, 1.0};
    int64_t mint[2] = {1, 1};
    const double *mtup[2] = {loc, cov};
    OK(mojolearn_estimator_new_named("MultivariateNormalModel", 2, mk, mkinds, mnum, mint, NULL, mtup, &mf, &model));
    const char *sk[1] = {"model"};
    int64_t skinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    double snum[1] = {0.0};
    int64_t sint[1] = {model};
    OK(mojolearn_estimator_new_with_handles("RandomWalkMetropolis", 1, sk, skinds, snum, sint, NULL, NULL, NULL, &sf,
                                            &sampler));
    const char *ck[3] = {"sampler", "num_warmup", "num_samples"};
    int64_t ckinds[3] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double cnum[3] = {0.0, 10.0, 0.0};
    int64_t cint[3] = {sampler, 10, 0};
    OK(mojolearn_estimator_new_with_handles("MCMC", 3, ck, ckinds, cnum, cint, NULL, NULL, NULL, &family, &state));
    REFUSED(p3mb_fit(family, state, 0, NULL, NULL, NULL, NULL, NULL), "num_samples=0");
    EXPECT_TEXT("ValueError: MCMC: num_samples must be at least 1, got 0");
    OK(mojolearn_member_free(family, state));
    /* a sampler's non-positive scale, in the door's words (bindings/bayes_mcmc_door.mojo:128-132, :358), AT THE RUN as
     * in Python (its classes only store their arguments: bindings/mojolearn/bayes.py:195-197; audit-p3-n-mixbayes moved
     * the check from the construction, SHARED NEED R1-H) */
    const char *bk[2] = {"model", "scale"};
    int64_t bkinds[2] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_FLOAT};
    double bnum[2] = {0.0, -1.0};
    int64_t bint[2] = {model, 0};
    int64_t bf = -1, bad = 0;
    OK(mojolearn_estimator_new_with_handles("RandomWalkMetropolis", 2, bk, bkinds, bnum, bint, NULL, NULL, NULL, &bf,
                                            &bad));
    cint[0] = bad;
    cnum[2] = 10.0;
    cint[2] = 10;
    OK(mojolearn_estimator_new_with_handles("MCMC", 3, ck, ckinds, cnum, cint, NULL, NULL, NULL, &family, &state));
    REFUSED(p3mb_fit(family, state, 0, NULL, NULL, NULL, NULL, NULL), "RandomWalkMetropolis(scale=-1.0) at run");
    EXPECT_TEXT("ValueError: RandomWalkMetropolis: scale must be positive, got -1.0");
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(bf, bad));
    OK(mojolearn_member_free(sf, sampler));
    OK(mojolearn_member_free(mf, model));
}

static void smoke_p3mixbayes(void) {
    static const char *const gee_cases[9] = {
        "gaussian_independence", "gaussian_exchangeable", "gaussian_autoregressive", "binomial_independence",
        "binomial_exchangeable", "binomial_autoregressive", "poisson_independence", "poisson_exchangeable",
        "poisson_autoregressive"};
    for (int i = 0; i < 9; i++) p3mb_gee_case(gee_cases[i], i == 1);
    p3mb_mixed_case("MixedLM", "intercept_reml");
    p3mb_mixed_case("MixedLM", "intercept_ml");
    p3mb_mixed_case("MixedLM", "slope_reml");
    p3mb_mixed_case("MixedGLM", "binomial_intercept");
    p3mb_mixed_case("MixedGLM", "poisson_intercept");
    p3mb_mixed_case("MixedGLM", "poisson_slope");
    p3mb_mixed_refusals();
    p3mb_mcmc_case();
    printf("capi_smoke: p3mixbayes done\n");
}

#endif /* MOJOLEARN_SMOKE_P3MIXBAYES_H */

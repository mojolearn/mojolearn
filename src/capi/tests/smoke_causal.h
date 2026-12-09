/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_causal.h: the CAUSAL family through the C library (lane causal, E3a META-CAUSAL, 2026-12-07),
 * included by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error / int64_bits). Part
 * "causal".
 *
 * THE DECIDING TEST (C_LIBRARY_PASS3_SPEC.md 7.2 row E3a): every case of checks/oracle_fixtures/causal/
 * NearestNeighborMatch.oracle (causalml 0.18.0, written offline by tools/oracle/gen_causal.py; read here from the
 * repository: the smoke runs from its root) is matched through the C library and its pairs compared exactly, as
 * checks/native_tests compare the Python door's RUN. The other classes are checked on cases derived by hand (the
 * IPW Hajek estimate of four rows with given scores, a linear S- and T-learner effect recovered exactly within the
 * float32 solve), by properties (scores inside clip_bounds, fit_predict equal to predict, folds in range, finite
 * estimates and intervals around them) and by the doors' refusals word for word at the point of the fit where the
 * Python door raises them (a constructor field, a nested model of another class).
 *
 * The treatment and the given scores are method KEYWORDS (MOJOLEARN_VALUE_NUMBERS: integers[i] the count, tuples[i]
 * the float64 values); X is float32 rows (a NearestNeighborMatch score float64, read as given); y float64; every
 * read keeps its output in a RESULT.
 *
 * Lane csmoke2-a (2026-12-09): the member checks the case form expresses moved to member_cases_csmoke_a.json
 * (causal_propensity_*, causal_ipw_*, causal_meta_*, causal_dr_*; C recoverable at 830ccb6d3b). Here stay the oracle
 * file match (expectations read from checks/oracle_fixtures at run time, the pairs sorted into codes) and the checks
 * waiting on a form (an element less than another; an estimator-valued construct parameter).
 */
#ifndef MOJOLEARN_SMOKE_CAUSAL_H
#define MOJOLEARN_SMOKE_CAUSAL_H

#include <string.h>
#include <math.h>
#include <stdlib.h>

enum { CSL_SLOTS = 4, CSL_NAMES = 8, CSL_KEYS = 8 };

/* ---- the oracle fixture reader (tools/oracle/oracle_fixture.py's format) */

typedef struct {
    char name[64];
    int n_words, n_floats, n_in, n_out;
    char word_key[CSL_NAMES][32];
    int64_t word_value[CSL_NAMES];
    char float_key[CSL_NAMES][32];
    double float_value[CSL_NAMES];
    int64_t in_count[CSL_SLOTS];
    double *in[CSL_SLOTS];
    int64_t out_count[CSL_SLOTS];
    double *out[CSL_SLOTS];
} csl_case;

static void csl_free_case(csl_case *c) {
    for (int i = 0; i < c->n_in; i++) free(c->in[i]);
    for (int i = 0; i < c->n_out; i++) free(c->out[i]);
    memset(c, 0, sizeof *c);
}

static double *csl_values(FILE *f, int64_t count) {
    double *v = (double *)malloc(sizeof(double) * (size_t)(count > 0 ? count : 1));
    for (int64_t i = 0; i < count; i++) {
        long long bits = 0;
        if (fscanf(f, "%lld", &bits) != 1) bits = 0;
        v[i] = int64_bits((int64_t)bits);
    }
    return v;
}

static int csl_next(FILE *f, csl_case *c) {
    char tok[64];
    int in_case = 0;
    csl_free_case(c);
    while (fscanf(f, "%63s", tok) == 1) {
        if (!strcmp(tok, "case")) {
            if (fscanf(f, "%63s", c->name) != 1) return 0;
            in_case = 1;
        } else if (!strcmp(tok, "end")) {
            if (in_case) return 1;
        } else if (!strcmp(tok, "word") && c->n_words < CSL_NAMES) {
            long long v = 0;
            if (fscanf(f, "%31s %lld", c->word_key[c->n_words], &v) == 2) c->word_value[c->n_words++] = (int64_t)v;
        } else if (!strcmp(tok, "float") && c->n_floats < CSL_NAMES) {
            long long v = 0;
            if (fscanf(f, "%31s %lld", c->float_key[c->n_floats], &v) == 2)
                c->float_value[c->n_floats++] = int64_bits((int64_t)v);
        } else if (!strcmp(tok, "in64") && c->n_in < CSL_SLOTS) {
            long long n = 0, cols = 0;
            if (fscanf(f, "%lld %lld", &n, &cols) != 2) return 0;
            c->in_count[c->n_in] = n;
            c->in[c->n_in++] = csl_values(f, n);
        } else if (!strcmp(tok, "out") && c->n_out < CSL_SLOTS) {
            long long n = 0, cols = 0, rtol = 0, atol = 0;
            char kind[32];
            if (fscanf(f, "%lld %lld %31s %lld %lld", &n, &cols, kind, &rtol, &atol) != 5) return 0;
            c->out_count[c->n_out] = n;
            c->out[c->n_out++] = csl_values(f, n);
        } else if (!strcmp(tok, "op")) {
            if (fscanf(f, "%63s", tok) != 1) return 0;
        } else {
            int ch;
            while ((ch = fgetc(f)) != EOF && ch != '\n') {
            }
        }
    }
    return 0;
}

static int64_t csl_word(const csl_case *c, const char *key) {
    for (int i = 0; i < c->n_words; i++)
        if (!strcmp(c->word_key[i], key)) return c->word_value[i];
    CHECK(0, "fixture case %s has no word %s", c->name, key);
    return 0;
}

static double csl_float(const csl_case *c, const char *key) {
    for (int i = 0; i < c->n_floats; i++)
        if (!strcmp(c->float_key[i], key)) return c->float_value[i];
    CHECK(0, "fixture case %s has no float %s", c->name, key);
    return 0.0;
}

/* ---- named values (constructor values and method keywords) */

typedef struct {
    int n;
    const char *keys[CSL_KEYS];
    int64_t kinds[CSL_KEYS];
    double numbers[CSL_KEYS];
    int64_t integers[CSL_KEYS];
    const char *texts[CSL_KEYS];
    const double *tuples[CSL_KEYS];
    const int64_t *handles[CSL_KEYS];
} csl_kw;

static void csl_array(csl_kw *k, const char *key, const double *values, int64_t count) {
    k->keys[k->n] = key;
    k->kinds[k->n] = MOJOLEARN_VALUE_NUMBERS;
    k->numbers[k->n] = 0.0;
    k->integers[k->n] = count;
    k->texts[k->n] = NULL;
    k->handles[k->n] = NULL;
    k->tuples[k->n++] = values;
}

static void csl_number(csl_kw *k, const char *key, double value) {
    k->keys[k->n] = key;
    k->kinds[k->n] = MOJOLEARN_VALUE_FLOAT;
    k->numbers[k->n] = value;
    k->integers[k->n] = 0;
    k->texts[k->n] = NULL;
    k->handles[k->n] = NULL;
    k->tuples[k->n++] = NULL;
}

static void csl_int(csl_kw *k, const char *key, int64_t value) {
    k->keys[k->n] = key;
    k->kinds[k->n] = MOJOLEARN_VALUE_INT;
    k->numbers[k->n] = (double)value;
    k->integers[k->n] = value;
    k->texts[k->n] = NULL;
    k->handles[k->n] = NULL;
    k->tuples[k->n++] = NULL;
}

static void csl_bool(csl_kw *k, const char *key, int value) {
    k->keys[k->n] = key;
    k->kinds[k->n] = MOJOLEARN_VALUE_BOOL;
    k->numbers[k->n] = value ? 1.0 : 0.0;
    k->integers[k->n] = value;
    k->texts[k->n] = NULL;
    k->handles[k->n] = NULL;
    k->tuples[k->n++] = NULL;
}

static void csl_estimator(csl_kw *k, const char *key, int64_t handle) {
    k->keys[k->n] = key;
    k->kinds[k->n] = MOJOLEARN_VALUE_ESTIMATOR;
    k->numbers[k->n] = 0.0;
    k->integers[k->n] = handle;
    k->texts[k->n] = NULL;
    k->handles[k->n] = NULL;
    k->tuples[k->n++] = NULL;
}

static int64_t csl_new(const char *est, const csl_kw *k, int64_t *family, int64_t *state) {
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_with_handles(est, k->n, k->n ? k->keys : NULL, k->n ? k->kinds : NULL,
                                                k->n ? k->numbers : NULL, k->n ? k->integers : NULL,
                                                k->n ? k->texts : NULL, k->n ? k->tuples : NULL,
                                                k->n ? k->handles : NULL, family, state);
}

/* fit with X (rows x cols float32, NULL: none), y (n float64, NULL: none) and the keywords */
static int64_t csl_fit(int64_t family, int64_t state, const float *x, int64_t rows, int64_t cols, const double *y,
                       int64_t n, const csl_kw *k) {
    return mojolearn_member_fit(family, state, x, x ? rows : 0, x ? cols : 0, MOJOLEARN_DTYPE_F32, y, y ? n : 0,
                                y ? 1 : 0, MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F64, 0, 0, 0, NULL, 0, 0, 0, k->n,
                                k->n ? k->keys : NULL, k->n ? k->kinds : NULL, k->n ? k->numbers : NULL,
                                k->n ? k->integers : NULL, k->n ? k->texts : NULL, k->n ? k->tuples : NULL);
}

/* a read (op PREDICT, `query` -1: the plain one) of X (rows x cols of x_dtype; NULL: none) and y (float64; NULL):
 * its RESULT handle, 0 when refused */
static int64_t csl_read(int64_t family, int64_t state, int64_t query, const void *x, int64_t rows, int64_t cols,
                        int64_t x_dtype, const double *y, const csl_kw *k) {
    int64_t result = 0;
    int64_t rc = mojolearn_member_call_named(
        family, state, MOJOLEARN_OP_PREDICT, x, x ? rows : 0, x ? cols : 0, x_dtype, y, y ? rows : 0, y ? 1 : 0,
        MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F64, k->n, k->n ? k->keys : NULL, k->n ? k->kinds : NULL,
        k->n ? k->numbers : NULL, k->n ? k->integers : NULL, k->n ? k->texts : NULL, k->n ? k->tuples : NULL,
        k->n ? k->handles : NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
        query >= 0 ? query + 1 : 0, NULL, &result);
    return rc ? 0 : result;
}

/* RESULT field `name` as float64 into a fresh buffer (*count its elements); NULL when refused */
static double *csl_field(int64_t result, const char *name, int64_t *count) {
    int64_t rows = 0, cols = 0, dtype = -1;
    *count = -1;
    if (result <= 0) return NULL;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) {
        CHECK(0, "RESULT field %s refused: %s", name, last_error());
        return NULL;
    }
    int64_t n = rows * (cols > 0 ? cols : 1);
    double *buf = (double *)malloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
    if (n > 0 && mojolearn_result_get(result, name, buf, (int64_t)sizeof(double) * n, MOJOLEARN_DTYPE_F64, &rows,
                                      &cols, &dtype) != 0) {
        CHECK(0, "RESULT field %s copy refused: %s", name, last_error());
        free(buf);
        return NULL;
    }
    *count = n;
    return buf;
}

/* RESULT field `name` as int64 into a fresh buffer */
static int64_t *csl_field_i64(int64_t result, const char *name, int64_t *count) {
    int64_t rows = 0, cols = 0, dtype = -1;
    *count = -1;
    if (result <= 0) return NULL;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) {
        CHECK(0, "RESULT field %s refused: %s", name, last_error());
        return NULL;
    }
    int64_t n = rows * (cols > 0 ? cols : 1);
    int64_t *buf = (int64_t *)malloc(sizeof(int64_t) * (size_t)(n > 0 ? n : 1));
    if (n > 0 && mojolearn_result_get(result, name, buf, (int64_t)sizeof(int64_t) * n, MOJOLEARN_DTYPE_I64, &rows,
                                      &cols, &dtype) != 0) {
        CHECK(0, "RESULT field %s copy refused: %s", name, last_error());
        free(buf);
        return NULL;
    }
    *count = n;
    return buf;
}

/* a fitted attribute as float64 into a fresh buffer; NULL when refused */
static double *csl_attr(const char *est, int64_t state, const char *attr, int64_t *count) {
    int64_t rows = 0, cols = 0, dtype = -1;
    *count = -1;
    if (mojolearn_estimator_attribute(est, state, attr, NULL, 0, -1, &rows, &cols, &dtype) != 0) {
        CHECK(0, "%s.%s refused: %s", est, attr, last_error());
        return NULL;
    }
    int64_t n = rows * cols;
    double *buf = (double *)malloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
    if (n > 0 && mojolearn_estimator_attribute(est, state, attr, buf, (int64_t)sizeof(double) * n,
                                               MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype) != 0) {
        CHECK(0, "%s.%s copy refused: %s", est, attr, last_error());
        free(buf);
        return NULL;
    }
    *count = n;
    return buf;
}

static double csl_scalar(const char *est, int64_t state, const char *attr) {
    int64_t n = 0;
    double *v = csl_attr(est, state, attr, &n);
    double x = (v != NULL && n >= 1) ? v[0] : NAN;
    free(v);
    return x;
}

static int csl_cmp_i64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

/* ---- NearestNeighborMatch: every case of NearestNeighborMatch.oracle (slots: score, treatment; the output: the
 * pair count, then the sorted pairs treated * N + control) through match (query 1), exact */
static void csl_match_oracle(void) {
    const char *path = "src/checks/oracle_fixtures/causal/NearestNeighborMatch.oracle";
    FILE *f = fopen(path, "r");
    CHECK(f != NULL, "the oracle fixture %s is missing (the smoke runs from the repository root)", path);
    if (!f) return;
    csl_case c;
    memset(&c, 0, sizeof c);
    int cases = 0;
    while (csl_next(f, &c)) {
        cases++;
        int64_t n = csl_word(&c, "N"), ratio = csl_word(&c, "RATIO");
        double caliper = csl_float(&c, "CALIPER");
        CHECK(c.n_in >= 2 && c.in_count[0] == n && c.in_count[1] == n && c.n_out >= 1, "case %s: fixture layout", c.name);
        if (c.n_in < 2 || c.n_out < 1) continue;
        csl_kw k;
        memset(&k, 0, sizeof k);
        csl_number(&k, "caliper", caliper);
        csl_bool(&k, "replace", 1);
        csl_int(&k, "ratio", ratio);
        csl_bool(&k, "shuffle", 0);
        int64_t family = -1, state = 0;
        OK(csl_new("NearestNeighborMatch", &k, &family, &state));
        if (state == 0) continue;
        csl_kw call;
        memset(&call, 0, sizeof call);
        csl_array(&call, "treatment", c.in[1], n);
        /* lane rt-seq: match is the schema's PREDICT query 1 (core/schema/causal.json, since 0d011cd21b; its own
         * comment above says so); 0 asked a query the class has not ("no method of operation 4 and query 0") */
        int64_t result = csl_read(family, state, 1, c.in[0], n, 1, MOJOLEARN_DTYPE_F64, NULL, &call);
        CHECK(result > 0, "case %s: match refused: %s", c.name, last_error());
        int64_t nt = 0, nc = 0;
        int64_t *t = csl_field_i64(result, "treated_index", &nt);
        int64_t *ctl = csl_field_i64(result, "control_index", &nc);
        int64_t want_pairs = (int64_t)c.out[0][0];
        CHECK(nt == want_pairs && nc == want_pairs, "case %s: %lld / %lld pairs, causalml %lld", c.name, (long long)nt,
              (long long)nc, (long long)want_pairs);
        if (t != NULL && ctl != NULL && nt == want_pairs && nc == want_pairs && c.out_count[0] == want_pairs + 1) {
            int64_t *codes = (int64_t *)malloc(sizeof(int64_t) * (size_t)(nt > 0 ? nt : 1));
            for (int64_t i = 0; i < nt; i++) codes[i] = t[i] * n + ctl[i];
            qsort(codes, (size_t)nt, sizeof(int64_t), csl_cmp_i64);
            for (int64_t i = 0; i < nt; i++) {
                if (codes[i] != (int64_t)c.out[0][i + 1]) {
                    CHECK(0, "case %s: pair %lld is %lld, causalml %lld", c.name, (long long)i, (long long)codes[i],
                          (long long)c.out[0][i + 1]);
                    break;
                }
            }
            free(codes);
        }
        free(t);
        free(ctl);
        if (result > 0) mojolearn_result_free(result);
        /* the matched pairs are the state's attributes too (Python's treated_index_ / control_index_) */
        int64_t na = 0;
        double *ti = csl_attr("NearestNeighborMatch", state, "treated_index_", &na);
        CHECK(na == want_pairs, "case %s: treated_index_ holds %lld pairs", c.name, (long long)na);
        free(ti);
        OK(mojolearn_member_free(family, state));
    }
    CHECK(cases > 0, "%s holds no case", path);
    fclose(f);
}

/* the score of rows 0..7 and an alternating treatment, for the effect and refusal cases */
static const double csl_t8[8] = {0, 1, 0, 1, 0, 1, 0, 1};

/* ---- LogisticRegressionPropensityModel: WAITING (FORM NEEDED, one output element less than another): the score
 * increases with x (p[7] > p[0]). The clip range, n_iter_, n_features_in_ and the C=0 refusal are the member cases
 * causal_propensity_clip / causal_propensity_c_zero. */
static void csl_propensity(void) {
    const char *est = "LogisticRegressionPropensityModel";
    float x[8];
    for (int i = 0; i < 8; i++) x[i] = (float)i;
    const double t[8] = {0, 0, 1, 0, 1, 0, 1, 1};
    csl_kw k;
    memset(&k, 0, sizeof k);
    const double clip[2] = {0.2, 0.8};
    csl_array(&k, "clip_bounds", clip, 2);
    int64_t family = -1, state = 0;
    OK(csl_new(est, &k, &family, &state));
    if (state == 0) return;
    csl_kw none;
    memset(&none, 0, sizeof none);
    OK(csl_fit(family, state, x, 8, 1, t, 8, &none));
    int64_t result = csl_read(family, state, -1, x, 8, 1, MOJOLEARN_DTYPE_F32, NULL, &none);
    CHECK(result > 0, "%s.predict refused: %s", est, last_error());
    int64_t np = 0;
    double *p = csl_field(result, "p", &np);
    CHECK(p != NULL && np == 8 && p[7] > p[0], "%s: the score does not increase with x", est);
    free(p);
    if (result > 0) mojolearn_result_free(result);
    OK(mojolearn_member_free(family, state));
}

/* ---- IPWEstimator: WAITING (FORM NEEDED, an estimator-valued construct parameter): a propensity model of another
 * class (made by handle) refused at the fit; a LogisticRegression(C=0.5) model runs. The Hajek ATE, conf_int, the
 * estimand and treatment refusals are the member cases causal_ipw_hajek / _estimand_bad / _treatment_not_binary. */
static void csl_ipw(void) {
    const char *est = "IPWEstimator";
    const double y[4] = {1, 3, 2, 6};
    const double t[4] = {0, 1, 0, 1};
    csl_kw k;
    int64_t family = -1, state = 0;
    /* propensity_model a LinearRegression state: Python takes it, the fit refuses it (bindings/causal_unpack.mojo
     * `logit_spec`); the nested handle may be freed at once (the causal estimator read it when it was made) */
    int64_t lin_family = -1, lin_state = 0;
    memset(&k, 0, sizeof k);
    OK(csl_new("LinearRegression", &k, &lin_family, &lin_state));
    if (lin_state != 0) {
        memset(&k, 0, sizeof k);
        csl_estimator(&k, "propensity_model", lin_state);
        OK(csl_new(est, &k, &family, &state));
        OK(mojolearn_member_free(lin_family, lin_state));
        if (state != 0) {
            float x[4] = {0, 1, 2, 3};
            csl_kw tk;
            memset(&tk, 0, sizeof tk);
            csl_array(&tk, "treatment", t, 4);
            REFUSED(csl_fit(family, state, x, 4, 1, y, 4, &tk), "propensity_model LinearRegression");
            EXPECT_TEXT("TypeError: IPWEstimator: propensity_model must be None, a mojolearn LogisticRegression or a "
                        "mojolearn LogisticRegressionPropensityModel; a causal fit runs no other estimator (got "
                        "LinearRegression)");
            OK(mojolearn_member_free(family, state));
        }
    }
    /* propensity_model a LogisticRegression(C=0.5) state: its fit arguments are the door's, the fit runs */
    int64_t lr_family = -1, lr_state = 0;
    memset(&k, 0, sizeof k);
    csl_number(&k, "C", 0.5);
    OK(csl_new("LogisticRegression", &k, &lr_family, &lr_state));
    if (lr_state != 0) {
        memset(&k, 0, sizeof k);
        csl_estimator(&k, "propensity_model", lr_state);
        OK(csl_new(est, &k, &family, &state));
        OK(mojolearn_member_free(lr_family, lr_state));
        if (state != 0) {
            float x8[8];
            double y8[8];
            for (int i = 0; i < 8; i++) {
                x8[i] = (float)(i % 4);
                y8[i] = (double)i + 2.0 * csl_t8[i];
            }
            csl_kw tk;
            memset(&tk, 0, sizeof tk);
            csl_array(&tk, "treatment", csl_t8, 8);
            OK(csl_fit(family, state, x8, 8, 1, y8, 8, &tk));
            CHECK(isfinite(csl_scalar(est, state, "effect_")), "%s with a LogisticRegression model: effect_", est);
            CHECK(csl_scalar(est, state, "n_iter_") >= 1.0, "%s: the propensity model's n_iter_", est);
            OK(mojolearn_member_free(family, state));
        }
    }
}

static void smoke_causal(void) {
    csl_match_oracle();
    csl_propensity();
    csl_ipw();
    printf("capi_smoke: causal part done\n");
}

#endif

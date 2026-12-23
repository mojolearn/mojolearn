/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3surv.h: the SURVIVAL (44) and SURVX (45) families through the C library (lane N-SURV, pass 3,
 * 2026-12-06), included by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error /
 * int64_bits). Part "p3surv".
 *
 * THE DECIDING TEST (C_LIBRARY_PASS3_SPEC.md 7.1 row N-SURV): every case of the oracle fixtures
 * checks/oracle_fixtures/survival/KaplanMeierFitter.oracle, CoxPHFitter.oracle and
 * checks/oracle_fixtures/survx/AalenJohansenFitter.oracle (lifelines 0.30.3, written offline by
 * tools/oracle/gen_survival.py and gen_survx.py; read here from the repository, the smoke runs from its root:
 * tools/ops/capi_smoke.sh) is fitted through the C library and compared with the fixture's own tolerances, as
 * checks/native_tests/oracle_survival.mojo / oracle_survx.mojo compare the Python door's RUN. The estimators with no
 * fixture (FineGrayFitter, CauseSpecificCoxFitter, the four AFT fitters, RandomSurvivalForest) are checked on the
 * examples of their Python docstrings (the shapes the docstrings state: bindings/mojolearn/survx.py:227-230,
 * :380-383, :677-679, :693-695, :710-712, :727-729; bindings/mojolearn/_survx_rsf.py:86-94) and by properties (finite,
 * probabilities in [0, 1], curves monotone, two equal fits equal). Refusals are checked word for word against the
 * Python doors' sources (file:line at each).
 *
 * The arrays of a fit or a read are method KEYWORDS (MOJOLEARN_VALUE_NUMBERS: integers[i] the count, tuples[i] the
 * float64 values); X and the durations y are float64 views; every read keeps its output in a RESULT (float64; the
 * forest's float32).
 */
#ifndef MOJOLEARN_SMOKE_P3SURV_H
#define MOJOLEARN_SMOKE_P3SURV_H

#include <string.h>
#include <math.h>
#include <stdlib.h>

enum { P3SV_SLOTS = 12, P3SV_NAMES = 24, P3SV_KEYS = 12 };

/* ---- the oracle fixture reader (tools/oracle/oracle_fixture.py's format: "case NAME", "word K v", "float K bits",
 * "in64 count cols bits...", "out count cols kind rtol_bits atol_bits bits...", "end"; any other line is skipped) */

typedef struct {
    char name[64];
    int n_words, n_floats, n_in, n_out;
    char word_key[P3SV_NAMES][32];
    int64_t word_value[P3SV_NAMES];
    char float_key[P3SV_NAMES][32];
    double float_value[P3SV_NAMES];
    int64_t in_count[P3SV_SLOTS], in_cols[P3SV_SLOTS];
    double *in[P3SV_SLOTS];
    int64_t out_count[P3SV_SLOTS], out_cols[P3SV_SLOTS];
    double out_rtol[P3SV_SLOTS], out_atol[P3SV_SLOTS];
    double *out[P3SV_SLOTS];
} p3sv_case;

static void p3sv_free(p3sv_case *c) {
    for (int i = 0; i < c->n_in; i++) free(c->in[i]);
    for (int i = 0; i < c->n_out; i++) free(c->out[i]);
    memset(c, 0, sizeof *c);
}

static void p3sv_skip_line(FILE *f) {
    int ch;
    while ((ch = fgetc(f)) != EOF && ch != '\n') {
    }
}

static double *p3sv_values(FILE *f, int64_t count) {
    double *v = (double *)malloc(sizeof(double) * (size_t)(count > 0 ? count : 1));
    for (int64_t i = 0; i < count; i++) {
        long long bits = 0;
        if (fscanf(f, "%lld", &bits) != 1) bits = 0;
        v[i] = int64_bits((int64_t)bits);
    }
    return v;
}

/* the next case of the open fixture into c (1), or 0 at the end of the file */
static int p3sv_next(FILE *f, p3sv_case *c) {
    char tok[64];
    int in_case = 0;
    p3sv_free(c);
    while (fscanf(f, "%63s", tok) == 1) {
        if (!strcmp(tok, "case")) {
            if (fscanf(f, "%63s", c->name) != 1) return 0;
            in_case = 1;
        } else if (!strcmp(tok, "end")) {
            if (in_case) return 1;
        } else if (!strcmp(tok, "word") && c->n_words < P3SV_NAMES) {
            long long v = 0;
            if (fscanf(f, "%31s %lld", c->word_key[c->n_words], &v) == 2) c->word_value[c->n_words++] = (int64_t)v;
        } else if (!strcmp(tok, "float") && c->n_floats < P3SV_NAMES) {
            long long v = 0;
            if (fscanf(f, "%31s %lld", c->float_key[c->n_floats], &v) == 2)
                c->float_value[c->n_floats++] = int64_bits((int64_t)v);
        } else if (!strcmp(tok, "in64") && c->n_in < P3SV_SLOTS) {
            long long n = 0, cols = 0;
            if (fscanf(f, "%lld %lld", &n, &cols) != 2) return 0;
            c->in_count[c->n_in] = n;
            c->in_cols[c->n_in] = cols;
            c->in[c->n_in++] = p3sv_values(f, n);
        } else if (!strcmp(tok, "out") && c->n_out < P3SV_SLOTS) {
            long long n = 0, cols = 0, rtol = 0, atol = 0;
            char kind[32];
            if (fscanf(f, "%lld %lld %31s %lld %lld", &n, &cols, kind, &rtol, &atol) != 5) return 0;
            c->out_count[c->n_out] = n;
            c->out_cols[c->n_out] = cols;
            c->out_rtol[c->n_out] = int64_bits((int64_t)rtol);
            c->out_atol[c->n_out] = int64_bits((int64_t)atol);
            c->out[c->n_out++] = p3sv_values(f, n);
        } else if (!strcmp(tok, "op") || !strcmp(tok, "items")) {
            if (fscanf(f, "%63s", tok) != 1) return 0;
        } else {
            p3sv_skip_line(f);  /* oracle, family, endpoint, reference, call, regenerate, why, a comment */
        }
    }
    return 0;
}

static int64_t p3sv_word(const p3sv_case *c, const char *key) {
    for (int i = 0; i < c->n_words; i++)
        if (!strcmp(c->word_key[i], key)) return c->word_value[i];
    CHECK(0, "fixture case %s has no word %s", c->name, key);
    return 0;
}

static double p3sv_float(const p3sv_case *c, const char *key) {
    for (int i = 0; i < c->n_floats; i++)
        if (!strcmp(c->float_key[i], key)) return c->float_value[i];
    CHECK(0, "fixture case %s has no float %s", c->name, key);
    return 0.0;
}

/* got within the fixture's tolerance of want: the same bits, both NaN, the same infinity, or |g - w| <= atol + rtol |w| */
static int p3sv_near(double got, double want, double rtol, double atol) {
    if (memcmp(&got, &want, sizeof got) == 0) return 1;
    if (isnan(got) && isnan(want)) return 1;
    if (isinf(got) || isinf(want)) return got == want;
    return fabs(got - want) <= atol + rtol * fabs(want);
}

static void p3sv_close(const char *what, const char *where, const double *got, int64_t n_got, const double *want,
                       int64_t n_want, double rtol, double atol) {
    CHECK(n_got == n_want, "%s %s: %lld values (the fixture has %lld)", where, what, (long long)n_got,
          (long long)n_want);
    if (n_got != n_want || got == NULL) return;
    for (int64_t i = 0; i < n_want; i++) {
        if (!p3sv_near(got[i], want[i], rtol, atol)) {
            CHECK(0, "%s %s[%lld]: %.17g, the fixture %.17g (rtol %g, atol %g)", where, what, (long long)i, got[i],
                  want[i], rtol, atol);
            return;
        }
    }
}

/* a float64 attribute of a fitted state, copied into a fresh buffer (*count its elements); NULL when refused */
static double *p3sv_attr(const char *est, int64_t state, const char *attr, int64_t *count) {
    int64_t rows = 0, cols = 0, dtype = -1;
    *count = -1;
    if (mojolearn_estimator_attribute(est, state, attr, NULL, 0, -1, &rows, &cols, &dtype) != 0) {
        CHECK(0, "%s.%s refused: %s", est, attr, last_error());
        return NULL;
    }
    int64_t n = rows * cols;
    double *buf = (double *)malloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
    if (mojolearn_estimator_attribute(est, state, attr, buf, (int64_t)sizeof(double) * (n > 0 ? n : 1),
                                      MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype) != 0) {
        CHECK(0, "%s.%s copy refused: %s", est, attr, last_error());
        free(buf);
        return NULL;
    }
    *count = n;
    return buf;
}

static double p3sv_scalar(const char *est, int64_t state, const char *attr) {
    int64_t n = 0;
    double *v = p3sv_attr(est, state, attr, &n);
    double x = (v != NULL && n >= 1) ? v[0] : NAN;
    free(v);
    return x;
}

/* named keyword values of one call */
typedef struct {
    int n;
    const char *keys[P3SV_KEYS];
    int64_t kinds[P3SV_KEYS];
    double numbers[P3SV_KEYS];
    int64_t integers[P3SV_KEYS];
    const char *texts[P3SV_KEYS];
    const double *tuples[P3SV_KEYS];
} p3sv_kw;

static void p3sv_array(p3sv_kw *k, const char *key, const double *values, int64_t count) {
    k->keys[k->n] = key;
    k->kinds[k->n] = MOJOLEARN_VALUE_NUMBERS;
    k->numbers[k->n] = 0.0;
    k->integers[k->n] = count;
    k->texts[k->n] = NULL;
    k->tuples[k->n++] = values;
}

static void p3sv_number(p3sv_kw *k, const char *key, double value) {
    k->keys[k->n] = key;
    k->kinds[k->n] = MOJOLEARN_VALUE_FLOAT;
    k->numbers[k->n] = value;
    k->integers[k->n] = 0;
    k->texts[k->n] = NULL;
    k->tuples[k->n++] = NULL;
}

static void p3sv_int(p3sv_kw *k, const char *key, int64_t value) {
    k->keys[k->n] = key;
    k->kinds[k->n] = MOJOLEARN_VALUE_INT;
    k->numbers[k->n] = (double)value;
    k->integers[k->n] = value;
    k->texts[k->n] = NULL;
    k->tuples[k->n++] = NULL;
}

static void p3sv_bool(p3sv_kw *k, const char *key, int value) {
    k->keys[k->n] = key;
    k->kinds[k->n] = MOJOLEARN_VALUE_BOOL;
    k->numbers[k->n] = value ? 1.0 : 0.0;
    k->integers[k->n] = value;
    k->texts[k->n] = NULL;
    k->tuples[k->n++] = NULL;
}

static void p3sv_text(p3sv_kw *k, const char *key, const char *value) {
    k->keys[k->n] = key;
    k->kinds[k->n] = MOJOLEARN_VALUE_TEXT;
    k->numbers[k->n] = 0.0;
    k->integers[k->n] = 0;
    k->texts[k->n] = value;
    k->tuples[k->n++] = NULL;
}

static int64_t p3sv_new(const char *est, const p3sv_kw *k, int64_t *family, int64_t *state) {
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(est, k->n, k->n ? k->keys : NULL, k->n ? k->kinds : NULL,
                                         k->n ? k->numbers : NULL, k->n ? k->integers : NULL, k->n ? k->texts : NULL,
                                         k->n ? k->tuples : NULL, family, state);
}

/* fit with X (rows x cols float64, NULL: none), y (n x y_cols float64) and the keywords */
static int64_t p3sv_fit(int64_t family, int64_t state, const double *x, int64_t rows, int64_t cols, const void *y,
                        int64_t n, int64_t y_cols, int64_t y_dtype, const p3sv_kw *k) {
    return mojolearn_member_fit(family, state, x, x ? rows : 0, x ? cols : 0, MOJOLEARN_DTYPE_F64, y, y ? n : 0,
                                y ? y_cols : 0, y_dtype, NULL, 0, MOJOLEARN_DTYPE_F64, 0, 0, 0, NULL, 0, 0, 0, k->n,
                                k->n ? k->keys : NULL, k->n ? k->kinds : NULL, k->n ? k->numbers : NULL,
                                k->n ? k->integers : NULL, k->n ? k->texts : NULL, k->n ? k->tuples : NULL);
}

/* a read (op PREDICT, `query` -1: none) of X (rows x cols of x_dtype; NULL: none): its RESULT handle, 0 when refused */
static int64_t p3sv_read(int64_t family, int64_t state, int64_t query, const void *x, int64_t rows, int64_t cols,
                         int64_t x_dtype, const p3sv_kw *k) {
    int64_t result = 0;
    int64_t rc = mojolearn_member_call_named(
        family, state, MOJOLEARN_OP_PREDICT, x, x ? rows : 0, x ? cols : 0, x_dtype, NULL, 0, 0, MOJOLEARN_DTYPE_F64,
        NULL, 0, MOJOLEARN_DTYPE_F64, k->n, k->n ? k->keys : NULL, k->n ? k->kinds : NULL, k->n ? k->numbers : NULL,
        k->n ? k->integers : NULL, k->n ? k->texts : NULL, k->n ? k->tuples : NULL, NULL, 0, NULL, NULL, NULL, NULL,
        NULL, 0, NULL, NULL, NULL, NULL, query >= 0 ? query + 1 : 0, NULL, &result);
    return rc ? 0 : result;
}

/* RESULT field `name` (float64, or float32 widened by the copy) into a fresh buffer; *rows / *cols its shape */
static double *p3sv_field(int64_t result, const char *name, int64_t *rows, int64_t *cols) {
    int64_t dtype = -1;
    *rows = -1;
    *cols = -1;
    if (result <= 0) return NULL;
    if (mojolearn_result_get(result, name, NULL, 0, -1, rows, cols, &dtype) != 0) {
        CHECK(0, "RESULT field %s refused: %s", name, last_error());
        return NULL;
    }
    int64_t n = *rows * (*cols > 0 ? *cols : 1);
    double *buf = (double *)malloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
    if (n > 0 && mojolearn_result_get(result, name, buf, (int64_t)sizeof(double) * n, MOJOLEARN_DTYPE_F64, rows, cols,
                                      &dtype) != 0) {
        CHECK(0, "RESULT field %s copy refused: %s", name, last_error());
        free(buf);
        return NULL;
    }
    return buf;
}

static FILE *p3sv_open(const char *path) {
    FILE *f = fopen(path, "r");
    CHECK(f != NULL, "the oracle fixture %s is missing (the smoke runs from the repository root)", path);
    return f;
}

/* ---- KaplanMeierFitter: every case of KaplanMeierFitter.oracle (slots: durations, events, weights, [entry],
 * [timeline]; outputs [rows, points], timeline, S, band, median, Greenwood's sum, the event table) */
static void p3sv_km(void) {
    FILE *f = p3sv_open("src/checks/oracle_fixtures/survival/KaplanMeierFitter.oracle");
    if (!f) return;
    p3sv_case c;
    memset(&c, 0, sizeof c);
    const char *est = "KaplanMeierFitter";
    int cases = 0;
    while (p3sv_next(f, &c)) {
        cases++;
        int64_t n = p3sv_word(&c, "N"), has_entry = p3sv_word(&c, "HAS_ENTRY"), n_tl = p3sv_word(&c, "N_TIMELINE");
        int64_t ci = p3sv_word(&c, "CI"), outs = p3sv_word(&c, "OUTS");
        double alpha = p3sv_float(&c, "ALPHA");
        const char *cis = ci == 1 ? "log" : (ci == 2 ? "plain" : "log-log");
        p3sv_kw ctor = {0};
        p3sv_number(&ctor, "alpha", alpha);
        p3sv_text(&ctor, "ci_transform", cis);
        int64_t family = -1, state = 0;
        OK(p3sv_new(est, &ctor, &family, &state));
        p3sv_kw fit = {0};
        p3sv_array(&fit, "event_observed", c.in[1], n);
        p3sv_array(&fit, "weights", c.in[2], n);
        int slot = 3;
        if (has_entry) p3sv_array(&fit, "entry", c.in[slot++], n);
        if (n_tl > 0) p3sv_array(&fit, "timeline", c.in[slot++], n_tl);
        OK(p3sv_fit(family, state, NULL, 0, 0, c.in[0], n, 1, MOJOLEARN_DTYPE_F64, &fit));
        int64_t count = 0;
        double *t = p3sv_attr(est, state, "timeline_", &count);
        p3sv_close("timeline_", c.name, t, count, c.out[1], c.out_count[1], c.out_rtol[1], c.out_atol[1]);
        double *s = p3sv_attr(est, state, "survival_function_", &count);
        p3sv_close("survival_function_", c.name, s, count, c.out[2], c.out_count[2], c.out_rtol[2], c.out_atol[2]);
        if (outs >= 2) {
            double *band = p3sv_attr(est, state, "confidence_interval_", &count);
            p3sv_close("confidence_interval_", c.name, band, count, c.out[3], c.out_count[3], c.out_rtol[3],
                       c.out_atol[3]);
            free(band);
            double median = p3sv_scalar(est, state, "median_survival_time_");
            p3sv_close("median_survival_time_", c.name, &median, 1, c.out[4], c.out_count[4], c.out_rtol[4],
                       c.out_atol[4]);
        }
        if (outs >= 3) {
            double *v = p3sv_attr(est, state, "variance_", &count);
            p3sv_close("variance_", c.name, v, count, c.out[5], c.out_count[5], c.out_rtol[5], c.out_atol[5]);
            free(v);
        }
        if (outs >= 4) {
            double *table = p3sv_attr(est, state, "event_table_", &count);
            p3sv_close("event_table_", c.name, table, count, c.out[6], c.out_count[6], c.out_rtol[6], c.out_atol[6]);
            free(table);
        }
        /* survival_function_at_times at the estimate's own times is S there (the step function at its knots) */
        if (t != NULL && s != NULL && count >= 0) {
            int64_t m = 0;
            double *tt = p3sv_attr(est, state, "timeline_", &m);
            p3sv_kw none = {0};
            int64_t result = p3sv_read(family, state, 1, tt, m, 1, MOJOLEARN_DTYPE_F64, &none);
            CHECK(result > 0, "%s survival_function_at_times refused: %s", c.name, last_error());
            int64_t r = 0, cc = 0;
            double *read = p3sv_field(result, "survival", &r, &cc);
            int64_t sn = 0;
            double *s2 = p3sv_attr(est, state, "survival_function_", &sn);
            p3sv_close("survival_function_at_times(timeline_)", c.name, read, r * (cc > 0 ? cc : 1), s2, sn, 0.0,
                       0.0);
            if (result > 0) OK(mojolearn_result_free(result));
            free(read);
            free(s2);
            free(tt);
        }
        free(t);
        free(s);
        OK(mojolearn_member_free(family, state));
    }
    CHECK(cases >= 11, "KaplanMeierFitter.oracle: %d cases read (the fixture has 11)", cases);
    p3sv_free(&c);
    fclose(f);
    /* alpha out of (0, 1] at fit (bindings/survival_unpack.mojo:84-86 `_alpha`) */
    double d[3] = {1.0, 2.0, 3.0};
    p3sv_kw ctor = {0};
    p3sv_number(&ctor, "alpha", 2.0);
    int64_t family = -1, state = 0;
    OK(p3sv_new(est, &ctor, &family, &state));
    p3sv_kw none = {0};
    REFUSED(p3sv_fit(family, state, NULL, 0, 0, d, 3, 1, MOJOLEARN_DTYPE_F64, &none), "KaplanMeierFitter alpha=2");
    EXPECT_TEXT("ValueError: KaplanMeierFitter: alpha parameter must be between 0 and 1.");
    /* an entry time after its duration (bindings/survival_native_door.mojo:113-114) */
    double late[3] = {0.0, 5.0, 0.0};
    OK(mojolearn_member_free(family, state));
    OK(p3sv_new(est, &none, &family, &state));
    p3sv_kw fit = {0};
    p3sv_array(&fit, "entry", late, 3);
    REFUSED(p3sv_fit(family, state, NULL, 0, 0, d, 3, 1, MOJOLEARN_DTYPE_F64, &fit), "KaplanMeierFitter entry");
    EXPECT_TEXT("ValueError: KaplanMeierFitter: an entry time is after its duration");
    OK(mojolearn_member_free(family, state));
}

/* ---- CoxPHFitter: every case of CoxPHFitter.oracle (slots: X, durations, events, weights, strata codes, cluster
 * codes, entry; outputs params_, standard_errors_, log_likelihood_, the null log-likelihood, concordance_index_,
 * then (BASELINE) the baseline timeline and cumulative hazard) */
static void p3sv_cox(void) {
    FILE *f = p3sv_open("src/checks/oracle_fixtures/survival/CoxPHFitter.oracle");
    if (!f) return;
    p3sv_case c;
    memset(&c, 0, sizeof c);
    const char *est = "CoxPHFitter";
    int cases = 0;
    while (p3sv_next(f, &c)) {
        cases++;
        int64_t n = p3sv_word(&c, "N"), p = p3sv_word(&c, "P");
        int64_t has_strata = p3sv_word(&c, "HAS_STRATA"), has_entry = p3sv_word(&c, "HAS_ENTRY");
        int64_t has_cluster = p3sv_word(&c, "HAS_CLUSTER"), robust = p3sv_word(&c, "ROBUST");
        int64_t baseline = p3sv_word(&c, "BASELINE");
        p3sv_kw ctor = {0};
        p3sv_number(&ctor, "penalizer", p3sv_float(&c, "PENALIZER"));
        p3sv_number(&ctor, "l1_ratio", p3sv_float(&c, "L1_RATIO"));
        int64_t family = -1, state = 0;
        OK(p3sv_new(est, &ctor, &family, &state));
        p3sv_kw fit = {0};
        p3sv_array(&fit, "event_observed", c.in[2], n);
        p3sv_array(&fit, "weights", c.in[3], n);
        if (has_strata) p3sv_array(&fit, "strata", c.in[4], n);
        if (has_cluster) p3sv_array(&fit, "cluster", c.in[5], n);
        if (has_entry) p3sv_array(&fit, "entry", c.in[6], n);
        p3sv_bool(&fit, "robust", (int)robust);
        OK(p3sv_fit(family, state, c.in[0], n, p, c.in[1], n, 1, MOJOLEARN_DTYPE_F64, &fit));
        int64_t count = 0;
        double *params = p3sv_attr(est, state, "params_", &count);
        p3sv_close("params_", c.name, params, count, c.out[0], c.out_count[0], c.out_rtol[0], c.out_atol[0]);
        double *se = p3sv_attr(est, state, "standard_errors_", &count);
        p3sv_close("standard_errors_", c.name, se, count, c.out[1], c.out_count[1], c.out_rtol[1], c.out_atol[1]);
        double ll = p3sv_scalar(est, state, "log_likelihood_");
        p3sv_close("log_likelihood_", c.name, &ll, 1, c.out[2], c.out_count[2], c.out_rtol[2], c.out_atol[2]);
        double ll0 = p3sv_scalar(est, state, "log_likelihood_null_");
        p3sv_close("log_likelihood_null_", c.name, &ll0, 1, c.out[3], c.out_count[3], c.out_rtol[3], c.out_atol[3]);
        double cindex = p3sv_scalar(est, state, "concordance_index_");
        p3sv_close("concordance_index_", c.name, &cindex, 1, c.out[4], c.out_count[4], c.out_rtol[4], c.out_atol[4]);
        if (robust || has_cluster || has_strata) {
            /* lane SFIX-BIO DIAGNOSTIC (b2 run: the robust / cluster standard errors and the stratified concordance
               differed from lifelines while params_, log_likelihood_ and every naive case matched; the same RUN
               (survival/run.mojo cox_fit_host) passes these cases in checks/native_tests/oracle_survival.mojo, so the
               member's inputs are the suspects): what the fitted state says it ran */
            int64_t vn = 0;
            double *vm = p3sv_attr(est, state, "variance_matrix_", &vn);
            printf("capi_smoke: p3surv DIAG %s: robust_ %g iterations_ %g converged_ %g n_events_ %g n_samples_ %g "
                   "naive se[0] %.17g se[0] %.17g fixture se[0] %.17g concordance %.17g fixture %.17g\n", c.name,
                   p3sv_scalar(est, state, "robust_"), p3sv_scalar(est, state, "iterations_"),
                   p3sv_scalar(est, state, "converged_"), p3sv_scalar(est, state, "n_events_"),
                   p3sv_scalar(est, state, "n_samples_"), (vm != NULL && vn > 0) ? sqrt(vm[0]) : NAN,
                   se != NULL ? se[0] : NAN, c.out[1][0], cindex, c.out[4][0]);
            free(vm);
        }
        if (baseline && c.n_out >= 7) {
            double *bt = p3sv_attr(est, state, "baseline_timeline_", &count);
            p3sv_close("baseline_timeline_", c.name, bt, count, c.out[5], c.out_count[5], c.out_rtol[5],
                       c.out_atol[5]);
            free(bt);
            double *bc = p3sv_attr(est, state, "baseline_cumulative_hazard_", &count);
            p3sv_close("baseline_cumulative_hazard_", c.name, bc, count, c.out[6], c.out_count[6], c.out_rtol[6],
                       c.out_atol[6]);
            free(bc);
        }
        /* the likelihood-ratio read: 2 (ll - ll0) on p degrees of freedom (bindings/survival_cox_door.mojo:553-564) */
        p3sv_kw none = {0};
        int64_t result = p3sv_read(family, state, 7, NULL, 0, 0, MOJOLEARN_DTYPE_F64, &none);
        CHECK(result > 0, "%s log_likelihood_ratio_test refused: %s", c.name, last_error());
        int64_t r = 0, cc = 0;
        double *stat = p3sv_field(result, "test_statistic", &r, &cc);
        double *dof = p3sv_field(result, "degrees_of_freedom", &r, &cc);
        CHECK(stat != NULL && stat[0] == 2.0 * (ll - ll0), "%s test_statistic is not 2 (ll - ll0)", c.name);
        CHECK(dof != NULL && dof[0] == (double)p, "%s degrees_of_freedom is not %lld", c.name, (long long)p);
        free(stat);
        free(dof);
        if (result > 0) OK(mojolearn_result_free(result));
        /* the partial hazard of each row is exp of its log partial hazard (one body, two reads) */
        if (!has_strata) {
            int64_t r1 = p3sv_read(family, state, -1, c.in[0], n, p, MOJOLEARN_DTYPE_F64, &none);
            int64_t r2 = p3sv_read(family, state, 1, c.in[0], n, p, MOJOLEARN_DTYPE_F64, &none);
            CHECK(r1 > 0 && r2 > 0, "%s partial hazard reads refused: %s", c.name, last_error());
            int64_t a = 0, b = 0;
            double *ph = p3sv_field(r1, "partial_hazard", &a, &b);
            double *lph = p3sv_field(r2, "log_partial_hazard", &a, &b);
            if (ph && lph)
                for (int64_t i = 0; i < n; i++)
                    if (!p3sv_near(ph[i], exp(lph[i]), 1e-14, 0.0)) {
                        CHECK(0, "%s row %lld: partial hazard %.17g, exp(log) %.17g", c.name, (long long)i, ph[i],
                              exp(lph[i]));
                        break;
                    }
            free(ph);
            free(lph);
            if (r1 > 0) OK(mojolearn_result_free(r1));
            if (r2 > 0) OK(mojolearn_result_free(r2));
        }
        free(params);
        free(se);
        OK(mojolearn_member_free(family, state));
    }
    CHECK(cases >= 8, "CoxPHFitter.oracle: %d cases read", cases);
    p3sv_free(&c);
    fclose(f);
    /* strata given to the constructor and to fit (bindings/survival_cox_door.mojo:227-228) */
    double x[6] = {0.0, 1.0, 0.5, 2.0, 1.5, 0.2};
    double d[6] = {5, 3, 6, 2, 4, 8};
    double s[6] = {0, 0, 1, 1, 0, 1};
    p3sv_kw ctor = {0};
    p3sv_array(&ctor, "strata", s, 6);
    int64_t family = -1, state = 0;
    OK(p3sv_new(est, &ctor, &family, &state));
    p3sv_kw fit = {0};
    p3sv_array(&fit, "strata", s, 6);
    REFUSED(p3sv_fit(family, state, x, 6, 1, d, 6, 1, MOJOLEARN_DTYPE_F64, &fit), "CoxPHFitter strata twice");
    EXPECT_TEXT("ValueError: CoxPHFitter: strata was given to the constructor and to fit; give it once");
    OK(mojolearn_member_free(family, state));
    /* show_progress=True: accepted, prints nothing and changes nothing (lane w643, 2026-12-23, class C of
     * docs/plans/refused_params_2026-12-23.tsv; was refused) */
    p3sv_kw none = {0};
    OK(p3sv_new(est, &none, &family, &state));
    p3sv_kw progress = {0};
    p3sv_bool(&progress, "show_progress", 1);
    OK(p3sv_fit(family, state, x, 6, 1, d, 6, 1, MOJOLEARN_DTYPE_F64, &progress));
    OK(mojolearn_member_free(family, state));
}

/* ---- AalenJohansenFitter: every case of AalenJohansenFitter.oracle (slots: durations, codes, weights, entry
 * (zeros without), timeline (one word without); outputs the timeline, the incidence, the variance, the band, then
 * (TABLE) the event table) */
static void p3sv_aj(void) {
    FILE *f = p3sv_open("src/checks/oracle_fixtures/survx/AalenJohansenFitter.oracle");
    if (!f) return;
    p3sv_case c;
    memset(&c, 0, sizeof c);
    const char *est = "AalenJohansenFitter";
    int cases = 0;
    while (p3sv_next(f, &c)) {
        cases++;
        int64_t n = p3sv_word(&c, "N"), has_entry = p3sv_word(&c, "HAS_ENTRY"), n_tl = p3sv_word(&c, "N_TIMELINE");
        int64_t table = p3sv_word(&c, "TABLE");
        p3sv_kw ctor = {0};
        p3sv_number(&ctor, "alpha", p3sv_float(&c, "ALPHA"));
        int64_t family = -1, state = 0;
        OK(p3sv_new(est, &ctor, &family, &state));
        p3sv_kw fit = {0};
        p3sv_array(&fit, "event_observed", c.in[1], n);
        p3sv_number(&fit, "event_of_interest", p3sv_float(&c, "CAUSE"));
        p3sv_array(&fit, "weights", c.in[2], n);
        if (has_entry) p3sv_array(&fit, "entry", c.in[3], n);
        if (n_tl > 0) p3sv_array(&fit, "timeline", c.in[4], n_tl);
        OK(p3sv_fit(family, state, NULL, 0, 0, c.in[0], n, 1, MOJOLEARN_DTYPE_F64, &fit));
        int64_t count = 0;
        const char *names[4] = {"timeline_", "cumulative_density_", "variance_", "confidence_interval_"};
        for (int o = 0; o < 4 && o < c.n_out; o++) {
            double *v = p3sv_attr(est, state, names[o], &count);
            p3sv_close(names[o], c.name, v, count, c.out[o], c.out_count[o], c.out_rtol[o], c.out_atol[o]);
            free(v);
        }
        if (table && c.n_out >= 5) {
            double *v = p3sv_attr(est, state, "event_table_", &count);
            p3sv_close("event_table_", c.name, v, count, c.out[4], c.out_count[4], c.out_rtol[4], c.out_atol[4]);
            free(v);
        }
        OK(mojolearn_member_free(family, state));
    }
    CHECK(cases >= 8, "AalenJohansenFitter.oracle: %d cases read", cases);
    p3sv_free(&c);
    fclose(f);
    /* a cause of interest not among the codes (survx/cr_run.mojo:65-73 `survx_check_cause`) */
    double d[4] = {1, 2, 3, 4};
    double e[4] = {1, 2, 1, 0};
    p3sv_kw none = {0};
    int64_t family = -1, state = 0;
    OK(p3sv_new(est, &none, &family, &state));
    p3sv_kw fit = {0};
    p3sv_array(&fit, "event_observed", e, 4);
    p3sv_number(&fit, "event_of_interest", 3.0);
    REFUSED(p3sv_fit(family, state, NULL, 0, 0, d, 4, 1, MOJOLEARN_DTYPE_F64, &fit), "AalenJohansenFitter cause 3");
    EXPECT_TEXT("ValueError: AalenJohansenFitter: event_of_interest 3.0 is not among the event codes");
    /* the docstring example: the incidence of cause 1 ends at 0.5 (bindings/mojolearn/survx.py:84-86) */
    p3sv_kw ok = {0};
    p3sv_array(&ok, "event_observed", e, 4);
    p3sv_number(&ok, "event_of_interest", 1.0);
    OK(p3sv_fit(family, state, NULL, 0, 0, d, 4, 1, MOJOLEARN_DTYPE_F64, &ok));
    int64_t count = 0;
    double *cif = p3sv_attr(est, state, "cumulative_density_", &count);
    CHECK(cif != NULL && count >= 1 && fabs(cif[count - 1] - 0.5) < 5e-7, "AalenJohansenFitter docstring: last %g",
          cif && count >= 1 ? cif[count - 1] : NAN);
    free(cif);
    OK(mojolearn_member_free(family, state));
}

/* ---- FineGrayFitter and CauseSpecificCoxFitter on their docstrings' data */
static void p3sv_competing(void) {
    double x[6] = {0.1, 0.7, 0.3, 0.9, 0.5, 0.2};
    double d[6] = {2, 3, 4, 5, 6, 7};
    double cs_e[6] = {1, 2, 1, 0, 2, 1};
    p3sv_kw none = {0};
    int64_t family = -1, state = 0;
    /* (params_ shapes, incidences in [0, 1], two fits equal, the no-event refusal: member cases
       csmoke_c.p3surv_competing_*; FineGrayFitter's columns nondecreasing: member case
       conv_b.p3surv_competing_fine_gray_columns. What stays is between rows of an output of unknown height) */
    int64_t r = 0, cc = 0;
    /* CauseSpecificCoxFitter (bindings/mojolearn/survx.py:380-383) */
    p3sv_kw cs = {0};
    p3sv_array(&cs, "event_observed", cs_e, 6);
    OK(p3sv_new("CauseSpecificCoxFitter", &none, &family, &state));
    OK(p3sv_fit(family, state, x, 6, 1, d, 6, 1, MOJOLEARN_DTYPE_F64, &cs));
    int64_t result = p3sv_read(family, state, 1, x, 6, 1, MOJOLEARN_DTYPE_F64, &none);
    CHECK(result > 0, "CauseSpecificCoxFitter predict_cumulative_incidence refused: %s", last_error());
    double *all = p3sv_field(result, "incidence", &r, &cc);
    CHECK(all && cc == 6 && r % 2 == 0, "CauseSpecificCoxFitter all-cause incidence is %lld x %lld", (long long)r,
          (long long)cc);
    /* the two causes' incidences sum to at most one at every time (the docstring's property) */
    if (all && cc == 6 && r % 2 == 0)
        for (int64_t t = 0; t < r / 2; t++)
            for (int64_t j = 0; j < 6; j++)
                CHECK(all[t * 6 + j] + all[(r / 2 + t) * 6 + j] <= 1.0 + 1e-12,
                      "CauseSpecificCoxFitter incidences above one at time %lld row %lld", (long long)t, (long long)j);
    free(all);
    if (result > 0) OK(mojolearn_result_free(result));
    OK(mojolearn_member_free(family, state));
}

/* (p3sv_aft: the four AFT fitters' params_ sizes, predict_median finite and positive, two fits equal, l1_ratio and a
   duration 0 refused: member cases csmoke_c.p3surv_aft_*; lane csmoke2-c) */

/* ---- RandomSurvivalForest on a fixed data set (no draw in the test: X and y are formulas of the row) */
static void p3sv_rsf(void) {
    enum { N = 60, D = 3 };
    static float x[N * D], y[N * 2];
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < D; j++) x[i * D + j] = (float)(((i * 7 + j * 13) % 17) - 8) / 4.0f;
        y[2 * i] = (float)((i % 3) != 0);                                  /* the event indicator */
        y[2 * i + 1] = 1.0f + (float)((i * 11) % 23) + 0.25f * x[i * D];   /* the time */
    }
    p3sv_kw ctor = {0};
    p3sv_int(&ctor, "n_estimators", 20);
    p3sv_int(&ctor, "random_state", 0);
    int64_t family = -1, state = 0;
    OK(p3sv_new("RandomSurvivalForest", &ctor, &family, &state));
    p3sv_kw none = {0};
    OK(mojolearn_member_fit(family, state, x, N, D, MOJOLEARN_DTYPE_F32, y, N, 2, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_estimator_attribute("RandomSurvivalForest", state, "unique_times_", NULL, 0, -1, &rows, &cols,
                                     &dtype));
    int64_t t_count = rows * cols;
    CHECK(t_count >= 1 && dtype == MOJOLEARN_DTYPE_F32, "RandomSurvivalForest unique_times_ %lld values, dtype %lld",
          (long long)t_count, (long long)dtype);
    /* predict_survival_function: (n_samples, len(unique_times_)) (bindings/mojolearn/_survx_rsf.py:93-94) */
    int64_t result = p3sv_read(family, state, 2, x, N, D, MOJOLEARN_DTYPE_F32, &none);
    CHECK(result > 0, "RandomSurvivalForest predict_survival_function refused: %s", last_error());
    int64_t r = 0, cc = 0;
    double *surv = p3sv_field(result, "survival", &r, &cc);
    CHECK(surv && r == N && cc == t_count, "RandomSurvivalForest survival is %lld x %lld (expected %d x %lld)",
          (long long)r, (long long)cc, N, (long long)t_count);
    if (surv && r == N && cc == t_count)
        for (int64_t i = 0; i < N; i++)
            for (int64_t t = 0; t < cc; t++)
                CHECK(surv[i * cc + t] >= 0.0 && surv[i * cc + t] <= 1.0 + 1e-6 &&
                          (t == 0 || surv[i * cc + t] <= surv[i * cc + t - 1] + 1e-6),
                      "RandomSurvivalForest survival[%lld, %lld] = %g is not a nonincreasing probability",
                      (long long)i, (long long)t, surv[i * cc + t]);
    free(surv);
    if (result > 0) OK(mojolearn_result_free(result));
    /* risk: one finite value per sample, the same from a second identical fit */
    int64_t r1 = p3sv_read(family, state, -1, x, N, D, MOJOLEARN_DTYPE_F32, &none);
    double *risk = p3sv_field(r1, "risk", &r, &cc);
    CHECK(risk && r * (cc > 0 ? cc : 1) == N, "RandomSurvivalForest risk has %lld values", (long long)r);
    int64_t family2 = -1, state2 = 0;
    OK(p3sv_new("RandomSurvivalForest", &ctor, &family2, &state2));
    OK(mojolearn_member_fit(family2, state2, x, N, D, MOJOLEARN_DTYPE_F32, y, N, 2, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t r2 = p3sv_read(family2, state2, -1, x, N, D, MOJOLEARN_DTYPE_F32, &none);
    double *risk2 = p3sv_field(r2, "risk", &r, &cc);
    CHECK(risk && risk2 && memcmp(risk, risk2, sizeof(double) * N) == 0,
          "RandomSurvivalForest: two equal fits predict different risks");
    free(risk);
    free(risk2);
    if (r1 > 0) OK(mojolearn_result_free(r1));
    if (r2 > 0) OK(mojolearn_result_free(r2));
    OK(mojolearn_member_free(family2, state2));
    /* return_array=False (survx/rsf_run.mojo:205-208 `rsf_check_return_array`) */
    p3sv_kw no_array = {0};
    p3sv_bool(&no_array, "return_array", 0);
    int64_t refused = p3sv_read(family, state, 1, x, N, D, MOJOLEARN_DTYPE_F32, &no_array);
    CHECK(refused == 0, "RandomSurvivalForest return_array=False was not refused");
    EXPECT_TEXT("NotImplementedError: mojolearn.survx.RandomSurvivalForest: return_array=False (step-function objects) "
                "is not available; the values at unique_times_ are returned as an array");
    OK(mojolearn_member_free(family, state));
}

/* fit with X of x_dtype (F32 / F64, | MOJOLEARN_LAYOUT_COLUMN_MAJOR) and y of y_dtype: the AS GIVEN reads */
static int64_t p3sv_fit_as(int64_t family, int64_t state, const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
                           const void *y, int64_t y_dtype, const p3sv_kw *k) {
    return mojolearn_member_fit(family, state, x, rows, cols, x_dtype, y, rows, 1, y_dtype, NULL, 0, MOJOLEARN_DTYPE_F64,
                                0, 0, 0, NULL, 0, 0, 0, k->n, k->n ? k->keys : NULL, k->n ? k->kinds : NULL,
                                k->n ? k->numbers : NULL, k->n ? k->integers : NULL, k->n ? k->texts : NULL,
                                k->n ? k->tuples : NULL);
}

/* a member export block (named) into a fresh buffer: its bytes, *rows / *cols / *dtype */
static void *p3sv_block(int64_t family, int64_t state, int64_t block, int64_t *rows, int64_t *cols, int64_t *dtype) {
    int64_t name = 0, count = 0;
    *rows = 0;
    *cols = 0;
    *dtype = -1;
    if (mojolearn_member_export(family, state, block, 0, NULL, 0, rows, cols, dtype, &name, &count) != 0) {
        CHECK(0, "export of block %lld refused: %s", (long long)block, last_error());
        return NULL;
    }
    int64_t item = *dtype == MOJOLEARN_DTYPE_U8 ? 1 : (*dtype == MOJOLEARN_DTYPE_F64 ? 8 : 4);
    int64_t bytes = (*rows) * (*cols) * item;
    void *buf = malloc((size_t)(bytes > 0 ? bytes : 1));
    if (bytes > 0 && mojolearn_member_export(family, state, block, 0, buf, bytes, rows, cols, dtype, &name, &count) != 0) {
        CHECK(0, "export copy of block %lld refused: %s", (long long)block, last_error());
        free(buf);
        return NULL;
    }
    return buf;
}

/* ---- audit-p3-n-surv: the AS GIVEN reads, Python's shape rule for the durations and the times, a refused refit
 * keeps the fit, numeric strings, TEXT strata, the order of p's check, calculate_variance=False, the kept TEXT and
 * per-cause blocks (every expectation from the Python doors' sources, file:line at each, or a property) */
static void p3sv_audit(void) {
    p3sv_kw none = {0};
    int64_t family = -1, state = 0, count = 0;
    const char *km = "KaplanMeierFitter";
    double d[6] = {5, 3, 6, 2, 4, 8};
    /* (the (1, n) durations refused, a refused refit keeping timeline_, alpha='0.1' as alpha=0.1, the (1, 3) times
       refused, Cox float32 = float64, p's check after X, TEXT strata = numeric strata and the unseen stratum,
       AalenJohansenFitter without variance_: member cases csmoke_c.p3surv_audit_*. What stays: export blocks and the
       column-major layout) */
    OK(p3sv_new(km, &none, &family, &state));
    OK(p3sv_fit(family, state, NULL, 0, 0, d, 6, 1, MOJOLEARN_DTYPE_F64, &none));
    /* label_ kept as TEXT: no label given is 'KM_estimate' (bindings/survival_native_door.mojo:127-131); export block
     * FAMILY + 8 (the attribute waits for SHARED NEED SN-TEXT; the block is the member's now) */
    int64_t r = 0, cc = 0, dt = -1;
    char *label = (char *)p3sv_block(family, state, 64 + 8, &r, &cc, &dt);
    CHECK(label && dt == MOJOLEARN_DTYPE_U8 && r * cc == 12 && memcmp(label, "KM_estimate", 12) == 0,
          "KaplanMeierFitter label block: dtype %lld, %lld bytes", (long long)dt, (long long)(r * cc));
    free(label);
    OK(mojolearn_member_free(family, state));

    /* CoxPHFitter: X AS GIVEN. A column-major float64 X (R's form) is read exactly: the same params_ bits as the
     * float64 row-major fit of the same values */
    const char *cox = "CoxPHFitter";
    double xr[12] = {0.0, 1.0, 1.0, 0.0, 0.5, 2.0, 2.0, 0.5, 1.5, 1.0, 0.25, 3.0};
    double xc[12];
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 2; j++) xc[j * 6 + i] = xr[i * 2 + j];
    p3sv_kw pen = {0};
    p3sv_number(&pen, "penalizer", 0.1);
    double *params[2] = {NULL, NULL};
    int64_t n_params[2] = {0, 0};
    for (int form = 0; form < 2; form++) {
        OK(p3sv_new(cox, &pen, &family, &state));
        if (form == 0) OK(p3sv_fit_as(family, state, xr, 6, 2, MOJOLEARN_DTYPE_F64, d, MOJOLEARN_DTYPE_F64, &none));
        if (form == 1)
            OK(p3sv_fit_as(family, state, xc, 6, 2, MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR, d,
                           MOJOLEARN_DTYPE_F64, &none));
        params[form] = p3sv_attr(cox, state, "params_", &n_params[form]);
        OK(mojolearn_member_free(family, state));
    }
    CHECK(params[0] && params[1] && n_params[0] == 2 && n_params[1] == 2 &&
              memcmp(params[0], params[1], sizeof(double) * 2) == 0,
          "CoxPHFitter params_ of the column-major X differ from the float64 row-major fit's");
    for (int form = 0; form < 2; form++) free(params[form]);

    /* fitters_ kept: cause c's whole Cox model at FAMILY + 40 + 19 c (the CoxPHFitter kind 1, then its nine NEW words,
     * whose first is the kind again and whose second is alpha, 0.05; its params_ at + 2), equal to row c of params_ (bindings/survx_cr_door.mojo:336-344) */
    double x6[6] = {0.1, 0.7, 0.3, 0.9, 0.5, 0.2};
    double d6[6] = {2, 3, 4, 5, 6, 7};
    double cs_e[6] = {1, 2, 1, 0, 2, 1};
    p3sv_kw cs = {0};
    p3sv_array(&cs, "event_observed", cs_e, 6);
    OK(p3sv_new("CauseSpecificCoxFitter", &none, &family, &state));
    OK(p3sv_fit(family, state, x6, 6, 1, d6, 6, 1, MOJOLEARN_DTYPE_F64, &cs));
    double *all = p3sv_attr("CauseSpecificCoxFitter", state, "params_", &count);
    for (int c = 0; c < 2; c++) {
        double *spec = (double *)p3sv_block(family, state, 64 + 40 + 19 * c, &r, &cc, &dt);
        CHECK(spec && dt == MOJOLEARN_DTYPE_F64 && r * cc >= 10 && spec[0] == 1.0 && spec[1] == 1.0 &&
                  spec[2] == 0.05,
              "CauseSpecificCoxFitter cause %d model: spec words dtype %lld, count %lld, kind %g", c, (long long)dt,
              (long long)(r * cc), spec ? spec[0] : NAN);
        free(spec);
        double *row = (double *)p3sv_block(family, state, 64 + 40 + 19 * c + 2, &r, &cc, &dt);
        CHECK(all && row && count == 2 && r * cc == 1 && row[0] == all[c],
              "CauseSpecificCoxFitter cause %d model's params_ is not row %d of params_", c, c);
        free(row);
    }
    free(all);
    /* lane w712: fitters_ presented as named states says its keys are the numbers 1, 2 ("@keys", int64), beside their
     * texts: no language reads a key's type from its text */
    int64_t kept = 0, keys[2] = {0, 0}, made[2] = {0, 0}, families[2] = {0, 0};
    OK(mojolearn_estimator_present(state, "fitters_", &kept));
    OK(mojolearn_result_get(kept, "@keys", NULL, 0, -1, &r, &cc, &dt));
    CHECK(dt == MOJOLEARN_DTYPE_I64 && r == 2, "fitters_ @keys: dtype %lld, %lld keys", (long long)dt, (long long)r);
    OK(mojolearn_result_get(kept, "@keys", keys, sizeof keys, MOJOLEARN_DTYPE_I64, &r, &cc, &dt));
    CHECK(keys[0] == 1 && keys[1] == 2, "fitters_ @keys: %lld, %lld", (long long)keys[0], (long long)keys[1]);
    OK(mojolearn_result_get(kept, "fitters_", made, sizeof made, MOJOLEARN_DTYPE_I64, &r, &cc, &dt));
    OK(mojolearn_result_get(kept, "family", families, sizeof families, MOJOLEARN_DTYPE_I64, &r, &cc, &dt));
    mojolearn_result_free(kept);
    for (int c = 0; c < 2; c++) OK(mojolearn_member_free(families[c], made[c]));
    OK(mojolearn_member_free(family, state));

    /* param_names_ kept as TEXT pairs (bindings/survx_aft_door.mojo:198-206): Weibull, one covariate */
    double x5[5] = {0.1, 0.7, 0.3, 0.9, 0.5};
    double d5[5] = {2.0, 3.0, 4.0, 5.0, 6.0};
    OK(p3sv_new("WeibullAFTFitter", &none, &family, &state));
    OK(p3sv_fit(family, state, x5, 5, 1, d5, 5, 1, MOJOLEARN_DTYPE_F64, &none));
    char *names = (char *)p3sv_block(family, state, 64 + 9, &r, &cc, &dt);
    static const char want[] = "lambda_\0x0\0lambda_\0Intercept\0rho_\0Intercept";
    CHECK(names && dt == MOJOLEARN_DTYPE_U8 && r * cc == (int64_t)sizeof want && memcmp(names, want, sizeof want) == 0,
          "WeibullAFTFitter param_names_ block: dtype %lld, %lld bytes", (long long)dt, (long long)(r * cc));
    free(names);
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3surv(void) {
    p3sv_km();
    p3sv_cox();
    p3sv_aj();
    p3sv_competing();
    p3sv_rsf();
    p3sv_audit();
}

#endif /* MOJOLEARN_SMOKE_P3SURV_H */

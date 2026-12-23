/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_lent.h: THE LENT ARRAY VALUE FROM PLAIN C (lane LENT, 2026-12-06; decision (q); design at the top of
 * core/member_lent.mojo; the rule beside MOJOLEARN_VALUE_LENT in capi/mojolearn_core.h). Included by
 * capi/tests/capi_smoke.c just before main() (it uses that file's CHECK, OK, REFUSED and last_error) and called in main
 * with the other parts:
 *
 *     #include "smoke_lent.h"                                   (before int main)
 *     if (!part || !strcmp(part, "lent")) smoke_lent();         (in main, with the other parts)
 *
 * WHAT IT PROVES (every expectation is a property of the contract, no stored number):
 *   LENT FIT       MixedLM(endog, exog, groups) made with endog and exog LENT (count_tail arrays the member reads in
 *                  place) and groups LENT (a hook's array: the core reads it into an owned copy), fitted and asked
 *                  predict(); the same values made WITHOUT the flag (other buffers) give the same fe_params, llf, the
 *                  same predict() RESULT and the same digest, bit for bit (a lent and a copied construction are the
 *                  same model). The caller's arrays are unchanged after every call (the core never writes them).
 *   NO COPY        get_param of a lent array answers its plain kind (ARRAY), count, columns and in *handle THE CALLER'S
 *                  OWN ADDRESS; a copied one answers *handle 0; get_param_items copies the caller's elements out.
 *   CLONE          mojolearn_estimator_clone of the lent state borrows the same memory (the same address) and fits
 *                  to the same fe_params.
 *   SET_PARAMS     set_params(endog=<another lent buffer>) of an unfitted lent state borrows the new buffer (its
 *                  address); exog stays the old; of the FITTED one it is refused (MixedLM's fit cannot be carried).
 *   SMALL          an array below MOJOLEARN_LENT_MIN_ELEMENTS given with the flag is copied (*handle 0) and the model
 *                  beside a lent one fits.
 *   MATRICES       KalmanFilter(transition_matrices, observation_matrices) made LENT (matrix_words arrays the member
 *                  converts once at construction) and made copied filter the same X to the same RESULT, bit for bit.
 * Serial by nature (one small library load; a few hundred elements).
 */
#ifndef MOJOLEARN_SMOKE_LENT_H
#define MOJOLEARN_SMOKE_LENT_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { LT_N = 96, LT_P = 2, LT_SMALL = 48, LT_KS = 8, LT_KT = 6 };

/* the data: three groups of n / 3 rows, x = 0, 1/8, 2/8, ... per group, endog = 1.5 * group + 0.5 * x + e with e a fixed
 * pattern of sixteenths (every value exact in float64) */
static void lt_data(int64_t n, double *endog, double *exog, double *groups, double shift) {
    for (int64_t i = 0; i < n; i++) {
        int64_t g = i / (n / 3);
        double x = (double)(i % (n / 3)) * 0.125;
        double e = (double)((i * 37) % 11 - 5) * 0.0625;
        exog[i * LT_P] = 1.0;
        exog[i * LT_P + 1] = x;
        groups[i] = (double)g;
        endog[i] = 1.5 * (double)g + 0.5 * x + e + shift;
    }
}

/* MixedLM by name: endog, exog, groups as ARRAY values; `lent` or-s MOJOLEARN_VALUE_LENT into each kind */
static int64_t lt_mixed(int64_t n, const double *endog, const double *exog, const double *groups, int lent,
                        int64_t *family, int64_t *state) {
    const char *keys[3] = {"endog", "exog", "groups"};
    int64_t flag = lent ? MOJOLEARN_VALUE_LENT : 0;
    int64_t kinds[3] = {MOJOLEARN_VALUE_ARRAY | flag, MOJOLEARN_VALUE_ARRAY | flag, MOJOLEARN_VALUE_ARRAY | flag};
    double numbers[3] = {0.0, (double)LT_P, 0.0};
    int64_t integers[3] = {n, n * LT_P, n};
    const double *tuples[3] = {endog, exog, groups};
    return mojolearn_estimator_new_with_handles("MixedLM", 3, keys, kinds, numbers, integers, NULL, tuples, NULL,
                                                family, state);
}

static int64_t lt_fit(int64_t family, int64_t state) {
    return mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F64, NULL, 0, 0, MOJOLEARN_DTYPE_F64, NULL,
                                0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* a fitted attribute as float64 into dst (cap doubles); its element count, -1 refused */
static int64_t lt_attr(const char *est, int64_t state, const char *name, double *dst, int64_t cap) {
    int64_t rows = 0, cols = 0, dtype = -1;
    int64_t rc = mojolearn_estimator_attribute(est, state, name, dst, cap * (int64_t)sizeof(double),
                                               MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype);
    CHECK(rc == 0, "lent: %s.%s: %s", est, name, last_error());
    return rc == 0 ? rows * (cols > 0 ? cols : 1) : -1;
}

/* get_param(key): *handle (the lent address or 0), *integer the count, *number the columns, *kind */
static int64_t lt_param(int64_t state, const char *key, int64_t *kind, double *cols, int64_t *count) {
    int64_t handle = -1, text_length = 0;
    OK(mojolearn_estimator_get_param(state, key, kind, cols, count, NULL, 0, &text_length, &handle));
    return handle;
}

/* method `method` of a state, no keywords, X optional (float32 rows x cols): every output kept in a RESULT */
static int64_t lt_query(const char *est, int64_t family, int64_t state, const char *method, const float *x,
                        int64_t rows, int64_t cols, int64_t *result) {
    int64_t op = -1, query = -1;
    OK(mojolearn_estimator_method(est, method, 0, NULL, 0, NULL, &op, NULL, NULL, NULL, NULL, NULL, &query));
    double value = 0.0;
    *result = 0;
    return mojolearn_member_call_named(family, state, op, x, rows, cols, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL,
                                       NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                       query >= 0 ? query + 1 : 0, &value, result);
}

/* two RESULTs hold the same fields with the same float64 bits */
static void lt_same_result(int64_t a, int64_t b, const char *what) {
    int64_t na = -1, nb = -2;
    OK(mojolearn_result_count(a, &na));
    OK(mojolearn_result_count(b, &nb));
    CHECK(na == nb && na > 0, "lent: %s: %lld and %lld result fields", what, (long long)na, (long long)nb);
    for (int64_t i = 0; i < na && na == nb; i++) {
        char name[128];
        int64_t length = 0;
        OK(mojolearn_result_name(a, i, name, (int64_t)sizeof name, &length));
        int64_t ra = 0, ca = 0, da = -1, rb = 0, cb = 0, db = -1;
        OK(mojolearn_result_get(a, name, NULL, 0, -1, &ra, &ca, &da));
        OK(mojolearn_result_get(b, name, NULL, 0, -1, &rb, &cb, &db));
        CHECK(ra == rb && ca == cb, "lent: %s: field %s is %lldx%lld and %lldx%lld", what, name, (long long)ra,
              (long long)ca, (long long)rb, (long long)cb);
        int64_t count = ra * (ca > 0 ? ca : 1);
        if (ra != rb || ca != cb || count <= 0) continue;
        double *va = (double *)calloc((size_t)count, sizeof(double));
        double *vb = (double *)calloc((size_t)count, sizeof(double));
        int64_t r = 0, c = 0, d = 0;
        OK(mojolearn_result_get(a, name, va, count * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64, &r, &c, &d));
        OK(mojolearn_result_get(b, name, vb, count * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64, &r, &c, &d));
        CHECK(memcmp(va, vb, (size_t)count * sizeof(double)) == 0, "lent: %s: field %s differs (lent vs copied)",
              what, name);
        free(va);
        free(vb);
    }
}

static void lt_same_digest(int64_t fa, int64_t sa, int64_t fb, int64_t sb) {
    char da[256], db[256];
    int64_t la = 0, lb = 0;
    OK(mojolearn_member_digest(fa, sa, da, (int64_t)sizeof da, &la));
    OK(mojolearn_member_digest(fb, sb, db, (int64_t)sizeof db, &lb));
    CHECK(la == lb && la > 0 && memcmp(da, db, (size_t)la) == 0, "lent: the lent and the copied MixedLM digests differ");
}

static void smoke_lent_mixed(void) {
    double endog[LT_N], exog[LT_N * LT_P], groups[LT_N];
    double endog_c[LT_N], exog_c[LT_N * LT_P], groups_c[LT_N];
    double keep_endog[LT_N], keep_exog[LT_N * LT_P], keep_groups[LT_N];
    lt_data(LT_N, endog, exog, groups, 0.0);
    memcpy(endog_c, endog, sizeof endog);
    memcpy(exog_c, exog, sizeof exog);
    memcpy(groups_c, groups, sizeof groups);
    memcpy(keep_endog, endog, sizeof endog);
    memcpy(keep_exog, exog, sizeof exog);
    memcpy(keep_groups, groups, sizeof groups);

    int64_t lf = -1, ls = 0, cf = -1, cs = 0;
    OK(lt_mixed(LT_N, endog, exog, groups, 1, &lf, &ls));
    OK(lt_mixed(LT_N, endog_c, exog_c, groups_c, 0, &cf, &cs));
    if (ls == 0 || cs == 0) return;

    /* NO COPY: the lent state answers the caller's own addresses; the copied one answers 0 */
    int64_t kind = -1, count = -1;
    double cols = -1.0;
    int64_t at = lt_param(ls, "exog", &kind, &cols, &count);
    CHECK(at == (int64_t)(intptr_t)exog, "lent: get_param(exog) answers %lld, not the lent address", (long long)at);
    CHECK(kind == MOJOLEARN_VALUE_ARRAY && count == LT_N * LT_P && cols == (double)LT_P,
          "lent: get_param(exog) answers kind %lld, %lld elements, %g columns", (long long)kind, (long long)count, cols);
    at = lt_param(ls, "endog", &kind, &cols, &count);
    CHECK(at == (int64_t)(intptr_t)endog && count == LT_N, "lent: get_param(endog) answers %lld (%lld elements)",
          (long long)at, (long long)count);
    at = lt_param(cs, "exog", &kind, &cols, &count);
    CHECK(at == 0 && count == LT_N * LT_P, "lent: a copied exog answers *handle %lld", (long long)at);
    double items[LT_N * LT_P];
    int64_t n_items = 0, texts_length = 0;
    OK(mojolearn_estimator_get_param_items(ls, "exog", 0, items, LT_N * LT_P, NULL, 0, NULL, 0, &n_items, &texts_length));
    CHECK(n_items == LT_N * LT_P && memcmp(items, exog, sizeof exog) == 0, "lent: get_param_items(exog) differs");

    /* LENT FIT: the lent and the copied model are the same model */
    OK(lt_fit(lf, ls));
    OK(lt_fit(cf, cs));
    double fe_l[8], fe_c[8], llf_l[1], llf_c[1];
    int64_t nl = lt_attr("MixedLM", ls, "fe_params", fe_l, 8);
    int64_t nc = lt_attr("MixedLM", cs, "fe_params", fe_c, 8);
    CHECK(nl == LT_P && nc == LT_P && memcmp(fe_l, fe_c, (size_t)LT_P * sizeof(double)) == 0,
          "lent: fe_params of the lent and the copied MixedLM differ");
    if (lt_attr("MixedLM", ls, "llf", llf_l, 1) == 1 && lt_attr("MixedLM", cs, "llf", llf_c, 1) == 1)
        CHECK(memcmp(llf_l, llf_c, sizeof(double)) == 0, "lent: llf of the lent and the copied MixedLM differ");
    int64_t rl = 0, rc = 0;
    OK(lt_query("MixedLM", lf, ls, "predict", NULL, 0, 0, &rl));
    OK(lt_query("MixedLM", cf, cs, "predict", NULL, 0, 0, &rc));
    if (rl != 0 && rc != 0) lt_same_result(rl, rc, "MixedLM predict()");
    if (rl != 0) OK(mojolearn_result_free(rl));
    if (rc != 0) OK(mojolearn_result_free(rc));
    lt_same_digest(lf, ls, cf, cs);

    /* CLONE: the same memory, the same fit */
    int64_t kf = -1, ks = 0;
    OK(mojolearn_estimator_clone(ls, &kf, &ks));
    if (ks != 0) {
        at = lt_param(ks, "exog", &kind, &cols, &count);
        CHECK(at == (int64_t)(intptr_t)exog, "lent: the clone's exog answers %lld, not the lent address", (long long)at);
        OK(lt_fit(kf, ks));
        double fe_k[8];
        if (lt_attr("MixedLM", ks, "fe_params", fe_k, 8) == LT_P)
            CHECK(memcmp(fe_k, fe_l, (size_t)LT_P * sizeof(double)) == 0, "lent: the clone's fe_params differ");
        OK(mojolearn_member_free(kf, ks));
    }

    /* SET_PARAMS: a new lent endog is borrowed; exog stays the old borrow.
     * Lane design-choices decision 7 (wired by genfix4, its W2): a fitted state keeps its fit across set_params
     * (core/member_host_params.mojo: the one wait mechanism of every member, core-params `_wait`): set_params of the
     * FITTED `ls` succeeds, fe_params still answers the old fit, and get_params answers the waiting endog2 (used at
     * the next fit). The borrow is then checked on a fresh lent state, fitted */
    double endog2[LT_N], exog2[LT_N * LT_P], groups2[LT_N];
    lt_data(LT_N, endog2, exog2, groups2, 1.0);
    const char *sk[1] = {"endog"};
    int64_t skinds[1] = {MOJOLEARN_VALUE_ARRAY | MOJOLEARN_VALUE_LENT};
    double snum[1] = {0.0};
    int64_t sint[1] = {LT_N};
    const double *stup[1] = {endog2};
    OK(mojolearn_estimator_set_params(ls, 1, sk, skinds, snum, sint, NULL, stup, NULL));
    {
        double fe_w[8];
        if (lt_attr("MixedLM", ls, "fe_params", fe_w, 8) == LT_P)
            CHECK(memcmp(fe_w, fe_l, (size_t)LT_P * sizeof(double)) == 0,
                  "lent: set_params of a fitted MixedLM changed its fe_params (the fit is kept)");
        else
            CHECK(0, "lent: a fitted MixedLM lost fe_params after set_params");
    }
    at = lt_param(ls, "endog", &kind, &cols, &count);
    CHECK(at == (int64_t)(intptr_t)endog2, "lent: set_params of a fitted MixedLM: endog answers %lld, not the waiting "
          "endog2", (long long)at);
    int64_t uf = -1, us = 0;
    OK(lt_mixed(LT_N, endog, exog, groups, 1, &uf, &us));
    if (us != 0) {
        OK(mojolearn_estimator_set_params(us, 1, sk, skinds, snum, sint, NULL, stup, NULL));
        at = lt_param(us, "endog", &kind, &cols, &count);
        CHECK(at == (int64_t)(intptr_t)endog2, "lent: after set_params endog answers %lld, not the new address",
              (long long)at);
        at = lt_param(us, "exog", &kind, &cols, &count);
        CHECK(at == (int64_t)(intptr_t)exog, "lent: after set_params(endog) exog answers %lld, not the old address",
              (long long)at);
        OK(lt_fit(uf, us));
        double fe_s[8];
        CHECK(lt_attr("MixedLM", us, "fe_params", fe_s, 8) == LT_P && fe_s[0] != fe_l[0],
              "lent: a fit after set_params(endog + 1) kept the old intercept");
        OK(mojolearn_member_free(uf, us));
    }

    /* MUTATES NOTHING */
    CHECK(memcmp(endog, keep_endog, sizeof endog) == 0 && memcmp(exog, keep_exog, sizeof exog) == 0
              && memcmp(groups, keep_groups, sizeof groups) == 0,
          "lent: the caller's lent arrays changed");
    OK(mojolearn_member_free(lf, ls));
    OK(mojolearn_member_free(cf, cs));

    /* SMALL: endog below MOJOLEARN_LENT_MIN_ELEMENTS is copied though flagged; exog beside it is lent */
    double se[LT_SMALL], sx[LT_SMALL * LT_P], sg[LT_SMALL];
    lt_data(LT_SMALL, se, sx, sg, 0.0);
    int64_t sf = -1, ss = 0;
    OK(lt_mixed(LT_SMALL, se, sx, sg, 1, &sf, &ss));
    if (ss != 0) {
        at = lt_param(ss, "endog", &kind, &cols, &count);
        CHECK(LT_SMALL < MOJOLEARN_LENT_MIN_ELEMENTS && at == 0, "lent: a %d-element endog answers *handle %lld",
              LT_SMALL, (long long)at);
        at = lt_param(ss, "exog", &kind, &cols, &count);
        CHECK(at == (int64_t)(intptr_t)sx, "lent: a %d-element exog answers %lld", LT_SMALL * LT_P, (long long)at);
        OK(lt_fit(sf, ss));
        OK(mojolearn_member_free(sf, ss));
    }
}

/* KalmanFilter by name: two 8 x 8 model matrices (64 elements: lent when flagged) */
static int64_t lt_kalman(const double *transition, const double *observation, int lent, int64_t *family,
                         int64_t *state) {
    const char *keys[2] = {"transition_matrices", "observation_matrices"};
    int64_t flag = lent ? MOJOLEARN_VALUE_LENT : 0;
    int64_t kinds[2] = {MOJOLEARN_VALUE_ARRAY | flag, MOJOLEARN_VALUE_ARRAY | flag};
    double numbers[2] = {(double)LT_KS, (double)LT_KS};
    int64_t integers[2] = {LT_KS * LT_KS, LT_KS * LT_KS};
    const double *tuples[2] = {transition, observation};
    return mojolearn_estimator_new_with_handles("KalmanFilter", 2, keys, kinds, numbers, integers, NULL, tuples, NULL,
                                                family, state);
}

static void smoke_lent_kalman(void) {
    double transition[LT_KS * LT_KS], observation[LT_KS * LT_KS];
    double transition_c[LT_KS * LT_KS], observation_c[LT_KS * LT_KS];
    for (int i = 0; i < LT_KS; i++) {
        for (int j = 0; j < LT_KS; j++) {
            transition[i * LT_KS + j] = (i == j) ? 0.5 : ((i + 1 == j) ? 0.0625 : 0.0);
            observation[i * LT_KS + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    memcpy(transition_c, transition, sizeof transition);
    memcpy(observation_c, observation, sizeof observation);
    float x[LT_KT * LT_KS];
    for (int i = 0; i < LT_KT * LT_KS; i++) x[i] = (float)((i * 7) % 13 - 6) * 0.25f;
    int64_t lf = -1, ls = 0, cf = -1, cs = 0;
    OK(lt_kalman(transition, observation, 1, &lf, &ls));
    OK(lt_kalman(transition_c, observation_c, 0, &cf, &cs));
    if (ls == 0 || cs == 0) return;
    int64_t kind = -1, count = -1;
    double cols = -1.0;
    int64_t at = lt_param(ls, "transition_matrices", &kind, &cols, &count);
    CHECK(at == (int64_t)(intptr_t)transition, "lent: KalmanFilter transition_matrices answers %lld", (long long)at);
    int64_t rl = 0, rc = 0;
    OK(lt_query("KalmanFilter", lf, ls, "filter", x, LT_KT, LT_KS, &rl));
    OK(lt_query("KalmanFilter", cf, cs, "filter", x, LT_KT, LT_KS, &rc));
    if (rl != 0 && rc != 0) lt_same_result(rl, rc, "KalmanFilter filter(X)");
    if (rl != 0) OK(mojolearn_result_free(rl));
    if (rc != 0) OK(mojolearn_result_free(rc));
    OK(mojolearn_member_free(lf, ls));
    OK(mojolearn_member_free(cf, cs));
}

static void smoke_lent(void) {
    printf("capi_smoke: part lent (decision (q): lent construction arrays, no copy)\n");
    smoke_lent_mixed();
    smoke_lent_kalman();
}

#endif /* MOJOLEARN_SMOKE_LENT_H */

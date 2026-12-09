/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_wire6.h: lane wire6 (2026-12-07), part "wire6", included by capi_smoke.c after its helpers (OK /
 * CHECK / REFUSED / last_error) and after smoke_p3vote.h (it reuses that part's pv_* named-value helpers). Through C
 * only; the expectations are the old Python package's words and behaviour (file:line beside each), never this library's:
 *
 *   notices    THE PER-CALL NOTICE CHANNEL (MOJOLEARN_CALL_NOTICES / MOJOLEARN_NOTICED): StandardScaler fitted with
 *              the reserved keyword "feature_names_in" ['a', 'b']; a transform of an unnamed X with the notice word
 *              answers MOJOLEARN_NOTICED and one UserWarning in Python's words (bindings/mojolearn/_sk_validate.py:
 *              413-414); the same call WITHOUT the word answers 0 (an old caller sees nothing new); a call naming
 *              the same columns answers 0 and leaves no notice; a fit clears them. Under R's convention
 *              ("feature_names_by_name") nothing warns (R never did).
 *   hold       SplitConformalRegressor(estimator=<the caller's LinearRegression>): the caller frees its handle at
 *              once; get_param('estimator') still answers the CALLER's handle (the old object kept a reference:
 *              _conformal_estimators.py:114) and 'estimator__fit_intercept' its value; set_params of it is served;
 *              the conformal state's free lets the held estimator go (no refusal, no leak to observe here).
 *
 *   fast       lane fast-kernels2's fast-only member cases (a FAST GPU library only): NearestNeighbors(metric=
 *              'haversine') and, on NVIDIA / AMD, minkowski at a float32-subnormal p (SciPy's float64 formula)
 *
 * One part, serial by nature (a few small fits). */
#ifndef MOJOLEARN_SMOKE_WIRE6_H
#define MOJOLEARN_SMOKE_WIRE6_H

#include <math.h>
#include <stdio.h>
#include <string.h>

#if defined(MOJOLEARN_NOTICED) && defined(MOJOLEARN_EST_STANDARDSCALER)

static const double W6_X[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 7.0};

static int64_t w6_fit_named(int64_t f, int64_t s, const char *keyword) {
    const char *keys[1] = {keyword};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXTS};
    int64_t counts[1] = {2};
    static const char names[] = "a\0b"; /* two NUL-ended values back to back */
    const char *texts[1] = {names};
    double numbers[1] = {0.0};
    return mojolearn_member_fit(f, s, W6_X, 3, 2, MOJOLEARN_DTYPE_F64, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                                0, 0, NULL, 0, 0, 0, 1, keys, kinds, numbers, counts, texts, NULL);
}

static int64_t w6_notice_count(int64_t f, int64_t s) {
    int64_t count = -1;
    OK(mojolearn_estimator_notice(f, s, -1, NULL, 0, NULL, NULL, &count));
    return count;
}

static void wire6_notices(void) {
    int64_t f = -1, s = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &f, &s));
    OK(w6_fit_named(f, s, "feature_names_in"));
    double out[6];
    /* an unnamed X, the caller reads notices: MOJOLEARN_NOTICED and Python's UserWarning */
    int64_t rc = mojolearn_member_call(f, s, MOJOLEARN_OP_TRANSFORM, W6_X, 3, 2, MOJOLEARN_DTYPE_F64, NULL, 0, 0, 0,
                                       NULL, 0, MOJOLEARN_DTYPE_F32, out, 3, 2, MOJOLEARN_DTYPE_F64,
                                       MOJOLEARN_CALL_NOTICES, NULL);
    CHECK(rc == MOJOLEARN_NOTICED, "an unnamed X after a named fit answers MOJOLEARN_NOTICED (got %lld: %s)",
          (long long)rc, rc ? last_error() : "");
    CHECK(w6_notice_count(f, s) == 1, "one call notice");
    char text[256];
    int64_t length = 0, category = 0;
    OK(mojolearn_estimator_notice(f, s, 0, text, (int64_t)sizeof text, &length, &category, NULL));
    CHECK(strcmp(text, "X does not have valid feature names, but StandardScaler was fitted with feature names") == 0
              && category == MOJOLEARN_NOTICE_CATEGORY_USER,
          "the notice is Python's UserWarning: %s (category %lld)", text, (long long)category);
    /* the same call without the word: 0, as before the channel */
    OK(mojolearn_member_call(f, s, MOJOLEARN_OP_TRANSFORM, W6_X, 3, 2, MOJOLEARN_DTYPE_F64, NULL, 0, 0, 0, NULL, 0,
                             MOJOLEARN_DTYPE_F32, out, 3, 2, MOJOLEARN_DTYPE_F64, 0, NULL));
    /* the fitted names given: no notice, and the last call's is gone */
    const char *keys[1] = {"feature_names_in"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXTS};
    int64_t counts[1] = {2};
    static const char names[] = "a\0b";
    const char *texts[1] = {names};
    double numbers[1] = {0.0};
    void *dsts[1] = {out};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {3, 2};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F64};
    OK(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, W6_X, 3, 2, MOJOLEARN_DTYPE_F64, NULL, 0, 0, 0, NULL,
                                   0, MOJOLEARN_DTYPE_F32, 1, keys, kinds, numbers, counts, texts, NULL, NULL, 0, NULL,
                                   NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes, dtypes, MOJOLEARN_CALL_NOTICES, NULL,
                                   NULL));
    CHECK(w6_notice_count(f, s) == 0, "a call with the fitted names leaves no notice");
    /* R's convention: matched by name, never a warning */
    OK(w6_fit_named(f, s, "feature_names_by_name"));
    rc = mojolearn_member_call(f, s, MOJOLEARN_OP_TRANSFORM, W6_X, 3, 2, MOJOLEARN_DTYPE_F64, NULL, 0, 0, 0, NULL, 0,
                               MOJOLEARN_DTYPE_F32, out, 3, 2, MOJOLEARN_DTYPE_F64, MOJOLEARN_CALL_NOTICES, NULL);
    CHECK(rc == 0, "R's convention never warns (got %lld)", (long long)rc);
    OK(mojolearn_member_free(f, s));
}

#if defined(MOJOLEARN_EST_SPLITCONFORMALREGRESSOR) && defined(MOJOLEARN_EST_LINEARREGRESSION) \
    && defined(MOJOLEARN_EST_VOTINGCLASSIFIER) /* (the pv_* helpers of smoke_p3vote.h) */
static void wire6_hold(void) {
    int64_t f_lr = -1, family = -1, state = 0;
    int64_t lr = pv_leaf(MOJOLEARN_EST_LINEARREGRESSION, &f_lr);
    pv_args a;
    pv_init(&a);
    pv_est(&a, "estimator", lr);
    OK(pv_new(MOJOLEARN_EST_SPLITCONFORMALREGRESSOR, &a, &family, &state));
    OK(mojolearn_member_free(f_lr, lr)); /* the C caller frees at once: the conformal state holds it */
    int64_t kind = -1, handle = 0;
    OK(mojolearn_estimator_get_param(state, "estimator", &kind, NULL, NULL, NULL, 0, NULL, &handle));
    CHECK(kind == MOJOLEARN_VALUE_ESTIMATOR && handle == lr, "get_param('estimator') is the caller's own estimator");
    double number = -1.0;
    OK(mojolearn_estimator_get_param(state, "estimator__fit_intercept", &kind, &number, NULL, NULL, 0, NULL, NULL));
    CHECK(number == 1.0, "estimator__fit_intercept read through the held estimator (got %g)", number);
    const char *k[1] = {"estimator__fit_intercept"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL};
    double off[1] = {0.0};
    int64_t ints[1] = {0};
    OK(mojolearn_estimator_set_params(state, 1, k, kinds, off, ints, NULL, NULL, NULL));
    OK(mojolearn_estimator_get_param(state, "estimator__fit_intercept", &kind, &number, NULL, NULL, 0, NULL, NULL));
    CHECK(number == 0.0, "set_params reached the caller's estimator (got %g)", number);
    OK(mojolearn_member_free(family, state));
}
#else
static void wire6_hold(void) {}
#endif

#if defined(MOJOLEARN_EST_NEARESTNEIGHBORS)
/* lane fast-kernels2's fast-only member cases (its RESULT "estimator_cases_fast_kernels2"), hand-derived: replayed on a
   FAST GPU library only (an identical library refuses each option in its old words; the CPU library is identical) */
static void w6_knn(const char *metric, double p, const float *x, const float *q, int64_t k, float *dist,
                   int64_t *ids) {
    int64_t family = -1, state = 0;
    const char *keys[3] = {"metric", "n_neighbors", "p"};
    int64_t kinds[3] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT};
    double numbers[3] = {0.0, (double)k, p};
    int64_t integers[3] = {0, k, 0};
    const char *texts[3] = {metric, NULL, NULL};
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_NEARESTNEIGHBORS, p > 0.0 ? 3 : 2, keys, kinds, numbers, integers,
                                     texts, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, x, 3, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32,
                            0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    void *dsts[2] = {dist, ids};
    int64_t ranks[2] = {2, 2}, shape[2] = {1, k}, dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_I64};
    const int64_t *shapes[2] = {shape, shape};
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, q, 1, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                   NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   NULL, 2, dsts, ranks, shapes, dtypes, 1 + 1, NULL, NULL));
    OK(mojolearn_member_free(family, state));
}

static void wire6_fast_kernels2(void) {
    int64_t device = 0, vendor = 0, mode = MOJOLEARN_MODE_IDENTICAL;
    mojolearn_core_column(&device, &vendor, &mode);
    if (device == MOJOLEARN_DEVICE_CPU || mode != MOJOLEARN_MODE_FAST) {
        printf("capi_smoke: wire6 fast-kernels2 cases skipped (an identical library refuses them)\n");
        return;
    }
    /* haversine (0, 0.1) to (0, 0): 2 asin(sin 0.05) = 0.1 */
    static const float hx[6] = {0.0f, 0.0f, 0.0f, 1.5707963f, 1.5707963f, 0.0f};
    static const float hq[2] = {0.0f, 0.1f};
    float hd[1] = {-1.0f};
    int64_t hi[1] = {-1};
    w6_knn("haversine", 0.0, hx, hq, 1, hd, hi);
    CHECK(hi[0] == 0 && fabsf(hd[0] - 0.1f) <= 1e-6f, "haversine kneighbors: %lld %g (expected 0 0.1)",
          (long long)hi[0], hd[0]);
    if (vendor == MOJOLEARN_VENDOR_CUDA || vendor == MOJOLEARN_VENDOR_HIP) {
        /* SciPy's minkowski at a subnormal p: 0 (no differing feature), 1 (one), inf (two) */
        static const float mx[6] = {0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f};
        static const float mq[2] = {0.0f, 0.0f};
        float md[2] = {-1.0f, -1.0f};
        int64_t mi[2] = {-1, -1};
        w6_knn("minkowski", 1e-40, mx, mq, 2, md, mi);
        CHECK(mi[0] == 0 && mi[1] == 1 && md[0] == 0.0f && md[1] == 1.0f,
              "minkowski p=1e-40 kneighbors: %lld %lld / %g %g (expected 0 1 / 0 1)", (long long)mi[0],
              (long long)mi[1], md[0], md[1]);
    }
}
#else
static void wire6_fast_kernels2(void) {}
#endif

static void smoke_wire6(void) {
    wire6_notices();
    wire6_hold();
    wire6_fast_kernels2();
}

#else
static void smoke_wire6(void) {}
#endif

#endif

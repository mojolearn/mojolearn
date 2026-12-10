/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3nbr.h: the neighbors family's pass-3 surface through the C library (lane M-NBR, 2026-12-06),
 * included by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part "p3nbr".
 *
 * Every expectation is a property of exact nearest-neighbor search over a 1-D set whose every distance is exact in
 * float32 (X = 0, 1, 3, 7, 8, 20; queries 1.0 and 7.25), scikit-learn's documented semantics, or a refusal's words from
 * the Python source (file:line beside each). No number is taken from this library's own output.
 *
 * Lane csmoke2-b (2026-12-09): kneighbors (NearestNeighbors, KNeighborsClassifier, the ball cover and its cosine
 * refusal), radius_neighbors / radius_neighbors_graph, the radius estimators' predictions, refusals, outlier rules and
 * effective_metric_, and the ANN indexes' searches, candidate counts, extend and refusals are member cases of
 * src/capi/tests/member_cases_csmoke_b.json (csmoke_b.p3nbr_*), replayed by every language's runner. What stays here:
 *   notices     RadiusNeighborsRegressor: none after a predict whose rows all have neighbours; then scikit-learn's
 *               UserWarning for a row with none (bindings/radius_estimators_door.mojo:652-654), read through the C
 *               interface's notice entry (its index walk and category: a C interface protocol)
 * (lane cases2: the IVFSQIndex filter (not_in) and IVFPQIndex's sets per query (row, in_set, distinct) are member
 * cases cases2_p3nbr_*.)
 */
#ifndef MOJOLEARN_SMOKE_P3NBR_H
#define MOJOLEARN_SMOKE_P3NBR_H

#include <math.h>
#include <string.h>

enum { NBR_N = 6, NBR_Q = 2 };
static const float nbr_x[NBR_N] = {0.0f, 1.0f, 3.0f, 7.0f, 8.0f, 20.0f};

/* a state made by name from n (key, kind, number) values; int values carry their integer too */
static void nbr_new(const char *est, int n, const char *const *keys, const int64_t *kinds, const double *numbers,
                    const char *const *texts, int64_t *family, int64_t *state) {
    int64_t integers[8] = {0};
    for (int i = 0; i < n && i < 8; i++) integers[i] = (int64_t)numbers[i];
    OK(mojolearn_estimator_new_named(est, n, keys, kinds, numbers, integers, texts, NULL, family, state));
}

static int64_t nbr_fit(int64_t family, int64_t state, const void *y, int64_t y_dtype, int64_t classes) {
    return mojolearn_member_fit(family, state, nbr_x, NBR_N, 1, MOJOLEARN_DTYPE_F32, y, y ? NBR_N : 0, y ? 1 : 0,
                                y_dtype, NULL, 0, MOJOLEARN_DTYPE_F32, classes, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                                NULL, NULL, NULL, NULL);
}

/* RadiusNeighborsRegressor's notices (lane AUDIT-P3-M-NBR) */
static void nbr_notice_case(void) {
    int64_t family = -1, state = 0;
    const char *rk[1] = {"radius"};
    int64_t rf[1] = {MOJOLEARN_VALUE_FLOAT};
    double r15[1] = {1.5};
    float q[NBR_Q] = {0.5f, 7.5f};
    float far[1] = {14.0f};
    float yr[NBR_N] = {0.0f, 1.0f, 3.0f, 7.0f, 8.0f, 20.0f};
    nbr_new(MOJOLEARN_EST_RADIUSNEIGHBORSREGRESSOR, 1, rk, rf, r15, NULL, &family, &state);
    OK(nbr_fit(family, state, yr, MOJOLEARN_DTYPE_F32, 0));
    float pred[NBR_Q];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, NBR_Q, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, 0, pred, NBR_Q, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    int64_t notes = -1, nlen = -1, ncat = -1;
    OK(mojolearn_estimator_notice(family, state, -1, NULL, 0, NULL, NULL, &notes));
    CHECK(notes == 0, "RadiusNeighborsRegressor: %lld notices after a predict with neighbours (expected 0)",
          (long long)notes);
    float far_pred[1] = {0.0f};
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, far, 1, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, 0, far_pred, 1, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    OK(mojolearn_estimator_notice(family, state, -1, NULL, 0, NULL, NULL, &notes));
    CHECK(notes == 1, "RadiusNeighborsRegressor: %lld notices after a row with no neighbour (expected 1)",
          (long long)notes);
    if (notes == 1) {
        char note[160];
        const char *nan_want = "One or more samples have no neighbors within specified radius; predicting NaN.";
        OK(mojolearn_estimator_notice(family, state, 0, note, (int64_t)sizeof note, &nlen, &ncat, NULL));
        CHECK(strcmp(note, nan_want) == 0, "RadiusNeighborsRegressor notice\n  got:  %s\n  want: %s", note, nan_want);
        CHECK(ncat == MOJOLEARN_NOTICE_CATEGORY_USER, "notice category %lld (expected UserWarning)", (long long)ncat);
    }
    OK(mojolearn_member_free(family, state));
}

/* (lane cases2: the IVFSQIndex filter and IVFPQIndex's sets per query are member cases cases2_p3nbr_ivf_sq_filter /
   cases2_p3nbr_ivf_pq_sets; C recoverable at 7346f9a9e9) */

static void smoke_p3nbr(void) {
    nbr_notice_case();
}

#endif /* MOJOLEARN_SMOKE_P3NBR_H */

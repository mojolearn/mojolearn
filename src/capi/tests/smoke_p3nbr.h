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
 *   filter      IVFSQIndex.search(filter=...): the filtered row 1 is never returned (FORM NEEDED NOT-IN)
 *   pq sets     IVFPQIndex's code-distance search, checked as sets per query (FORM NEEDED SET-PER-ROW)
 */
#ifndef MOJOLEARN_SMOKE_P3NBR_H
#define MOJOLEARN_SMOKE_P3NBR_H

#include <math.h>
#include <string.h>

enum { NBR_N = 6, NBR_Q = 2 };
static const float nbr_x[NBR_N] = {0.0f, 1.0f, 3.0f, 7.0f, 8.0f, 20.0f};
static const float nbr_q[NBR_Q] = {1.0f, 7.25f};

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

/* search (query 5): float32 distances, int32 ids, k columns */
static int64_t nbr_search(int64_t family, int64_t state, int k, float *dist, int32_t *ids) {
    void *dsts[2] = {dist, ids};
    int64_t ranks[2] = {2, 2}, shape[2] = {NBR_Q, k}, dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_I32};
    const int64_t *shapes[2] = {shape, shape};
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, nbr_q, NBR_Q, 1, MOJOLEARN_DTYPE_F32,
                                       NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL,
                                       NULL, NULL, NULL, NULL, 2, dsts, ranks, shapes, dtypes, 5 + 1, NULL, NULL);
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

static void nbr_index_case(void) {
    int64_t family = -1, state = 0;
    const int64_t iint[5] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT,
                             MOJOLEARN_VALUE_INT};
    float dist[NBR_Q * 2];
    int32_t ids[NBR_Q * 2];
    /* IVFSQIndex(n_lists=1, n_probes=1, n_neighbors=2) with a search filter (served: origin/main
       python/mojolearn/_ann_ivf_sq.py:142 search(queries, filter=None); the schema's optional named U8 array, one byte
       per indexed row, a row flagged 0 never returned; lane leftovers-a): row 1, query 0's nearest, is filtered out */
    const char *sq[3] = {"n_lists", "n_probes", "n_neighbors"};
    double ones[3] = {1.0, 1.0, 2.0};
    nbr_new(MOJOLEARN_EST_IVFSQINDEX, 3, sq, iint, ones, NULL, &family, &state);
    OK(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    {
        uint8_t mask[NBR_N];
        for (int i = 0; i < NBR_N; i++) mask[i] = 1;
        mask[1] = 0;
        const char *ak[1] = {"filter"};
        const void *aa[1] = {mask};
        int64_t ar[1] = {1}, ashape[1] = {NBR_N}, adt[1] = {MOJOLEARN_DTYPE_U8};
        const int64_t *ash[1] = {ashape};
        void *dsts[2] = {dist, ids};
        int64_t ranks[2] = {2, 2}, shape[2] = {NBR_Q, 2}, dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_I32};
        const int64_t *shapes[2] = {shape, shape};
        OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, nbr_q, NBR_Q, 1, MOJOLEARN_DTYPE_F32,
                                       NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 1,
                                       ak, aa, ar, ash, adt, 2, dsts, ranks, shapes, dtypes, 5 + 1, NULL, NULL));
        for (int i = 0; i < NBR_Q * 2; i++)
            CHECK(ids[i] != 1, "IVFSQIndex search with a filter returned the filtered row 1 at %d", i);
    }
    OK(mojolearn_member_free(family, state));
    /* IVFPQIndex(n_lists=1, n_probes=1, n_neighbors=2, pq_dim=1, pq_bits=2): four codes over six points quantize
     * neighbours together and the search ranks by CODE distance (no exact re-rank; ties go to the lower code,
     * DEVIATION 5801), so the k-means split of {0, 1, 3} decides ties there: checked as sets, the query 1.0's two
     * nearest within rows {0, 1, 2} and the query 7.25's are {3, 4} */
    const char *pq[5] = {"n_lists", "n_probes", "n_neighbors", "pq_dim", "pq_bits"};
    double pvals[5] = {1.0, 1.0, 2.0, 1.0, 2.0};
    nbr_new(MOJOLEARN_EST_IVFPQINDEX, 5, pq, iint, pvals, NULL, &family, &state);
    OK(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    OK(nbr_search(family, state, 2, dist, ids));
    CHECK(ids[0] != ids[1] && ids[0] >= 0 && ids[0] <= 2 && ids[1] >= 0 && ids[1] <= 2
              && ((ids[2] == 3 && ids[3] == 4) || (ids[2] == 4 && ids[3] == 3)),
          "IVFPQIndex search ids %d %d / %d %d (want two of {0, 1, 2} / {3, 4})", ids[0], ids[1], ids[2], ids[3]);
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3nbr(void) {
    nbr_notice_case();
    nbr_index_case();
}

#endif /* MOJOLEARN_SMOKE_P3NBR_H */

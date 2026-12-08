/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3nbr.h: the neighbors family's pass-3 surface through the C library (lane M-NBR, 2026-12-06),
 * included by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part "p3nbr".
 *
 * Every expectation is a property of exact nearest-neighbor search over a 1-D set whose every distance is exact in
 * float32 (X = 0, 1, 3, 7, 8, 20; queries 1.0 and 7.25: the distances 0, 1, 0.25, 0.75 and their squares are exact
 * in both the expanded and the unexpanded forms), scikit-learn's documented semantics (kneighbors nearest first with
 * ties by the lower index; radius_neighbors(X=None) leaves each row out of its own neighbors, except Mojolearn's
 * RadiusNeighbors, whose DEVIATION 2375 keeps it, bindings/mojolearn/neighbors.py:1151; RadiusNeighborsClassifier's
 * vote and its 'most_frequent' outlier rule, np.bincount(y).argmax()), or a refusal's words from the Python source
 * (file:line beside each). No number is taken from this library's own output.
 *
 *   kneighbors          NearestNeighbors and KNeighborsClassifier: two outputs (float32 distances, int64 ids), the
 *                       n_neighbors keyword, return_distance=False with no distance buffer, the range refusal;
 *                       algorithm='rbc' (the same exact neighbours, n_candidate_distances_, used_query_tile_ None)
 *                       and the ball cover's metric refusal at the query (Python's words)
 *   radius_neighbors    RadiusNeighbors' RESULT (indptr, indices, distances), sort_results, X None (self kept);
 *                       NearestNeighbors' radius_neighbors_graph (X None, self left out)
 *   radius estimators   RadiusNeighborsClassifier predict / predict_proba / the no-neighbour refusal / 'most_frequent';
 *                       an outlier label refused in words on the C path; RadiusNeighborsRegressor predict
 *   IVFIndex            a GPU column: fit, search with every list probed (exact), extend, n_candidates_; the CPU
 *                       column refuses its construction (devices ['gpu'])
 *   ANN indexes         IVFPQIndex, IVFSQIndex, CagraIndex: fit and search (every list probed / every row seeded:
 *                       the exact neighbours' ids), n_candidates_; IVFRaBitQIndex: fit, search's shapes and
 *                       candidate counts; a search filter refused in words
 */
#ifndef MOJOLEARN_SMOKE_P3NBR_H
#define MOJOLEARN_SMOKE_P3NBR_H

#include <math.h>
#include <string.h>

enum { NBR_N = 6, NBR_Q = 2 };
static const float nbr_x[NBR_N] = {0.0f, 1.0f, 3.0f, 7.0f, 8.0f, 20.0f};
static const float nbr_q[NBR_Q] = {1.0f, 7.25f};

static int nbr_close(float got, float want) { return fabsf(got - want) <= 1e-6f; }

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

/* kneighbors (query 1): dsts float32 distances and int64 ids, k columns; one optional keyword */
static int64_t nbr_kneighbors(int64_t family, int64_t state, const char *key, int64_t kind, double number, int k,
                              float *dist, int64_t *ids) {
    const char *keys[1] = {key};
    int64_t kinds[1] = {kind}, integers[1] = {(int64_t)number};
    double numbers[1] = {number};
    void *dsts[2] = {dist, ids};
    int64_t ranks[2] = {2, 2}, shape[2] = {NBR_Q, k}, dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_I64};
    const int64_t *shapes[2] = {shape, shape};
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, nbr_q, NBR_Q, 1, MOJOLEARN_DTYPE_F32,
                                       NULL, 0, 0, 0, NULL, 0, 0, key ? 1 : 0, key ? keys : NULL, kinds, numbers,
                                       integers, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 2, dsts, ranks,
                                       shapes, dtypes, 1 + 1, NULL, NULL);
}

static void nbr_kneighbors_case(void) {
    int64_t family = -1, state = 0;
    const char *k2[1] = {"n_neighbors"};
    int64_t ki[1] = {MOJOLEARN_VALUE_INT};
    double two[1] = {2.0};
    nbr_new(MOJOLEARN_EST_NEARESTNEIGHBORS, 1, k2, ki, two, NULL, &family, &state);
    OK(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    /* before any query: Python's AttributeError (bindings/mojolearn/neighbors.py:239, set by the first query) */
    int64_t r = -1, c = -1, t = -1, word = -1;
    REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_NEARESTNEIGHBORS, state, "used_query_tile_", &word, 8, -1, &r,
                                          &c, &t), "used_query_tile_ before a query");
    EXPECT_TEXT("AttributeError: 'NearestNeighbors' object has no attribute 'used_query_tile_'");
    float dist[NBR_Q * 2];
    int64_t ids[NBR_Q * 2];
    memset(ids, 0x7f, sizeof ids);
    OK(nbr_kneighbors(family, state, NULL, 0, 0.0, 2, dist, ids));
    CHECK(ids[0] == 1 && ids[1] == 0 && ids[2] == 3 && ids[3] == 4, "kneighbors ids %lld %lld / %lld %lld (expected "
          "1 0 / 3 4)", (long long)ids[0], (long long)ids[1], (long long)ids[2], (long long)ids[3]);
    CHECK(nbr_close(dist[0], 0.0f) && nbr_close(dist[1], 1.0f) && nbr_close(dist[2], 0.25f) && nbr_close(dist[3], 0.75f),
          "kneighbors distances %g %g / %g %g (expected 0 1 / 0.25 0.75)", dist[0], dist[1], dist[2], dist[3]);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_NEARESTNEIGHBORS, state, "used_query_tile_", &word, 8, -1, &r, &c,
                                     &t));
    CHECK(r == 1 && c == 1 && t == MOJOLEARN_DTYPE_I64 && word >= 0, "used_query_tile_ %lld (%lld x %lld dtype %lld)",
          (long long)word, (long long)r, (long long)c, (long long)t);
    /* the keyword: n_neighbors=1 (the constructor's is 2) */
    float d1[NBR_Q];
    int64_t i1[NBR_Q];
    OK(nbr_kneighbors(family, state, "n_neighbors", MOJOLEARN_VALUE_INT, 1.0, 1, d1, i1));
    CHECK(i1[0] == 1 && i1[1] == 3, "kneighbors(n_neighbors=1) ids %lld %lld (expected 1 3)", (long long)i1[0],
          (long long)i1[1]);
    /* the range refusal (core/parallel_neighbor_worker_run.mojo `neighbor_k_admit`, the door's words) */
    float d7[NBR_Q * 7];
    int64_t i7[NBR_Q * 7];
    REFUSED(nbr_kneighbors(family, state, "n_neighbors", MOJOLEARN_VALUE_INT, 7.0, 7, d7, i7), "n_neighbors 7 of 6 rows");
    EXPECT_TEXT("ValueError: n_neighbors must be in [1, reference rows]");
    REFUSED(nbr_kneighbors(family, state, "n_neighbors", MOJOLEARN_VALUE_FLOAT, 1.5, 1, d1, i1), "n_neighbors 1.5");
    EXPECT_TEXT("TypeError: n_neighbors must be an int");
    /* return_distance=False: the ids alone, no distance buffer */
    {
        const char *keys[1] = {"return_distance"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL}, integers[1] = {0};
        double numbers[1] = {0.0};
        int64_t only[NBR_Q * 2];
        void *dsts[2] = {NULL, only};
        int64_t ranks[2] = {2, 2}, shape[2] = {NBR_Q, 2}, dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_I64};
        const int64_t *shapes[2] = {shape, shape};
        OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, nbr_q, NBR_Q, 1, MOJOLEARN_DTYPE_F32, NULL,
                                       0, 0, 0, NULL, 0, 0, 1, keys, kinds, numbers, integers, NULL, NULL, NULL, 0,
                                       NULL, NULL, NULL, NULL, NULL, 2, dsts, ranks, shapes, dtypes, 1 + 1, NULL,
                                       NULL));
        CHECK(only[0] == 1 && only[1] == 0 && only[2] == 3 && only[3] == 4, "kneighbors(return_distance=False) ids");
    }
    /* the same fit twice gives the same bits (the member borrows nothing it does not own after the fit) */
    float again[NBR_Q * 2];
    int64_t again_ids[NBR_Q * 2];
    OK(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    OK(nbr_kneighbors(family, state, NULL, 0, 0.0, 2, again, again_ids));
    CHECK(memcmp(again, dist, sizeof dist) == 0 && memcmp(again_ids, ids, sizeof ids) == 0, "a refit's kneighbors bits");
    OK(mojolearn_member_free(family, state));

    /* the classifier's kneighbors: the same body (KNeighborsClassifier.kneighbors is NearestNeighbors') */
    int32_t y[NBR_N] = {0, 0, 1, 1, 1, 2};
    nbr_new(MOJOLEARN_EST_KNEIGHBORSCLASSIFIER, 1, k2, ki, two, NULL, &family, &state);
    OK(nbr_fit(family, state, y, MOJOLEARN_DTYPE_I32, MOJOLEARN_CLASSES_LABELS));
    OK(nbr_kneighbors(family, state, NULL, 0, 0.0, 2, again, again_ids));
    CHECK(again_ids[0] == 1 && again_ids[1] == 0 && again_ids[2] == 3 && again_ids[3] == 4,
          "KNeighborsClassifier.kneighbors ids");
    OK(mojolearn_member_free(family, state));

    /* algorithm='rbc': the exact random ball cover, the same neighbours (NearestNeighbors' docstring) */
    const char *rk[2] = {"n_neighbors", "algorithm"};
    int64_t rkind[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double rnum[2] = {2.0, 0.0};
    const char *rtext[2] = {NULL, "rbc"};
    nbr_new(MOJOLEARN_EST_NEARESTNEIGHBORS, 2, rk, rkind, rnum, rtext, &family, &state);
    OK(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    OK(nbr_kneighbors(family, state, NULL, 0, 0.0, 2, again, again_ids));
    CHECK(again_ids[0] == 1 && again_ids[1] == 0 && again_ids[2] == 3 && again_ids[3] == 4, "rbc kneighbors ids");
    CHECK(nbr_close(again[2], 0.25f) && nbr_close(again[3], 0.75f), "rbc kneighbors distances %g %g", again[2],
          again[3]);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_NEARESTNEIGHBORS, state, "n_candidate_distances_", &word, 8, -1, &r,
                                     &c, &t));
    CHECK(word >= 0, "n_candidate_distances_ %lld", (long long)word);
    /* Python's used_query_tile_ is None after a ball-cover search (bindings/parallel_neighbor_worker_door.mojo:230) */
    REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_NEARESTNEIGHBORS, state, "used_query_tile_", &word, 8, -1, &r,
                                          &c, &t), "used_query_tile_ after an rbc search");
    OK(mojolearn_member_free(family, state));
    /* the ball cover refuses cosine at the query, in Python's words (neighbors/neighbors_knn_run.mojo:213) */
    const char *ck[2] = {"algorithm", "metric"};
    int64_t ckind[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
    double cnum[2] = {0.0, 0.0};
    const char *ctext[2] = {"rbc", "cosine"};
    nbr_new(MOJOLEARN_EST_NEARESTNEIGHBORS, 2, ck, ckind, cnum, ctext, &family, &state);
    float xc[NBR_N * 2];
    for (int i = 0; i < NBR_N; i++) {
        xc[2 * i] = 1.0f + nbr_x[i];
        xc[2 * i + 1] = 1.0f;
    }
    OK(mojolearn_member_fit(family, state, xc, NBR_N, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    {
        float qd[2 * 5];
        int64_t qi[2 * 5];
        float q2[4] = {2.0f, 1.0f, 8.0f, 1.0f};
        void *dsts[2] = {qd, qi};
        int64_t ranks[2] = {2, 2}, shape[2] = {2, 5}, dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_I64};
        const int64_t *shapes[2] = {shape, shape};
        REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, q2, 2, 2, MOJOLEARN_DTYPE_F32, NULL, 0,
                                            0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                                            NULL, NULL, NULL, 2, dsts, ranks, shapes, dtypes, 1 + 1, NULL, NULL),
                "rbc kneighbors under cosine");
        CHECK(strstr(last_error(), "mojolearn NearestNeighbors: metric='cosine' is REFUSED on the random ball cover.")
              != NULL, "rbc cosine refusal words: %s", last_error());
    }
    OK(mojolearn_member_free(family, state));
}

/* a RESULT field as int64 values (its own dtype converted by the core), `count` expected */
static void nbr_result_i64(int64_t result, const char *name, int64_t *dst, int64_t count) {
    int64_t r = -1, c = -1, t = -1;
    OK(mojolearn_result_get(result, name, NULL, 0, -1, &r, &c, &t));
    CHECK(r == count, "result field %s has %lld values (expected %lld)", name, (long long)r, (long long)count);
    if (r == count && count > 0)
        OK(mojolearn_result_get(result, name, dst, count * 8, MOJOLEARN_DTYPE_I64, &r, &c, &t));
}

/* radius_neighbors (query 8) / radius_neighbors_graph (query 9) with up to three keywords; X NULL: the fitted rows */
static int64_t nbr_radius(int64_t family, int64_t state, int query, const float *x, int64_t rows, int n,
                          const char *const *keys, const int64_t *kinds, const double *numbers,
                          const char *const *texts, int64_t *result) {
    int64_t integers[3] = {0, 0, 0};
    for (int i = 0; i < n; i++) integers[i] = (int64_t)numbers[i];
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, x, x ? rows : 0, x ? 1 : 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, n, keys, kinds, numbers,
                                       integers, texts, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                                       NULL, NULL, query + 1, NULL, result);
}

static void nbr_radius_case(void) {
    int64_t family = -1, state = 0, result = 0;
    const char *rk[1] = {"radius"};
    int64_t rf[1] = {MOJOLEARN_VALUE_FLOAT};
    double r15[1] = {1.5};
    nbr_new(MOJOLEARN_EST_RADIUSNEIGHBORS, 1, rk, rf, r15, NULL, &family, &state);
    OK(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    /* query 1.0 within 1.5: rows 0 (distance 1) and 1 (0), ascending ids */
    int64_t indptr[8], ind[16];
    float data[16];
    OK(nbr_radius(family, state, 8, nbr_q, 1, 0, NULL, NULL, NULL, NULL, &result));
    nbr_result_i64(result, "indptr", indptr, 2);
    nbr_result_i64(result, "indices", ind, 2);
    CHECK(indptr[0] == 0 && indptr[1] == 2 && ind[0] == 0 && ind[1] == 1, "radius_neighbors(1.0) ids %lld %lld",
          (long long)ind[0], (long long)ind[1]);
    int64_t r = -1, c = -1, t = -1;
    OK(mojolearn_result_get(result, "distances", data, (int64_t)sizeof data, MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(nbr_close(data[0], 1.0f) && nbr_close(data[1], 0.0f), "radius_neighbors(1.0) distances %g %g", data[0],
          data[1]);
    OK(mojolearn_result_free(result));
    /* sort_results=True: each row by increasing distance */
    const char *sk[1] = {"sort_results"};
    int64_t sb[1] = {MOJOLEARN_VALUE_BOOL};
    double one[1] = {1.0};
    OK(nbr_radius(family, state, 8, nbr_q, 1, 1, sk, sb, one, NULL, &result));
    nbr_result_i64(result, "indices", ind, 2);
    CHECK(ind[0] == 1 && ind[1] == 0, "radius_neighbors(sort_results=True) ids %lld %lld", (long long)ind[0],
          (long long)ind[1]);
    OK(mojolearn_result_free(result));
    /* RadiusNeighbors' own sort refusal (core/parallel_neighbor_worker_run.mojo `neighbor_sort_admit`) */
    const char *bk[2] = {"return_distance", "sort_results"};
    int64_t bb[2] = {MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_BOOL};
    double fb[2] = {0.0, 1.0};
    REFUSED(nbr_radius(family, state, 8, nbr_q, 1, 2, bk, bb, fb, NULL, &result), "sort without distances");
    EXPECT_TEXT("ValueError: sort_results=True requires return_distance=True");
    /* X None: the fitted rows, each row's own entry KEPT (RadiusNeighbors' DEVIATION 2375) */
    OK(nbr_radius(family, state, 8, NULL, 0, 0, NULL, NULL, NULL, NULL, &result));
    nbr_result_i64(result, "indptr", indptr, NBR_N + 1);
    int64_t want_ptr[NBR_N + 1] = {0, 2, 4, 5, 7, 9, 10};
    CHECK(memcmp(indptr, want_ptr, sizeof want_ptr) == 0, "radius_neighbors() row starts");
    OK(mojolearn_result_free(result));
    OK(mojolearn_member_free(family, state));

    /* NearestNeighbors.radius_neighbors_graph(X=None, radius=1.5): each row left out of its own row */
    nbr_new(MOJOLEARN_EST_NEARESTNEIGHBORS, 1, rk, rf, r15, NULL, &family, &state);
    OK(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    OK(nbr_radius(family, state, 9, NULL, 0, 0, NULL, NULL, NULL, NULL, &result));
    nbr_result_i64(result, "indptr", indptr, NBR_N + 1);
    nbr_result_i64(result, "indices", ind, 4);
    int64_t graph_ptr[NBR_N + 1] = {0, 1, 2, 2, 3, 4, 4}, graph_ind[4] = {1, 0, 4, 3};
    CHECK(memcmp(indptr, graph_ptr, sizeof graph_ptr) == 0 && memcmp(ind, graph_ind, sizeof graph_ind) == 0,
          "radius_neighbors_graph() CSR");
    OK(mojolearn_result_get(result, "data", data, (int64_t)sizeof data, MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r == 4 && data[0] == 1.0f && data[3] == 1.0f, "radius_neighbors_graph connectivity data");
    OK(mojolearn_result_free(result));
    /* the mode's refusal (bindings/radius_estimators_door.mojo:434) */
    const char *mk[1] = {"mode"};
    int64_t mt[1] = {MOJOLEARN_VALUE_TEXT};
    double m0[1] = {0.0};
    const char *mtext[1] = {"weights"};
    REFUSED(nbr_radius(family, state, 9, NULL, 0, 1, mk, mt, m0, mtext, &result), "graph mode 'weights'");
    EXPECT_TEXT("ValueError: Unsupported mode, must be one of \"connectivity\", or \"distance\" but got 'weights' "
                "instead");
    OK(mojolearn_member_free(family, state));
}

static void nbr_radius_estimators_case(void) {
    int64_t family = -1, state = 0;
    int32_t y[NBR_N] = {0, 0, 1, 1, 1, 2};
    const char *rk[1] = {"radius"};
    int64_t rf[1] = {MOJOLEARN_VALUE_FLOAT};
    double r15[1] = {1.5};
    float q[NBR_Q] = {0.5f, 7.5f};
    nbr_new(MOJOLEARN_EST_RADIUSNEIGHBORSCLASSIFIER, 1, rk, rf, r15, NULL, &family, &state);
    OK(nbr_fit(family, state, y, MOJOLEARN_DTYPE_I32, MOJOLEARN_CLASSES_LABELS));
    /* 0.5: rows 0, 1 (class 0); 7.5: rows 3, 4 (class 1) */
    int32_t labels[NBR_Q] = {-1, -1};
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, NBR_Q, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, 0, labels, NBR_Q, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
    CHECK(labels[0] == 0 && labels[1] == 1, "RadiusNeighborsClassifier predict %d %d (expected 0 1)", labels[0],
          labels[1]);
    float proba[NBR_Q * 3];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, q, NBR_Q, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             0, NULL, 0, 0, proba, NBR_Q, 3, MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(proba[0] == 1.0f && proba[1] == 0.0f && proba[2] == 0.0f && proba[4] == 1.0f,
          "RadiusNeighborsClassifier predict_proba rows");
    /* a query with no training point within the radius and no outlier rule (bindings/radius_estimators_door.mojo:561) */
    float far[1] = {14.0f};
    int32_t one_label[1];
    REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, far, 1, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                  NULL, 0, 0, one_label, 1, 1, MOJOLEARN_DTYPE_I32, 0, NULL), "no neighbour");
    EXPECT_TEXT("ValueError: No neighbors found for test samples array([0]), you can try using larger radius, giving "
                "a label for outliers, or considering removing them from your dataset.");
    OK(mojolearn_member_free(family, state));
    /* outlier_label='most_frequent': np.bincount([0, 0, 1, 1, 1, 2]).argmax() == 1 */
    const char *ok[2] = {"radius", "outlier_label"};
    int64_t okind[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_TEXT};
    double onum[2] = {1.5, 0.0};
    const char *otext[2] = {NULL, "most_frequent"};
    nbr_new(MOJOLEARN_EST_RADIUSNEIGHBORSCLASSIFIER, 2, ok, okind, onum, otext, &family, &state);
    OK(nbr_fit(family, state, y, MOJOLEARN_DTYPE_I32, MOJOLEARN_CLASSES_LABELS));
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, far, 1, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, 0, one_label, 1, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
    CHECK(one_label[0] == 1, "outlier_label='most_frequent' predicts %d (expected 1)", one_label[0]);
    OK(mojolearn_member_free(family, state));
    /* a label as the outlier: served since lane lack-b3 (outlier_label_, NEIGHBORS_BLOCK_OUTLIER_LABEL; rt-classical:
       this asserted the stale "not served yet" refusal): a row with no neighbor predicts that label, as Python */
    int64_t lkind[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT};
    double lnum[2] = {1.5, 0.0};
    int64_t lint[2] = {0, 0};
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RADIUSNEIGHBORSCLASSIFIER, 2, ok, lkind, lnum, lint, NULL, NULL,
                                     &family, &state));
    OK(nbr_fit(family, state, y, MOJOLEARN_DTYPE_I32, MOJOLEARN_CLASSES_LABELS));
    one_label[0] = -1;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, far, 1, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, 0, one_label, 1, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
    CHECK(one_label[0] == 0, "outlier_label=0 predicts %d (expected 0)", one_label[0]);
    OK(mojolearn_member_free(family, state));

    /* RadiusNeighborsRegressor: the mean target of the rows within the radius (0.5: rows 0, 1, targets 0 and 1) */
    float yr[NBR_N] = {0.0f, 1.0f, 3.0f, 7.0f, 8.0f, 20.0f};
    nbr_new(MOJOLEARN_EST_RADIUSNEIGHBORSREGRESSOR, 1, rk, rf, r15, NULL, &family, &state);
    OK(nbr_fit(family, state, yr, MOJOLEARN_DTYPE_F32, 0));
    float pred[NBR_Q];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, NBR_Q, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, 0, pred, NBR_Q, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(nbr_close(pred[0], 0.5f) && nbr_close(pred[1], 7.5f), "RadiusNeighborsRegressor predict %g %g (expected 0.5 "
          "7.5)", pred[0], pred[1]);
    /* lane AUDIT-P3-M-NBR: no notice after a predict whose rows all have neighbours; then a row with none (14.0:
     * the nearest rows 8 and 20 are 6 away) predicts NaN with scikit-learn's UserWarning
     * (bindings/radius_estimators_door.mojo:652-654), read as the state's notice */
    int64_t notes = -1, nlen = -1, ncat = -1;
    OK(mojolearn_estimator_notice(family, state, -1, NULL, 0, NULL, NULL, &notes));
    CHECK(notes == 0, "RadiusNeighborsRegressor: %lld notices after a predict with neighbours (expected 0)",
          (long long)notes);
    float far_pred[1] = {0.0f};
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, far, 1, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, 0, far_pred, 1, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(isnan(far_pred[0]), "RadiusNeighborsRegressor predicts %g for a row with no neighbour (expected NaN)",
          far_pred[0]);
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
    /* effective_metric_ (scikit-learn: minkowski at p = 2 is 'euclidean'; bindings/radius_estimators_door.mojo:115) */
    char eff[16];
    int64_t er = 0, ec = 0, et = 0;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RADIUSNEIGHBORSREGRESSOR, state, "effective_metric_", eff,
                                     (int64_t)sizeof eff, -1, &er, &ec, &et));
    CHECK(et == MOJOLEARN_DTYPE_TEXT && !strcmp(eff, "euclidean"), "effective_metric_ '%s' (expected 'euclidean')",
          eff);
    OK(mojolearn_member_free(family, state));
    /* metric='l1' keeps the caller's spelling; minkowski at p = 1 is 'manhattan', at p = 3 'minkowski' */
    const char *mk[2] = {"radius", "metric"};
    int64_t mkind[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_TEXT};
    double mnum[2] = {1.5, 0.0};
    const char *mtext[2] = {NULL, "l1"};
    nbr_new(MOJOLEARN_EST_RADIUSNEIGHBORSREGRESSOR, 2, mk, mkind, mnum, mtext, &family, &state);
    OK(nbr_fit(family, state, yr, MOJOLEARN_DTYPE_F32, 0));
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RADIUSNEIGHBORSREGRESSOR, state, "effective_metric_", eff,
                                     (int64_t)sizeof eff, -1, &er, &ec, &et));
    CHECK(!strcmp(eff, "l1"), "effective_metric_ '%s' (expected 'l1')", eff);
    OK(mojolearn_member_free(family, state));
    const char *pk[2] = {"radius", "p"};
    int64_t pkind[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT};
    double p1[2] = {1.5, 1.0}, p3[2] = {1.5, 3.0};
    nbr_new(MOJOLEARN_EST_RADIUSNEIGHBORSREGRESSOR, 2, pk, pkind, p1, NULL, &family, &state);
    OK(nbr_fit(family, state, yr, MOJOLEARN_DTYPE_F32, 0));
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RADIUSNEIGHBORSREGRESSOR, state, "effective_metric_", eff,
                                     (int64_t)sizeof eff, -1, &er, &ec, &et));
    CHECK(!strcmp(eff, "manhattan"), "effective_metric_ at p=1 '%s' (expected 'manhattan')", eff);
    OK(mojolearn_member_free(family, state));
    nbr_new(MOJOLEARN_EST_RADIUSNEIGHBORSREGRESSOR, 2, pk, pkind, p3, NULL, &family, &state);
    OK(nbr_fit(family, state, yr, MOJOLEARN_DTYPE_F32, 0));
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RADIUSNEIGHBORSREGRESSOR, state, "effective_metric_", eff,
                                     (int64_t)sizeof eff, -1, &er, &ec, &et));
    CHECK(!strcmp(eff, "minkowski"), "effective_metric_ at p=3 '%s' (expected 'minkowski')", eff);
    OK(mojolearn_member_free(family, state));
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

static void nbr_index_case(void) {
    int64_t device = -1, vendor = -1, mode = -1, family = -1, state = 0, r = -1, c = -1, t = -1;
    OK(mojolearn_core_column(&device, &vendor, &mode));
    /* IVFIndex(n_lists=2, n_probes=2, n_neighbors=2): every list probed, so the exact neighbours; sqeuclidean */
    const char *ik[3] = {"n_lists", "n_probes", "n_neighbors"};
    int64_t iint[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double ivals[3] = {2.0, 2.0, 2.0};
    float dist[NBR_Q * 2];
    int32_t ids[NBR_Q * 2];
    if (device == MOJOLEARN_DEVICE_GPU) {
        nbr_new(MOJOLEARN_EST_IVFINDEX, 3, ik, iint, ivals, NULL, &family, &state);
        OK(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
        OK(nbr_search(family, state, 2, dist, ids));
        CHECK(ids[0] == 1 && ids[1] == 0 && ids[2] == 3 && ids[3] == 4, "IVFIndex search ids %d %d / %d %d", ids[0],
              ids[1], ids[2], ids[3]);
        CHECK(nbr_close(dist[1], 1.0f) && nbr_close(dist[2], 0.0625f) && nbr_close(dist[3], 0.5625f),
              "IVFIndex sqeuclidean distances %g %g %g", dist[1], dist[2], dist[3]);
        int32_t counts[NBR_Q];
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_IVFINDEX, state, "n_candidates_", counts, (int64_t)sizeof counts,
                                         -1, &r, &c, &t));
        CHECK(counts[0] == NBR_N && counts[1] == NBR_N, "IVFIndex n_candidates_ %d %d (every row of both lists)",
              counts[0], counts[1]);
        /* extend by one row (7.25, the second query): the next search finds it at distance 0 with the next id
           (cuVS ivf_flat::extend, adaptive_centers=False: the new rows take ids n_rows_, n_rows_ + 1, ...) */
        float more[1] = {7.25f};
        OK(mojolearn_member_fit(family, state, more, 1, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                                NULL, NULL, NULL));
        OK(nbr_search(family, state, 2, dist, ids));
        CHECK(ids[2] == NBR_N && nbr_close(dist[2], 0.0f), "IVFIndex search after extend: id %d distance %g (expected "
              "the new row %d at 0)", ids[2], dist[2], (int)NBR_N);
        int64_t rows_word = -1;
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_IVFINDEX, state, "n_rows_", &rows_word, 8, -1, &r, &c, &t));
        CHECK(rows_word == NBR_N + 1, "IVFIndex n_rows_ after extend %lld", (long long)rows_word);
        OK(mojolearn_member_free(family, state));
    } else {
        /* lane AUDIT-P3-M-NBR: the construction is served, as Python's; the fit is refused, as Python's IVFIndex.fit
           on a CPU-only install (bindings/mojolearn/_ivf_impl.py:195-202). The schema's devices ['gpu'] is the
           manifest's data: the core refuses nothing at NEW for it. */
        nbr_new(MOJOLEARN_EST_IVFINDEX, 3, ik, iint, ivals, NULL, &family, &state);
        REFUSED(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0), "IVFIndex fit on the CPU column");
        CHECK(strstr(last_error(), "ImportError: mojolearn IVFIndex: building the index needs a GPU") != NULL,
              "IVFIndex CPU fit refusal words: %s", last_error());
        OK(mojolearn_member_free(family, state));
    }
    /* IVFSQIndex(n_lists=1, n_probes=1, n_neighbors=2) and IVFPQIndex(n_lists=1, n_probes=1, pq_dim=1): one list,
       every row scanned; the quantized distances keep the order of these well-separated rows */
    const char *sq[3] = {"n_lists", "n_probes", "n_neighbors"};
    double ones[3] = {1.0, 1.0, 2.0};
    nbr_new(MOJOLEARN_EST_IVFSQINDEX, 3, sq, iint, ones, NULL, &family, &state);
    OK(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    OK(nbr_search(family, state, 2, dist, ids));
    CHECK(ids[0] == 1 && ids[1] == 0 && ids[2] == 3 && ids[3] == 4, "IVFSQIndex search ids %d %d / %d %d", ids[0],
          ids[1], ids[2], ids[3]);
    int32_t counts[NBR_Q];
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_IVFSQINDEX, state, "n_candidates_", counts, (int64_t)sizeof counts,
                                     -1, &r, &c, &t));
    CHECK(counts[0] == NBR_N && counts[1] == NBR_N, "IVFSQIndex n_candidates_ %d %d", counts[0], counts[1]);
    /* a search filter (served: origin/main python/mojolearn/_ann_ivf_sq.py:142 search(queries, filter=None); the
       schema's optional named U8 array, one byte per indexed row, a row flagged 0 never returned; lane leftovers-a):
       row 1, query 0's nearest, is filtered out */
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
    /* pq_bits 2: 2**pq_bits codebook entries need at least that many rows (x_ann/ivf_pq_core.mojo `pq_validate`, the
     * Python class's rule); the default 8 (256 entries) refuses these 6 rows, which is right, so the case gives 2.
     * Four codes over six points quantize neighbours together and the search ranks by CODE distance (no exact
     * re-rank; ties go to the lower code, DEVIATION 5801), so the k-means split of {0, 1, 3} decides ties there:
     * checked as sets, the query 1.0's two nearest within rows {0, 1, 2} and the query 7.25's are {3, 4} (7 and 8
     * share a code or take the two nearest codes; 3 and 20 are farther under any four-code split) */
    const char *pq[5] = {"n_lists", "n_probes", "n_neighbors", "pq_dim", "pq_bits"};
    int64_t pint[5] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT,
                       MOJOLEARN_VALUE_INT};
    double pvals[5] = {1.0, 1.0, 2.0, 1.0, 2.0};
    nbr_new(MOJOLEARN_EST_IVFPQINDEX, 5, pq, pint, pvals, NULL, &family, &state);
    OK(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    OK(nbr_search(family, state, 2, dist, ids));
    CHECK(ids[0] != ids[1] && ids[0] >= 0 && ids[0] <= 2 && ids[1] >= 0 && ids[1] <= 2
              && ((ids[2] == 3 && ids[3] == 4) || (ids[2] == 4 && ids[3] == 3)),
          "IVFPQIndex search ids %d %d / %d %d (want two of {0, 1, 2} / {3, 4})", ids[0], ids[1], ids[2], ids[3]);
    int32_t codes[NBR_N];
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_IVFPQINDEX, state, "codes_", codes, (int64_t)sizeof codes, -1, &r,
                                     &c, &t));
    CHECK(r == NBR_N && c == 1, "IVFPQIndex codes_ %lld x %lld (expected 6 x pq_dim 1)", (long long)r, (long long)c);
    /* pq_dim 2 of one feature: pq_fit_plan's refusal (x_ann/neighbors_ann_run.mojo:101-102) */
    OK(mojolearn_member_free(family, state));
    pvals[3] = 2.0;
    nbr_new(MOJOLEARN_EST_IVFPQINDEX, 5, pq, pint, pvals, NULL, &family, &state);
    REFUSED(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0), "pq_dim 2 of 1 feature");
    EXPECT_TEXT("mojolearn IVFPQIndex: pq_dim must be in [1, 1], got 2");
    OK(mojolearn_member_free(family, state));
    /* CagraIndex(graph_degree=2, intermediate_graph_degree=4, n_neighbors=2): itopk 64 seeds every row of six */
    const char *ck[3] = {"graph_degree", "intermediate_graph_degree", "n_neighbors"};
    double cvals[3] = {2.0, 4.0, 2.0};
    nbr_new(MOJOLEARN_EST_CAGRAINDEX, 3, ck, iint, cvals, NULL, &family, &state);
    OK(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    OK(nbr_search(family, state, 2, dist, ids));
    CHECK(ids[0] == 1 && ids[1] == 0 && ids[2] == 3 && ids[3] == 4, "CagraIndex search ids %d %d / %d %d", ids[0],
          ids[1], ids[2], ids[3]);
    int64_t degree = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_CAGRAINDEX, state, "graph_degree_", &degree, 8, -1, &r, &c, &t));
    CHECK(degree == 2, "CagraIndex graph_degree_ %lld", (long long)degree);
    OK(mojolearn_member_free(family, state));
    /* IVFRaBitQIndex(n_lists=1, n_probes=1, n_neighbors=2): one-bit codes; the search's shape and candidate counts */
    nbr_new(MOJOLEARN_EST_IVFRABITQINDEX, 3, sq, iint, ones, NULL, &family, &state);
    OK(nbr_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    OK(nbr_search(family, state, 2, dist, ids));
    CHECK(ids[0] >= 0 && ids[0] < NBR_N && ids[1] >= 0 && ids[1] < NBR_N, "IVFRaBitQIndex search ids in range");
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_IVFRABITQINDEX, state, "n_candidates_", counts,
                                     (int64_t)sizeof counts, -1, &r, &c, &t));
    CHECK(counts[0] == NBR_N && counts[1] == NBR_N, "IVFRaBitQIndex n_candidates_ %d %d", counts[0], counts[1]);
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3nbr(void) {
    nbr_kneighbors_case();
    nbr_radius_case();
    nbr_radius_estimators_case();
    nbr_index_case();
}

#endif /* MOJOLEARN_SMOKE_P3NBR_H */

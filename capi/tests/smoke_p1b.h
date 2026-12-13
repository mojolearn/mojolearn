/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p1b.h: THE MULTI-GPU FUNCTIONS AND HOLDERS THROUGH C (lane P1b MULTI-GPU-REST, 2026-12-07). Included by
 * capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and called as
 * `smoke_p1b();` from main (WIRING of ~/mojolearn-evidence/briefs-20261207/p1b-RESULT.md).
 *
 * Every multi-GPU answer is the estimator's own one-device answer, so each check compares the parallel form with the
 * plain form on the same data, BIT FOR BIT (memcmp), on devices=(0,) (any column; the CPU library runs the shard
 * drivers on host workers, as the old CPU-only install's pool):
 *   fit_scaler(columns_per_shard=1)      a StandardScaler fitted by column blocks transforms as one fitted plainly
 *   transform_scaler                     the RESULT field "value" equals the plain transform
 *   fit_forest(trees_per_shard=2)        a 4-tree RandomForestRegressor joined from two tree ranges predicts as one
 *                                        fitted plainly (a tree is a pure function of its global ID)
 *   cross_val_score(cv=2)                LinearRegression on y = 2 x + 1: both folds score R^2 = 1 (to 1e-4)
 *   ParallelQueries.query(kneighbors)    the RESULT's distances and indices equal NearestNeighbors.kneighbors
 * and the cooperative drivers' CPU refusal (the old pool's words, core/parallel_plan_run.mojo plan_vendor_admit), or
 * on a GPU library their success: fit_boosting, ParallelForestPredictor.predict.
 */
#ifndef MOJOLEARN_SMOKE_P1B_H
#define MOJOLEARN_SMOKE_P1B_H

#define P1BN 6
#define P1BD 3
static const float P1B_X[P1BN * P1BD] = {0.5f, 1.0f, -2.0f, 1.5f, 0.0f, 3.0f, -1.0f, 2.5f, 0.25f,
                                         2.0f, -0.5f, 1.0f, 3.5f, 1.25f, -1.5f, -2.5f, 0.75f, 2.0f};
static const float P1B_Y[P1BN] = {1.0f, 2.0f, 0.5f, 3.0f, 2.5f, -1.0f};
static const double P1B_DEVICES[1] = {0.0};

/* lane smoke-rest (smoke 17b5d89640, smoke_p1b.h:135): fit_boosting's schema row says devices ["gpu"] (the trees audit,
   core/schema/functions/parallel_ensemble.json: no CPU kernel), so a CPU library refuses it by THE COLUMN RULE before
   the driver is reached (core/function_route.mojo `_column_refusal`, the words every GPU-only function gives on the CPU
   column, function_conformance_p1a.json). Was the driver's own CPU words, which no CPU library reaches now. %s: the
   column's mode word */
#define P1B_COOP_CPU_GBDT "NotImplementedError: mojolearn core: parallel_ensemble.fit_boosting has no kernel " \
    "on this library's column (cpu %s); it runs on a GPU column: load libmojolearn_core_<target>_identical (or _fast) " \
    "beside this library"
static const char *P1B_COOP_CPU_FOREST = "NotImplementedError: no CPU implementation of the cooperative multi-GPU "
    "driver forest_predict yet: its shards are device row tiles, chunks or ranges inside the GPU binding, which no "
    "host binding restates";

static int64_t p1b_fn(const char *name) {
    int64_t id = -1;
    OK(mojolearn_function_find(name, &id));
    return id;
}

/* an estimator made by name with up to four INT values */
static int64_t p1b_new(const char *name, int64_t n, const char **keys, const int64_t *values, int64_t *family) {
    int64_t kinds[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double numbers[4] = {0, 0, 0, 0};
    int64_t integers[4] = {0, 0, 0, 0};
    for (int64_t i = 0; i < n && i < 4; i++) {
        numbers[i] = (double)values[i];
        integers[i] = values[i];
    }
    int64_t state = 0;
    OK(mojolearn_estimator_new_named(name, n, keys, kinds, numbers, integers, NULL, NULL, family, &state));
    return state;
}

static void p1b_fit(int64_t family, int64_t state, const float *y) {
    /* y as the caller holds it (MOJOLEARN_CLASSES_GIVEN, ABI 14: Python's fit(X, y)); classes 0 means targets, which
       a classifier's labels are not (rt-classical) */
    OK(mojolearn_member_fit(family, state, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, y, y ? P1BN : 0, y ? 1 : 0,
                            MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, y ? MOJOLEARN_CLASSES_GIVEN : 0, 0, 0,
                            NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
}

/* a parallel function over (estimator, X[, y]) with devices=(0,) and one more INT keyword (NULL: none): rc */
static int64_t p1b_call(const char *function, int64_t state, const float *y, const char *int_key, int64_t int_value,
                        double *values, int64_t n_values, int64_t *result) {
    const char *keys[3] = {"estimator", "devices", int_key};
    int64_t kinds[3] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT};
    double numbers[3] = {0, 0, (double)int_value};
    int64_t integers[3] = {state, 1, int_value};
    const double *tuples[3] = {NULL, P1B_DEVICES, NULL};
    const char *akeys[2] = {"X", "y"};
    const void *arrays[2] = {P1B_X, y};
    int64_t ranks[2] = {2, 1};
    int64_t xshape[2] = {P1BN, P1BD};
    int64_t yshape[1] = {P1BN};
    const int64_t *shapes[2] = {xshape, yshape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
    return mojolearn_function_call(p1b_fn(function), int_key ? 3 : 2, keys, kinds, numbers, integers, NULL, tuples,
                                   NULL, y ? 2 : 1, akeys, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL,
                                   values, n_values, result);
}

static void p1b_scalers(void) {
    int64_t fa = 0, fb = 0;
    int64_t a = p1b_new("StandardScaler", 0, NULL, NULL, &fa);
    int64_t b = p1b_new("StandardScaler", 0, NULL, NULL, &fb);
    double handle[1] = {0};
    OK(p1b_call("parallel_preprocessing.fit_scaler", a, NULL, "columns_per_shard", 1, handle, 1, NULL));
    p1b_fit(fb, b, NULL);
    float ta[P1BN * P1BD], tb[P1BN * P1BD];
    OK(mojolearn_member_call(fa, a, MOJOLEARN_OP_TRANSFORM, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, MOJOLEARN_DTYPE_F32, ta, P1BN, P1BD, MOJOLEARN_DTYPE_F32, 0, NULL));
    OK(mojolearn_member_call(fb, b, MOJOLEARN_OP_TRANSFORM, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, MOJOLEARN_DTYPE_F32, tb, P1BN, P1BD, MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(memcmp(ta, tb, sizeof ta) == 0, "fit_scaler(columns_per_shard=1) transforms differently from a plain fit");
    int64_t result = 0;
    OK(p1b_call("parallel_preprocessing.transform_scaler", b, NULL, NULL, 0, NULL, 0, &result));
    float tc[P1BN * P1BD];
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_result_get(result, "value", tc, sizeof tc, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
    CHECK(rows == P1BN && cols == P1BD && memcmp(tc, tb, sizeof tb) == 0,
          "transform_scaler (%lld x %lld) differs from the plain transform", (long long)rows, (long long)cols);
    OK(mojolearn_result_free(result));
    OK(mojolearn_member_free(fa, a));
    OK(mojolearn_member_free(fb, b));
}

static void p1b_forest(void) {
    const char *keys[2] = {"n_estimators", "random_state"};
    int64_t values[2] = {4, 0};
    int64_t fa = 0, fb = 0;
    int64_t a = p1b_new("RandomForestRegressor", 2, keys, values, &fa);
    int64_t b = p1b_new("RandomForestRegressor", 2, keys, values, &fb);
    double handle[1] = {0};
    OK(p1b_call("parallel_ensemble.fit_forest", a, P1B_Y, "trees_per_shard", 2, handle, 1, NULL));
    p1b_fit(fb, b, P1B_Y);
    float pa[P1BN], pb[P1BN];
    OK(mojolearn_member_call(fa, a, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                             MOJOLEARN_DTYPE_F32, pa, P1BN, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    OK(mojolearn_member_call(fb, b, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                             MOJOLEARN_DTYPE_F32, pb, P1BN, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(memcmp(pa, pb, sizeof pa) == 0, "fit_forest(trees_per_shard=2) predicts differently from a plain 4-tree fit");
    OK(mojolearn_member_free(fa, a));
    OK(mojolearn_member_free(fb, b));
}

static void p1b_cooperative(int64_t on_cpu) {
    int64_t fam = 0;
    int64_t gb = p1b_new("GradientBoostingRegressor", 0, NULL, NULL, &fam);
    double handle[1] = {0};
    if (on_cpu) {
        int64_t mode = -1;
        OK(mojolearn_core_column(NULL, NULL, &mode));
        char want_gbdt[512];
        snprintf(want_gbdt, sizeof want_gbdt, P1B_COOP_CPU_GBDT,
                 mode == MOJOLEARN_MODE_FAST ? "fast" : "identical");
        REFUSED(p1b_call("parallel_ensemble.fit_boosting", gb, P1B_Y, NULL, 0, handle, 1, NULL),
                "fit_boosting on the CPU column");
        EXPECT_TEXT(want_gbdt);
    } else {
        OK(p1b_call("parallel_ensemble.fit_boosting", gb, P1B_Y, NULL, 0, handle, 1, NULL));
    }
    OK(mojolearn_member_free(fam, gb));
    /* the pooled forest predictor: constructed on any column (the old constructor allowed the CPU case), its
       predict cooperative */
    const char *fkeys[3] = {"n_estimators", "random_state", "inference_engine"};
    int64_t fkinds[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double fnum[3] = {4, 0, 0};
    int64_t fint[3] = {4, 0, 0};
    const char *ftexts[3] = {NULL, NULL, "parallel_groves"};
    int64_t ff = 0, forest = 0;
    OK(mojolearn_estimator_new_named("RandomForestRegressor", 3, fkeys, fkinds, fnum, fint, ftexts, NULL, &ff,
                                     &forest));
    p1b_fit(ff, forest, P1B_Y);
    const char *pkeys[2] = {"estimator", "devices"};
    int64_t pkinds[2] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_NUMBERS};
    double pnum[2] = {0, 0};
    int64_t pint[2] = {forest, 1};
    const double *ptup[2] = {NULL, P1B_DEVICES};
    int64_t pf = 0, pool = 0;
    OK(mojolearn_estimator_new_with_handles("ParallelForestPredictor", 2, pkeys, pkinds, pnum, pint, NULL, ptup, NULL,
                                            &pf, &pool));
    float pa[P1BN], pb[P1BN];
    if (on_cpu) {
        REFUSED(mojolearn_member_call(pf, pool, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                      0, NULL, 0, MOJOLEARN_DTYPE_F32, pa, P1BN, 1, MOJOLEARN_DTYPE_F32, 0, NULL),
                "ParallelForestPredictor.predict on the CPU column");
        EXPECT_TEXT(P1B_COOP_CPU_FOREST);
    } else {
        OK(mojolearn_member_call(pf, pool, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                 NULL, 0, MOJOLEARN_DTYPE_F32, pa, P1BN, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
        OK(mojolearn_member_call(ff, forest, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                 NULL, 0, MOJOLEARN_DTYPE_F32, pb, P1BN, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
        CHECK(memcmp(pa, pb, sizeof pa) == 0, "ParallelForestPredictor.predict differs from the forest's own predict");
    }
    OK(mojolearn_member_free(pf, pool));
    OK(mojolearn_member_free(ff, forest));
}

static void p1b_cross_val_score(void) {
    static const float X[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    static const float Y[8] = {1, 3, 5, 7, 9, 11, 13, 15};
    int64_t fam = 0;
    int64_t lr = p1b_new("LinearRegression", 0, NULL, NULL, &fam);
    const char *keys[3] = {"estimator", "devices", "cv"};
    int64_t kinds[3] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT};
    double numbers[3] = {0, 0, 2};
    int64_t integers[3] = {lr, 1, 2};
    const double *tuples[3] = {NULL, P1B_DEVICES, NULL};
    const char *akeys[2] = {"X", "y"};
    const void *arrays[2] = {X, Y};
    int64_t ranks[2] = {2, 1};
    int64_t xshape[2] = {8, 1};
    int64_t yshape[1] = {8};
    const int64_t *shapes[2] = {xshape, yshape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
    int64_t result = 0;
    OK(mojolearn_function_call(p1b_fn("parallel_model_selection.cross_val_score"), 3, keys, kinds, numbers, integers,
                               NULL, tuples, NULL, 2, akeys, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL,
                               NULL, 0, &result));
    double scores[2] = {-9, -9};
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_result_get(result, "scores", scores, sizeof scores, MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype));
    CHECK(rows == 2 && fabs(scores[0] - 1.0) <= 1e-4 && fabs(scores[1] - 1.0) <= 1e-4,
          "cross_val_score(LinearRegression, cv=2) on a line: %lld scores [%g, %g], want [1, 1]", (long long)rows,
          scores[0], scores[1]);
    OK(mojolearn_result_free(result));
    OK(mojolearn_member_free(fam, lr));
}

static void p1b_queries(void) {
    const char *keys[1] = {"n_neighbors"};
    int64_t values[1] = {2};
    int64_t fn = 0;
    int64_t nn = p1b_new("NearestNeighbors", 1, keys, values, &fn);
    p1b_fit(fn, nn, NULL);
    /* the estimator's own kneighbors */
    float d0[P1BN * 2];
    int64_t i0[P1BN * 2];
    void *dsts[2] = {d0, i0};
    int64_t dranks[2] = {2, 2};
    int64_t dshape[2] = {P1BN, 2};
    const int64_t *dshapes[2] = {dshape, dshape};
    int64_t ddtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_I64};
    OK(mojolearn_member_call_named(fn, nn, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                   NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   NULL, 2, dsts, dranks, dshapes, ddtypes, 1 + 1, NULL, NULL));
    /* the holder over two units (the CPU library: two host workers; a GPU library needs two devices: one here) */
    const char *hkeys[3] = {"estimator", "devices", "rows_per_shard"};
    int64_t hkinds[3] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT};
    double hnum[3] = {0, 0, 2};
    int64_t hint[3] = {nn, 1, 2};
    const double *htup[3] = {NULL, P1B_DEVICES, NULL};
    int64_t hf = 0, holder = 0;
    OK(mojolearn_estimator_new_with_handles("ParallelQueries", 3, hkeys, hkinds, hnum, hint, NULL, htup, NULL, &hf,
                                            &holder));
    const char *qkeys[1] = {"method"};
    int64_t qkinds[1] = {MOJOLEARN_VALUE_TEXT};
    double qnum[1] = {0};
    int64_t qint[1] = {0};
    const char *qtexts[1] = {"kneighbors"};
    int64_t result = 0;
    OK(mojolearn_member_call_named(hf, holder, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                   0, NULL, 0, 0, 1, qkeys, qkinds, qnum, qint, qtexts, NULL, NULL, 0, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, 1 + 1, NULL, &result));
    float d1[P1BN * 2];
    int64_t i1[P1BN * 2];
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_result_get(result, "distances", d1, sizeof d1, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
    OK(mojolearn_result_get(result, "indices", i1, sizeof i1, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype));
    CHECK(memcmp(d0, d1, sizeof d0) == 0 && memcmp(i0, i1, sizeof i0) == 0,
          "ParallelQueries.query(method='kneighbors') differs from NearestNeighbors.kneighbors");
    OK(mojolearn_result_free(result));
    /* lane p1b2: the same query again reuses each device's twin of the fit (THE TWIN CACHE): the same answer */
    OK(mojolearn_member_call_named(hf, holder, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                   0, NULL, 0, 0, 1, qkeys, qkinds, qnum, qint, qtexts, NULL, NULL, 0, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, 1 + 1, NULL, &result));
    OK(mojolearn_result_get(result, "distances", d1, sizeof d1, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
    OK(mojolearn_result_get(result, "indices", i1, sizeof i1, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype));
    CHECK(memcmp(d0, d1, sizeof d0) == 0 && memcmp(i0, i1, sizeof i0) == 0,
          "a second ParallelQueries.query (the cached twins) differs from NearestNeighbors.kneighbors");
    OK(mojolearn_result_free(result));
    OK(mojolearn_member_free(hf, holder));
    OK(mojolearn_member_free(fn, nn));
}

/* lane p1b2: ReferenceShardedNeighbors' reference blocks (3 blocks of 2 fitted rows, query blocks of 4 rows): its
   predict and kneighbors equal the KNeighborsClassifier's own (the blocks' candidates merged, the estimator's vote) */
static void p1b_reference(void) {
    static const float YC[P1BN] = {0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f};
    const char *keys[2] = {"n_neighbors", "algorithm"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double num[2] = {2, 0};
    int64_t ints[2] = {2, 0};
    const char *texts[2] = {NULL, "brute"};
    int64_t fk = 0, knn = 0;
    OK(mojolearn_estimator_new_named("KNeighborsClassifier", 2, keys, kinds, num, ints, texts, NULL, &fk, &knn));
    p1b_fit(fk, knn, YC);
    const char *hkeys[4] = {"estimator", "devices", "reference_rows_per_shard", "query_rows_per_shard"};
    int64_t hkinds[4] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double hnum[4] = {0, 0, 2, 4};
    int64_t hint[4] = {knn, 1, 2, 4};
    const double *htup[4] = {NULL, P1B_DEVICES, NULL, NULL};
    int64_t hf = 0, holder = 0;
    OK(mojolearn_estimator_new_with_handles("ReferenceShardedNeighbors", 4, hkeys, hkinds, hnum, hint, NULL, htup, NULL,
                                            &hf, &holder));
    float p0[P1BN], p1[P1BN];
    OK(mojolearn_member_call(fk, knn, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                             MOJOLEARN_DTYPE_F32, p0, P1BN, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    OK(mojolearn_member_call(hf, holder, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, p1, P1BN, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(memcmp(p0, p1, sizeof p0) == 0, "ReferenceShardedNeighbors.predict differs from KNeighborsClassifier.predict");
    float d0[P1BN * 2], d1[P1BN * 2];
    int64_t i0[P1BN * 2], i1[P1BN * 2];
    int64_t dranks[2] = {2, 2};
    int64_t dshape[2] = {P1BN, 2};
    const int64_t *dshapes[2] = {dshape, dshape};
    int64_t ddtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_I64};
    void *dsts0[2] = {d0, i0};
    void *dsts1[2] = {d1, i1};
    OK(mojolearn_member_call_named(fk, knn, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                   NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   NULL, 2, dsts0, dranks, dshapes, ddtypes, 1 + 1, NULL, NULL));
    OK(mojolearn_member_call_named(hf, holder, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                   0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   NULL, 2, dsts1, dranks, dshapes, ddtypes, 1 + 1, NULL, NULL));
    CHECK(memcmp(d0, d1, sizeof d0) == 0 && memcmp(i0, i1, sizeof i0) == 0,
          "ReferenceShardedNeighbors.kneighbors differs from KNeighborsClassifier.kneighbors");
    OK(mojolearn_member_free(hf, holder));
    OK(mojolearn_member_free(fk, knn));
}

/* lane p1b2: radius_neighbors through ParallelQueries (blocks of 2 query rows, joined) equals the estimator's own CSR */
static void p1b_radius(void) {
    const char *keys[1] = {"radius"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
    double num[1] = {3.0};
    int64_t ints[1] = {0};
    int64_t fr = 0, rn = 0;
    OK(mojolearn_estimator_new_named("RadiusNeighbors", 1, keys, kinds, num, ints, NULL, NULL, &fr, &rn));
    p1b_fit(fr, rn, NULL);
    int64_t r0 = 0, r1 = 0;
    OK(mojolearn_member_call_named(fr, rn, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                   NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   NULL, 0, NULL, NULL, NULL, NULL, 8 + 1, NULL, &r0));
    const char *hkeys[3] = {"estimator", "devices", "rows_per_shard"};
    int64_t hkinds[3] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT};
    double hnum[3] = {0, 0, 2};
    int64_t hint[3] = {rn, 1, 2};
    const double *htup[3] = {NULL, P1B_DEVICES, NULL};
    int64_t hf = 0, holder = 0;
    OK(mojolearn_estimator_new_with_handles("ParallelQueries", 3, hkeys, hkinds, hnum, hint, NULL, htup, NULL, &hf,
                                            &holder));
    const char *qkeys[1] = {"method"};
    int64_t qkinds[1] = {MOJOLEARN_VALUE_TEXT};
    double qnum[1] = {0};
    int64_t qint[1] = {0};
    const char *qtexts[1] = {"radius_neighbors"};
    OK(mojolearn_member_call_named(hf, holder, MOJOLEARN_OP_PREDICT, P1B_X, P1BN, P1BD, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                   0, NULL, 0, 0, 1, qkeys, qkinds, qnum, qint, qtexts, NULL, NULL, 0, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, 1 + 1, NULL, &r1));
    int32_t p0[P1BN + 1], p1[P1BN + 1];
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_result_get(r0, "indptr", p0, sizeof p0, MOJOLEARN_DTYPE_I32, &rows, &cols, &dtype));
    OK(mojolearn_result_get(r1, "indptr", p1, sizeof p1, MOJOLEARN_DTYPE_I32, &rows, &cols, &dtype));
    CHECK(memcmp(p0, p1, sizeof p0) == 0, "ParallelQueries radius_neighbors' row starts differ from the estimator's");
    int64_t e0[P1BN * P1BN], e1[P1BN * P1BN];
    int64_t n0 = 0, n1 = 0;
    OK(mojolearn_result_get(r0, "indices", e0, sizeof e0, MOJOLEARN_DTYPE_I64, &n0, &cols, &dtype));
    OK(mojolearn_result_get(r1, "indices", e1, sizeof e1, MOJOLEARN_DTYPE_I64, &n1, &cols, &dtype));
    CHECK(p0[P1BN] <= P1BN * P1BN && memcmp(e0, e1, sizeof(int64_t) * (size_t)p0[P1BN]) == 0,
          "ParallelQueries radius_neighbors' indices differ from the estimator's");
    OK(mojolearn_result_free(r0));
    OK(mojolearn_result_free(r1));
    OK(mojolearn_member_free(hf, holder));
    OK(mojolearn_member_free(fr, rn));
}

/* lane p1b2: fit_gaussian_process_classifier over three classes (class ranges, joined) equals a plain fit (digest) */
static void p1b_gpc(void) {
    static const float Y3[P1BN] = {0.0f, 1.0f, 2.0f, 0.0f, 1.0f, 2.0f};
    int64_t fa = 0, fb = 0;
    int64_t a = p1b_new("GaussianProcessClassifier", 0, NULL, NULL, &fa);
    int64_t b = p1b_new("GaussianProcessClassifier", 0, NULL, NULL, &fb);
    double handle[1] = {0};
    OK(p1b_call("parallel_gaussian_process.fit_gaussian_process_classifier", a, Y3, NULL, 0, handle, 1, NULL));
    p1b_fit(fb, b, Y3);
    char ha[80], hb[80];
    int64_t la = 0, lb = 0;
    OK(mojolearn_member_digest(fa, a, ha, sizeof ha, &la));
    OK(mojolearn_member_digest(fb, b, hb, sizeof hb, &lb));
    CHECK(la == lb && memcmp(ha, hb, (size_t)la) == 0,
          "fit_gaussian_process_classifier (class ranges) differs from a plain fit: %s vs %s", ha, hb);
    OK(mojolearn_member_free(fa, a));
    OK(mojolearn_member_free(fb, b));
}

/* lane p1b2: cross_val_score with scoring='r2' (misc-a's fold scoring per fold) on a line: both folds 1 */
static void p1b_cv_scoring(void) {
    static const float X[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    static const float Y[8] = {1, 3, 5, 7, 9, 11, 13, 15};
    int64_t fam = 0;
    int64_t lr = p1b_new("LinearRegression", 0, NULL, NULL, &fam);
    const char *keys[4] = {"estimator", "devices", "cv", "scoring"};
    int64_t kinds[4] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double numbers[4] = {0, 0, 2, 0};
    int64_t integers[4] = {lr, 1, 2, 0};
    const char *texts[4] = {NULL, NULL, NULL, "r2"};
    const double *tuples[4] = {NULL, P1B_DEVICES, NULL, NULL};
    const char *akeys[2] = {"X", "y"};
    const void *arrays[2] = {X, Y};
    int64_t ranks[2] = {2, 1};
    int64_t xshape[2] = {8, 1};
    int64_t yshape[1] = {8};
    const int64_t *shapes[2] = {xshape, yshape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
    int64_t result = 0;
    OK(mojolearn_function_call(p1b_fn("parallel_model_selection.cross_val_score"), 4, keys, kinds, numbers, integers,
                               texts, tuples, NULL, 2, akeys, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL,
                               NULL, 0, &result));
    double scores[2] = {-9, -9};
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_result_get(result, "scores", scores, sizeof scores, MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype));
    CHECK(rows == 2 && fabs(scores[0] - 1.0) <= 1e-4 && fabs(scores[1] - 1.0) <= 1e-4,
          "cross_val_score(LinearRegression, cv=2, scoring='r2') on a line: %lld scores [%g, %g], want [1, 1]",
          (long long)rows, scores[0], scores[1]);
    OK(mojolearn_result_free(result));
    OK(mojolearn_member_free(fam, lr));
}

static void smoke_p1b(void) {
    int64_t device = -1;
    OK(mojolearn_core_column(&device, NULL, NULL));
    p1b_scalers();
    p1b_forest();
    p1b_cooperative(device == MOJOLEARN_DEVICE_CPU);
    p1b_cross_val_score();
    p1b_queries();
    p1b_reference();
    p1b_radius();
    p1b_gpc();
    p1b_cv_scoring();
    printf("capi_smoke: p1b ok (the multi-GPU functions and holders, devices=(0,))\n");
}

#endif

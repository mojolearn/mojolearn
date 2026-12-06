/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3hdb.h: HDBSCAN THROUGH C (lane M-HDB, pass 3 wave 1, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 2.1,
 * 2.3 and the HDBX row: the estimator, its fitted attributes, and the module functions approximate_predict,
 * membership_vector and all_points_membership_vectors as its query methods). Included by capi/tests/capi_smoke.c
 * AFTER its macros (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and conformance.h, called as `smoke_p3hdb();` (the
 * wiring lane adds the include, the part name `p3hdb` and the call). Every state is made with the library's default
 * device, so the smoke linked against a GPU library runs every case on that GPU (and its query snapshots).
 *
 * The fixture is the conformance fixture (12 rows x 3: two groups of six around 0 and 10). Expectations are
 * properties, no stored numbers: HDBSCAN(min_cluster_size=4, min_samples=3, prediction_data=True) finds exactly the
 * two groups (a group of six cannot hold two clusters of at least four, and the root is not selectable without
 * allow_single_cluster), labels_ / fit_predict agree, probabilities in [0, 1], approximate_predict of the training
 * rows returns their own labels, every membership row (membership_vector of the training rows, and
 * all_points_membership_vectors with a batch of 5, which the result does not depend on) lies in [0, 1] and sums to at
 * most 1. Two fits of one library give the same bytes
 * of labels_, core_distances_ and probabilities_ (the bits rule within a column). Refusal texts are the Python door's
 * (file:line at each case).
 */
#ifndef MOJOLEARN_SMOKE_P3HDB_H
#define MOJOLEARN_SMOKE_P3HDB_H

#define P3HDB_ROWS MOJOLEARN_CONFORMANCE_ROWS
#define P3HDB_COLS MOJOLEARN_CONFORMANCE_COLS

/* HDBSCAN(min_cluster_size=4, min_samples=3, prediction_data=<pd>, cluster_selection_method=<method>) */
static int64_t p3hdb_new(int pd, const char *method, int64_t *family, int64_t *state) {
    const char *keys[4] = {"min_cluster_size", "min_samples", "prediction_data", "cluster_selection_method"};
    int64_t kinds[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_TEXT};
    double numbers[4] = {4, 3, pd ? 1.0 : 0.0, 0};
    const char *texts[4] = {NULL, NULL, NULL, method};
    return mojolearn_estimator_new_named("HDBSCAN", 4, keys, kinds, numbers, NULL, texts, NULL, family, state);
}

static int64_t p3hdb_fit(int64_t family, int64_t state, const float *x, int32_t *labels) {
    return mojolearn_member_fit(family, state, x, P3HDB_ROWS, P3HDB_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                                labels ? MOJOLEARN_OP_PREDICT : 0, labels, labels ? P3HDB_ROWS : 0, labels ? 1 : 0,
                                MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* a rank-1 attribute of `n` elements of `dtype` (4-byte), copied as stored */
static void p3hdb_vector(int64_t state, const char *attribute, void *dst, int64_t dtype) {
    int64_t rows = 0, cols = 0, got = -1;
    OK(mojolearn_estimator_attribute("HDBSCAN", state, attribute, NULL, 0, -1, &rows, &cols, &got));
    CHECK(rows * cols == P3HDB_ROWS && got == dtype, "HDBSCAN.%s: %lld x %lld of dtype %lld", attribute,
          (long long)rows, (long long)cols, (long long)got);
    OK(mojolearn_estimator_attribute("HDBSCAN", state, attribute, dst, P3HDB_ROWS * 4, -1, &rows, &cols, &got));
}

static int64_t p3hdb_scalar(int64_t state, const char *attribute) {
    int64_t v = -1, rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_estimator_attribute("HDBSCAN", state, attribute, &v, sizeof v, MOJOLEARN_DTYPE_I64, &rows, &cols,
                                     &dtype));
    return v;
}

/* the query word a call passes as its flags (mojolearn_estimator_method's *query + 1; 0 none) */
static int64_t p3hdb_flags(const char *method) {
    int64_t query = -1;
    OK(mojolearn_estimator_method("HDBSCAN", method, 0, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &query));
    return query >= 0 ? query + 1 : 0;
}

/* approximate_predict(points) with its two outputs; `device` NULL: the keyword not given */
static int64_t p3hdb_approximate(int64_t state, const float *x, int64_t rows, int32_t *labels, float *probabilities,
                                 const char *device) {
    const char *keys[1] = {"device"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
    double numbers[1] = {0};
    const char *texts[1] = {device};
    void *dsts[2] = {labels, probabilities};
    int64_t ranks[2] = {1, 1};
    int64_t shape0[1] = {rows}, shape1[1] = {rows};
    const int64_t *shapes[2] = {shape0, shape1};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_I32, MOJOLEARN_DTYPE_F32};
    return mojolearn_member_call_named(MOJOLEARN_FAMILY_HDBSCAN, state, MOJOLEARN_OP_PREDICT, x, rows, P3HDB_COLS,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                       MOJOLEARN_DTYPE_F32, device ? 1 : 0, device ? keys : NULL,
                                       device ? kinds : NULL, device ? numbers : NULL, NULL, device ? texts : NULL,
                                       NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 2, dsts, ranks, shapes, dtypes,
                                       p3hdb_flags("approximate_predict"), NULL, NULL);
}

/* membership_vector(points, batch_size) or all_points_membership_vectors(batch_size) (x NULL) into dst rows x k */
static int64_t p3hdb_membership(int64_t state, const float *x, int64_t rows, int64_t k, float *dst, int64_t batch) {
    const char *method = x ? "membership_vector" : "all_points_membership_vectors";
    const char *keys[1] = {"batch_size"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {(double)batch};
    void *dsts[1] = {dst};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {rows, k};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    return mojolearn_member_call_named(MOJOLEARN_FAMILY_HDBSCAN, state, MOJOLEARN_OP_TRANSFORM, x, x ? rows : 0,
                                       x ? P3HDB_COLS : 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                       0, MOJOLEARN_DTYPE_F32, 1, keys, kinds, numbers, NULL, NULL, NULL, NULL, 0,
                                       NULL, NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes, dtypes,
                                       p3hdb_flags(method), NULL, NULL);
}

/* every value in [0, 1] and every row's sum at most 1 (a membership row: soft_clustering's normalized, scaled form) */
static void p3hdb_rows_unit(const char *what, const float *v, int64_t rows, int64_t k) {
    for (int64_t i = 0; i < rows; i++) {
        double sum = 0.0;
        for (int64_t j = 0; j < k; j++) {
            float e = v[i * k + j];
            CHECK(isfinite(e) && e >= 0.0f && e <= 1.0f, "%s[%lld, %lld] = %g", what, (long long)i, (long long)j,
                  (double)e);
            sum += e;
        }
        CHECK(sum <= 1.0 + 1e-5, "%s row %lld sums to %g", what, (long long)i, sum);
    }
}

static void smoke_p3hdb(void) {
    const float *fx = MOJOLEARN_CONFORMANCE_X;
    int64_t family = -1, state = 0;
    int32_t fitted[P3HDB_ROWS], labels[P3HDB_ROWS];
    float core[P3HDB_ROWS], probs[P3HDB_ROWS];

    /* construct by name (non-default values), fit_predict, every attribute */
    OK(p3hdb_new(1, "leaf", &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_HDBSCAN, "HDBSCAN's family %lld", (long long)family);
    if (state == 0) return;
    OK(p3hdb_fit(family, state, fx, fitted));
    p3hdb_vector(state, "labels_", labels, MOJOLEARN_DTYPE_I32);
    p3hdb_vector(state, "core_distances_", core, MOJOLEARN_DTYPE_F32);
    p3hdb_vector(state, "probabilities_", probs, MOJOLEARN_DTYPE_F32);
    int64_t k = p3hdb_scalar(state, "n_clusters_");
    CHECK(k == 2, "HDBSCAN found %lld clusters in the two groups (want 2)", (long long)k);
    CHECK(p3hdb_scalar(state, "n_features_in_") == P3HDB_COLS, "HDBSCAN.n_features_in_");
    int64_t outliers = p3hdb_scalar(state, "n_outliers_");
    int64_t noise = 0;
    for (int i = 0; i < P3HDB_ROWS; i++) {
        CHECK(fitted[i] == labels[i], "fit_predict[%d] = %d, labels_[%d] = %d", i, fitted[i], i, labels[i]);
        CHECK(isfinite(core[i]) && core[i] >= 0.0f, "core_distances_[%d] = %g", i, (double)core[i]);
        CHECK(isfinite(probs[i]) && probs[i] >= 0.0f && probs[i] <= 1.0f, "probabilities_[%d] = %g", i,
              (double)probs[i]);
        if (labels[i] < 0) noise++;
    }
    CHECK(outliers == noise, "n_outliers_ %lld, labels_ holds %lld noise points", (long long)outliers,
          (long long)noise);
    CHECK(labels[0] >= 0 && labels[6] >= 0 && labels[0] != labels[6], "the two groups split (%d, %d)", labels[0],
          labels[6]);
    for (int i = 1; i < 6; i++) {
        CHECK(labels[i] == labels[0] && labels[6 + i] == labels[6], "group label of rows %d / %d", i, 6 + i);
    }
    CHECK(p3hdb_scalar(state, "n_boruvka_rounds_") >= 1, "HDBSCAN.n_boruvka_rounds_");
    CHECK(p3hdb_scalar(state, "n_condensed_clusters_") >= k, "HDBSCAN.n_condensed_clusters_");

    /* approximate_predict of the training rows: their own labels; probabilities in [0, 1] */
    int32_t predicted[P3HDB_ROWS];
    float strength[P3HDB_ROWS];
    OK(p3hdb_approximate(state, fx, P3HDB_ROWS, predicted, strength, NULL));
    for (int i = 0; i < P3HDB_ROWS; i++) {
        CHECK(predicted[i] == labels[i], "approximate_predict[%d] = %d, labels_ %d", i, predicted[i], labels[i]);
        CHECK(isfinite(strength[i]) && strength[i] >= 0.0f && strength[i] <= 1.0f, "approximate strength[%d] = %g",
              i, (double)strength[i]);
    }
    /* the keyword `device` naming this library's own side is served; a word that is no device is refused in
     * core/device_route.mojo `device_refusal`'s words (the door's device_unpack) */
    int64_t column = -1;
    OK(mojolearn_core_column(&column, NULL, NULL));
    OK(p3hdb_approximate(state, fx, P3HDB_ROWS, predicted, strength,
                         column == MOJOLEARN_DEVICE_CPU ? "cpu" : "gpu"));
    REFUSED(p3hdb_approximate(state, fx, P3HDB_ROWS, predicted, strength, "tpu"), "approximate_predict device='tpu'");
    EXPECT_TEXT("ValueError: device must be 'gpu', 'cpu' or None, got 'tpu'");

    /* membership_vector of the training rows and all_points_membership_vectors: unit rows, the same values */
    if (k == 2) {
        float soft[P3HDB_ROWS * 2], all[P3HDB_ROWS * 2];
        OK(p3hdb_membership(state, fx, P3HDB_ROWS, 2, soft, 4096));
        OK(p3hdb_membership(state, NULL, P3HDB_ROWS, 2, all, 5));
        p3hdb_rows_unit("membership_vector", soft, P3HDB_ROWS, 2);
        p3hdb_rows_unit("all_points_membership_vectors", all, P3HDB_ROWS, 2);
        /* batch_size 0: refused after the fitted checks (bindings/hdbscan_public_lifecycle_run.mojo:49) */
        REFUSED(p3hdb_membership(state, fx, P3HDB_ROWS, 2, soft, 0), "membership_vector batch_size=0");
        EXPECT_TEXT("mojolearn membership_vector: batch_size must be > 0, got 0");
    }
    /* points of another width (bindings/hdbscan_public_lifecycle_run.mojo:65) */
    {
        float two[P3HDB_ROWS * 2] = {0};
        void *dsts[2] = {predicted, strength};
        int64_t ranks[2] = {1, 1};
        int64_t s0[1] = {P3HDB_ROWS}, s1[1] = {P3HDB_ROWS};
        const int64_t *shapes[2] = {s0, s1};
        int64_t dtypes[2] = {MOJOLEARN_DTYPE_I32, MOJOLEARN_DTYPE_F32};
        REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, two, P3HDB_ROWS, 2,
                                            MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                            MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL,
                                            NULL, NULL, NULL, NULL, 2, dsts, ranks, shapes, dtypes, 0, NULL, NULL),
                "approximate_predict of 2-column points after a 3-column fit");
        EXPECT_TEXT("mojolearn approximate_predict: points_to_predict has 2 features, the clusterer was fit on 3");
    }

    /* two fits of one column: the same bytes of every fitted array */
    {
        int64_t f2 = -1, s2 = 0;
        int32_t labels2[P3HDB_ROWS];
        float core2[P3HDB_ROWS], probs2[P3HDB_ROWS];
        OK(p3hdb_new(1, "leaf", &f2, &s2));
        if (s2) {
            OK(p3hdb_fit(f2, s2, fx, NULL));
            p3hdb_vector(s2, "labels_", labels2, MOJOLEARN_DTYPE_I32);
            p3hdb_vector(s2, "core_distances_", core2, MOJOLEARN_DTYPE_F32);
            p3hdb_vector(s2, "probabilities_", probs2, MOJOLEARN_DTYPE_F32);
            CHECK(memcmp(labels, labels2, sizeof labels) == 0 && memcmp(core, core2, sizeof core) == 0
                      && memcmp(probs, probs2, sizeof probs) == 0,
                  "two HDBSCAN fits of one column differ");
            OK(mojolearn_member_free(f2, s2));
        }
    }
    OK(mojolearn_member_free(family, state));

    /* a fit without prediction_data: the queries are refused in cuML's words
     * (bindings/hdbscan_public_lifecycle_pyapi_unpack.mojo:283) */
    OK(p3hdb_new(0, "eom", &family, &state));
    if (state) {
        OK(p3hdb_fit(family, state, fx, NULL));
        REFUSED(p3hdb_approximate(state, fx, P3HDB_ROWS, predicted, strength, NULL),
                "approximate_predict without prediction data");
        EXPECT_TEXT("mojolearn approximate_predict: Prediction data not yet generated. Fit with "
                    "HDBSCAN(prediction_data=True); cuML refuses the same call the same way (hdbscan.pyx:1104-1108)");
        OK(mojolearn_member_free(family, state));
    }
    /* an unfitted state (bindings/hdbscan_public_lifecycle_pyapi_unpack.mojo:280) */
    OK(p3hdb_new(1, "eom", &family, &state));
    if (state) {
        REFUSED(p3hdb_approximate(state, fx, P3HDB_ROWS, predicted, strength, NULL), "approximate_predict unfitted");
        EXPECT_TEXT("mojolearn approximate_predict: this HDBSCAN instance is not fitted yet; call fit first");
        OK(mojolearn_member_free(family, state));
    }
    /* a parameter refusal at fit, the schema's text (bindings/hdbscan_fit_boundary_unpack.mojo:168-169) */
    OK(p3hdb_new(1, "bogus", &family, &state));
    if (state) {
        REFUSED(p3hdb_fit(family, state, fx, NULL), "HDBSCAN(cluster_selection_method='bogus').fit");
        EXPECT_TEXT("mojolearn HDBSCAN: cluster_selection_method must be 'eom' or 'leaf', got 'bogus'");
        OK(mojolearn_member_free(family, state));
    }
    /* fewer than two rows, before the parameters (bindings/hdbscan_public_lifecycle_run.mojo:83; the Python door's
     * order: the rows, then the settings) */
    OK(p3hdb_new(1, "bogus", &family, &state));
    if (state) {
        REFUSED(mojolearn_member_fit(family, state, fx, 1, P3HDB_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                     MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0,
                                     NULL, NULL, NULL, NULL, NULL, NULL),
                "HDBSCAN fit of one row");
        EXPECT_TEXT("Found array with 1 sample(s) (shape=(1, 3)) while a minimum of 2 is required.");
        OK(mojolearn_member_free(family, state));
    }
}

#endif /* MOJOLEARN_SMOKE_P3HDB_H */

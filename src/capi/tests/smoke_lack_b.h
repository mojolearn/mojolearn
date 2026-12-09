/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_lack_b.h: WHAT LANE LACK-B ADDED TO SERVED ESTIMATORS, FROM PLAIN C (lane lack-b, 2026-12-07). Included by
 * capi_smoke.c (part `lack_b`, wired by the WIRE lane); uses its CHECK / OK / last_error.
 *
 * Lane csmoke2-a (2026-12-09): the names checks (one_to_one for StandardScaler and Binarizer, spline, isotonic, kpca)
 * and tree_score moved to member_cases_csmoke_a.json (lack_b_*; C recoverable at 830ccb6d3b). What stays here:
 *   nc_log       NearestCentroid on two separated groups: predict_log_proba's query word in the method table (a
 *                schema description entry, KEPT), and predict_log_proba = the log of predict_proba
 *                (_neighbors_nearest_centroid.py:172-186: the log-softmax of the decision), float32 tolerance (WAITING,
 *                FORM NEEDED: an element-wise function relation between two outputs).
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_LACK_B_H
#define MOJOLEARN_SMOKE_LACK_B_H

#include <math.h>
#include <string.h>

static void lackb_nc_log(void) {
#ifdef MOJOLEARN_EST_NEARESTCENTROID
    static const float x[16] = {0, 0, 1, 0, 0, 1, 1, 1, 10, 10, 11, 10, 10, 11, 11, 11};
    static const int32_t y[8] = {0, 0, 0, 0, 1, 1, 1, 1};
    static const float q[6] = {0.5f, 0.5f, 10.5f, 10.5f, 5.0f, 6.0f};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_NEARESTCENTROID, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    /* y as the caller holds it (MOJOLEARN_CLASSES_GIVEN, ABI 14: routed by the fit's schema, Python's fit(X, y)) */
    OK(mojolearn_member_fit(family, state, x, 8, 2, MOJOLEARN_DTYPE_F32, y, 8, 1, MOJOLEARN_DTYPE_I32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_GIVEN, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL,
                            NULL, NULL));
    float proba[6], logp[6];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, q, 3, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, proba, 3, 2, MOJOLEARN_DTYPE_F32, 0, NULL));
    int64_t query = -1;
    OK(mojolearn_estimator_method(MOJOLEARN_EST_NEARESTCENTROID, "predict_log_proba", 0, NULL, 0, NULL, NULL, NULL,
                                  NULL, NULL, NULL, NULL, &query));
    CHECK(query == 104, "NearestCentroid.predict_log_proba's query %lld, want 104 (NC_PROBA_LOG)", (long long)query);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, q, 3, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, logp, 3, 2, MOJOLEARN_DTYPE_F32, query + 1, NULL));
    for (int i = 0; i < 6; i++)
        CHECK(proba[i] <= 0.0f || fabsf(logp[i] - logf(proba[i])) <= 1e-4f * (1.0f + fabsf(logp[i])),
              "NearestCentroid.predict_log_proba[%d] %g, log(predict_proba) %g", i, (double)logp[i],
              (double)logf(proba[i]));
    OK(mojolearn_member_free(family, state));
#endif
}

static void smoke_lack_b(void) {
    lackb_nc_log();
}

#endif

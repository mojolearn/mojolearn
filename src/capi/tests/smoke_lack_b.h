/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_lack_b.h: WHAT LANE LACK-B ADDED TO SERVED ESTIMATORS, FROM PLAIN C (lane lack-b, 2026-12-07). Included by
 * capi_smoke.c (part `lack_b`, wired by the WIRE lane); uses its CHECK / OK / last_error.
 *
 * Lane csmoke2-a (2026-12-09): the names checks (one_to_one for StandardScaler and Binarizer, spline, isotonic, kpca)
 * and tree_score moved to member_cases_csmoke_a.json (lack_b_*; C recoverable at 830ccb6d3b). Lane cases2: the
 * predict_log_proba = log(predict_proba) relation moved to member_cases_csmoke_a.json cases2_lack_b_nc_log (C
 * recoverable at 7346f9a9e9). What stays here (KEPT, a schema description entry of the C interface):
 *   nc_log       NearestCentroid.predict_log_proba's query word in the method table (NC_PROBA_LOG, 104).
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_LACK_B_H
#define MOJOLEARN_SMOKE_LACK_B_H

static void lackb_nc_log(void) {
#ifdef MOJOLEARN_EST_NEARESTCENTROID
    int64_t query = -1;
    OK(mojolearn_estimator_method(MOJOLEARN_EST_NEARESTCENTROID, "predict_log_proba", 0, NULL, 0, NULL, NULL, NULL,
                                  NULL, NULL, NULL, NULL, &query));
    CHECK(query == 104, "NearestCentroid.predict_log_proba's query %lld, want 104 (NC_PROBA_LOG)", (long long)query);
#endif
}

static void smoke_lack_b(void) {
    lackb_nc_log();
}

#endif

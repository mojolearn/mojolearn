/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_lack_b2.h: WHAT LANE LACK-B2 ADDED TO SERVED ESTIMATORS, FROM PLAIN C (lane lack-b2, 2026-12-07). Included by
 * capi_smoke.c after smoke_lack_b.h (part `lack_b2`, wired by the WIRE lane); uses its CHECK / OK / last_error.
 *
 * Lane csmoke2-a (2026-12-09): poly (names, powers_), support (mask, indices, names), bayes (X_scale_, predict_std
 * >= 0) and mlb (inverse_transform's labels and counts) moved to member_cases_csmoke_a.json (lack_b2_*; C
 * recoverable at 830ccb6d3b). What stays here, WAITING on a member case form (FORM NEEDED: element relations):
 *   bayes        BayesianRidge on 6 x 2: sigma_ is 2 x 2 and symmetric (V diag(.) V') with a positive diagonal
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_LACK_B2_H
#define MOJOLEARN_SMOKE_LACK_B2_H

#include <math.h>
#include <string.h>

static void lackb2_bayes(void) {
#ifdef MOJOLEARN_EST_BAYESIANRIDGE
    static const float x[12] = {0, 1, 1, 0, 2, 1, 1, 2, 3, 1, 2, 3};
    static const float y[6] = {1, 1, 3, 3, 4, 5};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_BAYESIANRIDGE, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    /* y as the caller holds it (MOJOLEARN_CLASSES_GIVEN, ABI 14) */
    OK(mojolearn_member_fit(family, state, x, 6, 2, MOJOLEARN_DTYPE_F32, y, 6, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_GIVEN, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL,
                            NULL, NULL));
    float sigma[4] = {0, 0, 0, 0};
    int64_t r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_BAYESIANRIDGE, state, "sigma_", sigma, (int64_t)sizeof sigma,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r * c == 4 && fabsf(sigma[1] - sigma[2]) <= 1e-6f * (1.0f + fabsf(sigma[1])) && sigma[0] > 0 && sigma[3] > 0,
          "BayesianRidge.sigma_ %g %g %g %g: not a 2 x 2 covariance", (double)sigma[0], (double)sigma[1],
          (double)sigma[2], (double)sigma[3]);
    OK(mojolearn_member_free(family, state));
#endif
}

static void smoke_lack_b2(void) {
    lackb2_bayes();
}

#endif

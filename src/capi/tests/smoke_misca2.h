/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_misca2.h: THE CONFORMAL CLASSES AND THE EXPLAINERS THROUGH C (lane misc-a2, 2026-12-07). Included by
 * capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and called as
 * `smoke_misca2();` from main, part "misca2" (WIRING W-SMOKE of ~/mojolearn-evidence/briefs-20261207/misc-a2-RESULT.md).
 *
 * Lane cases2 (2026-12-09): SplitConformalRegressor's intervals and refusal, TreeExplainer's and KernelExplainer's
 * additivity and the TreeExplainer refusal over a linear model are member cases now (member_cases_csmoke_a.json
 * cases2_misca2_*; C recoverable at 7346f9a9e9). What stays here (KEPT, the C interface's own out-parameter): the
 * family code mojolearn_estimator_new_with_handles answers for a conformal and an explainer state made over a nested
 * estimator handle.
 */
#ifndef MOJOLEARN_SMOKE_MISCA2_H
#define MOJOLEARN_SMOKE_MISCA2_H

static const double MA2_XE64[16] = {0, 0, 0, 1, 1, 0, 1, 1, 5, 5, 5, 6, 6, 5, 6, 6};

static void smoke_misca2(void) {
    int64_t lr_family = 0, lr = 0;
    OK(mojolearn_estimator_new_named("LinearRegression", 0, NULL, NULL, NULL, NULL, NULL, NULL, &lr_family, &lr));
    if (lr == 0) return;
    /* SplitConformalRegressor(estimator=lr): CONFORMAL */
    {
        const char *keys[1] = {"estimator"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
        double numbers[1] = {0};
        int64_t integers[1] = {lr};
        int64_t family = 0, state = 0;
        OK(mojolearn_estimator_new_with_handles("SplitConformalRegressor", 1, keys, kinds, numbers, integers, NULL, NULL,
                                                NULL, &family, &state));
        CHECK(family == MOJOLEARN_FAMILY_CONFORMAL, "SplitConformalRegressor's family is %lld", (long long)family);
        if (state) OK(mojolearn_member_free(family, state));
    }
    /* KernelExplainer(model=lr, data=8 x 2): EXPLAIN. lane fix-hand: over a FITTED lr: the explainer's construction
       computes expected_value, the mean model output over `data` (the old class's docstring, 216b2387dc
       bindings/mojolearn/_trees_explainers.py KernelExplainer: "model : estimator  A fitted mojolearn estimator"), so
       an unfitted lr is refused there ("call fit before predict"), as Python refused it */
    {
        static const double y8[8] = {0, 1, 1, 2, 10, 11, 11, 12};
        OK(mojolearn_member_fit(lr_family, lr, MA2_XE64, 8, 2, MOJOLEARN_DTYPE_F64, y8, 8, 1, MOJOLEARN_DTYPE_F64, NULL,
                                0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    }
    {
        const char *keys[2] = {"model", "data"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_ARRAY};
        double numbers[2] = {0, 2};
        int64_t integers[2] = {lr, 16};
        const double *tuples[2] = {NULL, MA2_XE64};
        int64_t family = 0, state = 0;
        OK(mojolearn_estimator_new_with_handles("KernelExplainer", 2, keys, kinds, numbers, integers, NULL, tuples, NULL,
                                                &family, &state));
        CHECK(family == MOJOLEARN_FAMILY_EXPLAIN, "KernelExplainer's family is %lld", (long long)family);
        if (state) OK(mojolearn_member_free(family, state));
    }
    OK(mojolearn_member_free(lr_family, lr));
}

#endif

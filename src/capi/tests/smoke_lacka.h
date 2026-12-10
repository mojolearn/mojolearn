/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_lacka.h: lane lack-a (2026-12-07, docs/plans/PYTHON_ADAPTER_PARITY.md rows of families A to M) through C.
 * Included by capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, last_error) and called as `smoke_lacka();` from
 * main (the wiring lane adds the include and the call: lack-a-RESULT.md WIRING W6).
 *
 * Lane csmoke2-a (2026-12-09): the weighted scores (RandomForestClassifier, GradientBoostingClassifier, KMeans),
 * Cholesky.profile_jitter, LDA's names RESULT and the four model-file round trips (gbdt, gp, holtwinters with its
 * refit, hdbscan with its refused probabilities_) moved to member_cases_csmoke_a.json (lacka_*, lacka2_*, lacka3_*;
 * C recoverable at 830ccb6d3b). What stays here:
 *   MODEL_       GradientBoosting.model_ is ONE NUL-ended text (KEPT: the TEXT buffer protocol)
 *   KERNEL_      GaussianProcessRegressor.kernel_ is a NEW state of class Product, freed by the caller (KEPT: the class
 *                name buffer of mojolearn_estimator_class and the caller-owned handle's free)
 * Lane cases2: fit_loop_'s per-element ranges and GaussianProcessClassifier.estimators_ (one state whose y_train_ is
 * the parent's) are member cases cases2_lacka_gbc_fit_loop / cases2_lacka_gpc_estimators (C at 7346f9a9e9).
 * Serial by nature (one small library load; the 12-row conformance fixture).
 */
#ifndef MOJOLEARN_SMOKE_LACKA_H
#define MOJOLEARN_SMOKE_LACKA_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define LACKA_N MOJOLEARN_CONFORMANCE_ROWS
#define LACKA_D MOJOLEARN_CONFORMANCE_COLS

static void smoke_lacka2(const double *labels);

static void smoke_lacka(void) {
    double labels[LACKA_N];
    for (int i = 0; i < LACKA_N; i++) labels[i] = (double)MOJOLEARN_CONFORMANCE_Y_CODES[i];
    /* (GradientBoostingClassifier.fit_loop_: member case cases2_lacka_gbc_fit_loop, lane cases2) */
    smoke_lacka2(labels);
}

static void smoke_lacka2(const double *labels) {
    double y[LACKA_N];
    for (int i = 0; i < LACKA_N; i++) y[i] = labels[i];

    /* GradientBoosting: model_ is one NUL-ended text */
    {
        const char *keys[2] = {"n_estimators", "random_state"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double numbers[2] = {0, 0};
        int64_t integers[2] = {4, 3};
        int64_t family = -1, state = 0;
        OK(mojolearn_estimator_new_named("GradientBoosting", 2, keys, kinds, numbers, integers, NULL, NULL, &family,
                                         &state));
        if (state) {
            OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, LACKA_N, LACKA_D, MOJOLEARN_DTYPE_F32, y,
                                    LACKA_N, 1, MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0,
                                    0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
            static char text[1 << 20];
            int64_t rows = 0, cols = 0, dtype = -1;
            OK(mojolearn_estimator_attribute("GradientBoosting", state, "model_", text, (int64_t)sizeof text,
                                             MOJOLEARN_DTYPE_TEXT, &rows, &cols, &dtype));
            CHECK(dtype == MOJOLEARN_DTYPE_TEXT && cols > 1 && cols <= (int64_t)sizeof text && text[cols - 1] == 0 &&
                      (int64_t)strlen(text) == cols - 1,
                  "lack-a2: GradientBoosting.model_ is not one NUL-ended text (%lld bytes, dtype %lld)",
                  (long long)cols, (long long)dtype);
            OK(mojolearn_member_free(family, state));
        }
    }

    /* GaussianProcessRegressor: kernel_ */
    {
        int64_t family = -1, state = 0;
        OK(mojolearn_estimator_new_named("GaussianProcessRegressor", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                         &state));
        if (state) {
            OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, LACKA_N, LACKA_D, MOJOLEARN_DTYPE_F32, y,
                                    LACKA_N, 1, MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0,
                                    0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
            int64_t result = 0, rows = 0, cols = 0, dtype = 0;
            int64_t handle[1] = {0}, handle_family[1] = {-1};
            OK(mojolearn_estimator_result(state, "kernel_", &result));
            if (result) {
                OK(mojolearn_result_get(result, "kernel_", handle, sizeof handle, MOJOLEARN_DTYPE_I64, &rows, &cols,
                                        &dtype));
                OK(mojolearn_result_get(result, "family", handle_family, sizeof handle_family, MOJOLEARN_DTYPE_I64,
                                        &rows, &cols, &dtype));
                OK(mojolearn_result_free(result));
            }
            if (handle[0] != 0) {
                char name[64];
                int64_t nl = 0;
                OK(mojolearn_estimator_class(handle[0], name, (int64_t)sizeof name, &nl));
                CHECK(nl == 7 && !strncmp(name, "Product", 7), "lack-a2: GaussianProcessRegressor.kernel_ is a %.*s",
                      (int)nl, name);
                OK(mojolearn_member_free(handle_family[0], handle[0]));
            }
            OK(mojolearn_member_free(family, state));
        }
    }

    /* (GaussianProcessClassifier.estimators_: member case cases2_lacka_gpc_estimators, lane cases2) */
}

#endif /* MOJOLEARN_SMOKE_LACKA_H */

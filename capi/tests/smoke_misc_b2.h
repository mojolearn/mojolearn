/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_misc_b2.h: lane misc-b2 (2026-12-07), included by capi_smoke.c after smoke_misc_b.h (it uses that
 * part's misc_b_fn). Part "misc_b2".
 *
 *   check(fit_both=True) (core/check_entry.mojo) of an unfitted StandardScaler with fit=(X,) and max_rows=3: both sides
 *     fit the first 3 rows, each on its own estimator (this state here; its settings hand-over,
 *     core/member_meta_archive.mojo `meta_settings_save`, made by name in the other library). The report is the
 *     fit-both form with Python's fit_rows 3 / fit_rows_given 4; on the CPU column with no other library it is the
 *     no-GPU report (ran false); with MOJOLEARN_LIB_DIR naming the CPU library beside a GPU library it ran, and the
 *     verdict is MATCH. A transform of two columns is reported as (4, 2).
 *   fit_both with no fit: Python's reason.
 */
#ifndef MOJOLEARN_SMOKE_MISC_B2_H
#define MOJOLEARN_SMOKE_MISC_B2_H

#include <string.h>

/* check(estimator, X, method='transform', fit=(X,), fit_both=..., max_rows=...) into out */
static int64_t misc_b2_check(int64_t scaler, const float *x, int64_t rows, int64_t cols, int with_fit, int fit_both,
                             int64_t max_rows, char *out, int64_t cap) {
    const char *keys[4] = {"estimator", "method", "fit_both", "max_rows"};
    int64_t kinds[4] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT};
    double numbers[4] = {0.0, 0.0, fit_both ? 1.0 : 0.0, (double)max_rows};
    int64_t integers[4] = {scaler, 0, fit_both ? 1 : 0, max_rows};
    const char *texts[4] = {NULL, "transform", NULL, NULL};
    const char *akeys[2] = {"X", "fit"};
    const void *arrays[2] = {x, x};
    int64_t ranks[2] = {2, 2};
    int64_t shape[2] = {rows, cols};
    const int64_t *shapes[2] = {shape, shape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
    void *dsts[1] = {out};
    int64_t dranks[1] = {1};
    int64_t dshape[1] = {cap - 1};
    const int64_t *dshapes[1] = {dshape};
    int64_t ddtypes[1] = {MOJOLEARN_DTYPE_U8};
    int64_t length = 0;
    memset(out, 0, (size_t)cap);
    int64_t rc = mojolearn_function_call(misc_b_fn("check"), 4, keys, kinds, numbers, integers, texts, NULL, NULL,
                                         with_fit ? 2 : 1, akeys, arrays, ranks, shapes, dtypes, 1, dsts, dranks,
                                         dshapes, ddtypes, NULL, 0, &length);
    if (rc == 0 && length >= 0 && length < cap) out[length] = '\0';
    return rc;
}

static void smoke_misc_b2(void) {
    static char out[65536];
    static const float X[8] = {1.0f, 2.0f, 3.0f, 5.0f, 2.0f, 1.0f, 4.0f, 0.5f};
    int64_t family = -1, scaler = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &scaler));
    int64_t rc = misc_b2_check(scaler, X, 4, 2, 1, 1, 3, out, (int64_t)sizeof out);
    CHECK(rc == 0, "check(fit_both) refused: %s", last_error());
    if (rc == 0) {
        CHECK(strstr(out, "\"form\": \"fit-both\"") != NULL, "check(fit_both) answered %.300s", out);
        if (column_mode == MOJOLEARN_MODE_FAST) {
            CHECK(strstr(out, "\"refused\": \"fast\"") != NULL, "a fast library's check: %.200s", out);
        } else {
            CHECK(strstr(out, "\"fit_rows\": 3, \"fit_rows_given\": 4") != NULL, "fit_both rows: %.400s", out);
            CHECK(strstr(out, "\"shape\": [4, 2]") != NULL, "a two-column transform is (4, 2): %.400s", out);
            CHECK(strstr(out, "\"fit_wall_s\": ") != NULL, "the side's fit time: %.400s", out);
            if (strstr(out, "\"ran\": true") != NULL)
                CHECK(strstr(out, "\"verdict\": \"MATCH\"") != NULL, "the scaler's fit-both check: %.600s", out);
        }
        printf("capi_smoke: misc_b2 check(fit_both) %.200s\n", out);
    }
    /* fit_both with no fit arguments: Python's reason, nothing fitted */
    rc = misc_b2_check(scaler, X, 4, 2, 0, 1, 3, out, (int64_t)sizeof out);
    CHECK(rc == 0, "check(fit_both, no fit) refused: %s", last_error());
    if (rc == 0 && column_mode != MOJOLEARN_MODE_FAST)
        CHECK(strstr(out, "fit_both needs the fit arguments") != NULL, "check answered %.200s", out);
    OK(mojolearn_member_free(family, scaler));
}

#endif /* MOJOLEARN_SMOKE_MISC_B2_H */

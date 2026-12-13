/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_misc_b.h: lane misc-b (2026-12-07), included by capi_smoke.c after its helpers (OK / CHECK /
 * REFUSED / last_error / column_mode). Part "misc_b".
 *
 *   check (core/check_entry.mojo) on a fitted StandardScaler: the answer is Python's check report as JSON text
 *     (format mojolearn.check-both.v1). On the CPU column with no other library it is the no-GPU report (ran false,
 *     gpu_side "not applicable"); with MOJOLEARN_LIB_DIR naming the CPU library beside a GPU library it ran, and the
 *     verdict is MATCH (the scaler's transform is the same bits on every column). A fast library's report is
 *     refused="fast".
 *   recipe (core/recipe_entry.mojo) of an unfitted StandardScaler with a generator: the recipe JSON names the class,
 *     its parameters without device / random_state, the data and the outputs; a recipe that hashes nothing and one
 *     with both X and data are refused in Python's words.
 *   set_numeric_mode: the library's own mode accepted, the previous default answered as JSON.
 */
#ifndef MOJOLEARN_SMOKE_MISC_B_H
#define MOJOLEARN_SMOKE_MISC_B_H

#include <string.h>

static int64_t misc_b_fn(const char *name) {
    int64_t id = -1;
    OK(mojolearn_function_find(name, &id));
    return id;
}

/* the RESULT's JSON text field "value" into out (NUL-ended; at most cap - 1 bytes), the RESULT freed; 0 on success */
static int64_t misc_b_result_text(int64_t result, char *out, int64_t cap) {
    int64_t rows = -1, cols = -1, dtype = -1;
    int64_t rc = mojolearn_result_get(result, "value", NULL, 0, -1, &rows, &cols, &dtype);
    if (rc == 0) {
        int64_t n = dtype == MOJOLEARN_DTYPE_TEXT ? cols : rows * (cols > 0 ? cols : 1);
        if (n < 0 || n >= cap) {
            fprintf(stderr, "capi_smoke: a JSON text of %lld bytes, more than this test's %lld\n", (long long)n,
                    (long long)cap);
            rc = 1;
        } else {
            rc = n > 0 ? mojolearn_result_get(result, "value", out, n, -1, &rows, &cols, &dtype) : 0;
            out[n] = '\0';
        }
    }
    if (result != 0) mojolearn_result_free(result);
    return rc;
}

/* one JSON-text function call: n values, one optional X (rows x cols float32), the text into out */
static int64_t misc_b_text_call(int64_t id, int64_t n, const char *const *keys, const int64_t *kinds,
                                const double *numbers, const int64_t *integers, const char *const *texts,
                                const char *x_key, const float *x, int64_t rows, int64_t cols, char *out,
                                int64_t cap) {
    const char *akeys[1] = {x_key};
    const void *arrays[1] = {x};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {rows, cols};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    int64_t result = 0;
    memset(out, 0, (size_t)cap);
    /* the JSON text is a data-sized output: it is kept in the RESULT (field "value"), never written into a dst
       (capi/mojolearn_core.h, mojolearn_function_outputs / _call; rt-classical: the dst was refused) */
    int64_t rc = mojolearn_function_call(id, n, keys, kinds, numbers, integers, texts, NULL, NULL, x ? 1 : 0, akeys,
                                         arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL, NULL, 0, &result);
    if (rc == 0) rc = misc_b_result_text(result, out, cap);
    return rc;
}

static void smoke_misc_b(void) {
    static char out[65536];
    static const float X[8] = {1.0f, 2.0f, 3.0f, 5.0f, 2.0f, 1.0f, 4.0f, 0.5f};
    /* ---- check on a fitted StandardScaler */
    int64_t family = -1, scaler = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &scaler));
    OK(mojolearn_member_fit(family, scaler, X, 4, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32,
                            0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    {
        const char *keys[2] = {"estimator", "method"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_TEXT};
        double numbers[2] = {0.0, 0.0};
        int64_t integers[2] = {scaler, 0};
        const char *texts[2] = {NULL, "transform"};
        int64_t rc = misc_b_text_call(misc_b_fn("check"), 2, keys, kinds, numbers, integers, texts, "X", X, 4, 2, out,
                                      (int64_t)sizeof out);
        CHECK(rc == 0, "check refused: %s", last_error());
        if (rc == 0) {
            CHECK(strstr(out, "\"format\": \"mojolearn.check-both.v1\"") != NULL, "check answered %.200s", out);
            if (column_mode == MOJOLEARN_MODE_FAST)
                CHECK(strstr(out, "\"refused\": \"fast\"") != NULL, "a fast library's check: %.200s", out);
            else if (strstr(out, "\"ran\": true") != NULL)
                CHECK(strstr(out, "\"verdict\": \"MATCH\"") != NULL, "the scaler's check: %.400s", out);
            printf("capi_smoke: misc_b check %.160s\n", out);
        }
        /* a method the estimator does not have: ran false with Python's reason */
        texts[1] = "predict_proba";
        rc = misc_b_text_call(misc_b_fn("check"), 2, keys, kinds, numbers, integers, texts, "X", X, 4, 2, out,
                              (int64_t)sizeof out);
        CHECK(rc == 0, "check (predict_proba) refused: %s", last_error());
        if (rc == 0 && column_mode != MOJOLEARN_MODE_FAST)
            CHECK(strstr(out, "StandardScaler has no method 'predict_proba'") != NULL, "check answered %.200s", out);
    }
    OK(mojolearn_member_free(family, scaler));
    /* ---- recipe of an unfitted StandardScaler with a generator */
    int64_t model = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &model));
    {
        const char *keys[2] = {"model", "data"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_TEXT};
        double numbers[2] = {0.0, 0.0};
        int64_t integers[2] = {model, 0};
        const char *texts[2] = {NULL, "{\"generator\": \"regression\", \"args\": {\"rows\": 16, \"features\": 2}}"};
        int64_t rc = misc_b_text_call(misc_b_fn("recipe"), 2, keys, kinds, numbers, integers, texts, NULL, NULL, 0, 0,
                                      out, (int64_t)sizeof out);
        CHECK(rc == 0, "recipe refused: %s", last_error());
        if (rc == 0) {
            CHECK(strstr(out, "mojolearn.recipe.v1") != NULL && strstr(out, "StandardScaler") != NULL
                      && strstr(out, "with_mean") != NULL && strstr(out, "\"device\"") == NULL,
                  "recipe answered %.300s", out);
            printf("capi_smoke: misc_b recipe %.160s\n", out);
        }
        /* both X and data: Python's refusal */
        rc = misc_b_text_call(misc_b_fn("recipe"), 2, keys, kinds, numbers, integers, texts, "X", X, 4, 2, out,
                              (int64_t)sizeof out);
        CHECK(rc != 0 && strstr(last_error(), "give the data once") != NULL, "recipe with X and data: %s",
              last_error());
    }
    OK(mojolearn_member_free(family, model));
    /* ---- set_numeric_mode: the library's own mode */
    {
        const char *keys[1] = {"mode"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        double numbers[1] = {0.0};
        const char *texts[1] = {column_mode == MOJOLEARN_MODE_FAST ? "fast" : "identical"};
        int64_t rc = misc_b_text_call(misc_b_fn("set_numeric_mode"), 1, keys, kinds, numbers, NULL, texts, NULL, NULL,
                                      0, 0, out, (int64_t)sizeof out);
        CHECK(rc == 0, "set_numeric_mode refused: %s", last_error());
        if (rc == 0)
            CHECK(!strcmp(out, column_mode == MOJOLEARN_MODE_FAST ? "\"fast\"" : "\"identical\""),
                  "set_numeric_mode answered %s", out);
    }
}

#endif /* MOJOLEARN_SMOKE_MISC_B_H */

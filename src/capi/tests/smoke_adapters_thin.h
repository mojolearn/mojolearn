/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_adapters_thin.h: THE CORE FORMS through the C library (lane adapters-thin, 2026-12-09; Andrew: "things
 * that can be in core to reduce the thin adapters should be in core"), included by capi_smoke.c after its helpers (OK /
 * CHECK / REFUSED / last_error). Part "adapters_thin".
 *
 * THE LIST FORM (MOJOLEARN_CALL_FORM_LIST): a KNeighborsClassifier fitted on TWO outputs of labels answers
 * predict_proba's form[7] = MOJOLEARN_CALL_FORM_LIST; the RESULT call (n_dst 0) holds "predict_proba.0" (n x 2) and
 * "predict_proba.1" (n x 3), mojolearn_result_form answers FIELDS, 2 public fields, nested; mojolearn_result_count /
 * _name list the two parts and never "@nesting"; a dst call of the same fit is refused in the core's words. The same
 * class fitted on ONE output answers MOJOLEARN_CALL_FORM_DST, and its RESULT call the one field (VALUE form).
 */
#ifndef MOJOLEARN_SMOKE_ADAPTERS_THIN_H
#define MOJOLEARN_SMOKE_ADAPTERS_THIN_H

#include <string.h>

enum { AT_N = 6, AT_D = 2 };

static int64_t at_new_knn(int64_t *family, int64_t *state) {
    const char *keys[1] = {"n_neighbors"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {3.0};
    int64_t integers[1] = {3};
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named("KNeighborsClassifier", 1, keys, kinds, numbers, integers, NULL, NULL, family,
                                         state);
}

static int64_t at_fit(int64_t family, int64_t state, const float *x, const double *y, int64_t outputs) {
    return mojolearn_member_fit(family, state, x, AT_N, AT_D, MOJOLEARN_DTYPE_F32, y, AT_N, outputs,
                                MOJOLEARN_DTYPE_F64 | (outputs > 1 ? MOJOLEARN_LAYOUT_Y_MATRIX : 0), NULL, 0, -1,
                                MOJOLEARN_CLASSES_LABELS, 0, -1, NULL, 0, 0, -1, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

static int64_t at_proba_result(int64_t family, int64_t state, const float *x, int64_t *result) {
    *result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT_PROBA, x, AT_N, AT_D, MOJOLEARN_DTYPE_F32,
                                       NULL, 0, 0, -1, NULL, 0, -1, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                       0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, result);
}

static void smoke_adapters_thin(void) {
    const float x[AT_N * AT_D] = {0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 5.0f, 5.0f, 5.1f, 5.0f, 5.0f, 5.1f};
    /* two outputs: output 0 two classes, output 1 three classes (row-major n x 2) */
    const double y2[AT_N * 2] = {0, 0, 0, 1, 0, 2, 1, 0, 1, 1, 1, 2};
    const double y1[AT_N] = {0, 0, 0, 1, 1, 1};
    int64_t family = -1, state = 0, form[8] = {0}, result = 0, rform[4] = {0}, count = 0;
    char name[64];
    int64_t length = 0;

    OK(at_new_knn(&family, &state));
    OK(at_fit(family, state, x, y2, 2));
    OK(mojolearn_member_output_form(family, state, MOJOLEARN_OP_PREDICT_PROBA, 0, AT_N, AT_D, 0, -1, form));
    CHECK(form[7] == MOJOLEARN_CALL_FORM_LIST, "two outputs: form[7] is %lld, not MOJOLEARN_CALL_FORM_LIST",
          (long long)form[7]);
    OK(at_proba_result(family, state, x, &result));
    if (result != 0) {
        OK(mojolearn_result_form(result, rform));
        CHECK(rform[0] == MOJOLEARN_RESULT_FORM_FIELDS && rform[1] == 2 && rform[2] == 1,
              "the list RESULT's form is (%lld, %lld, %lld), not (FIELDS, 2, nested)", (long long)rform[0],
              (long long)rform[1], (long long)rform[2]);
        OK(mojolearn_result_count(result, &count));
        CHECK(count == 2, "the list RESULT lists %lld public fields, not 2", (long long)count);
        OK(mojolearn_result_name(result, 1, name, (int64_t)sizeof name, &length));
        CHECK(strcmp(name, "predict_proba.1") == 0, "public field 1 is %s, not predict_proba.1", name);
        int64_t rank = 0, shape[8] = {0};
        OK(mojolearn_result_shape(result, "predict_proba.1", &rank, shape));
        CHECK(rank == 2 && shape[0] == AT_N && shape[1] == 3, "output 1's part is %lld-d %lld x %lld, not 6 x 3",
              (long long)rank, (long long)shape[0], (long long)shape[1]);
        OK(mojolearn_result_shape(result, "@nesting", &rank, shape)); /* still read by name */
        mojolearn_result_free(result);
    }
    {
        float dst[AT_N * 5];
        REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, x, AT_N, AT_D, MOJOLEARN_DTYPE_F32,
                                      NULL, 0, 0, -1, NULL, 0, -1, dst, AT_N, 5, MOJOLEARN_DTYPE_F32, 0, NULL),
                "a dst call of a two-output fit's predict_proba");
    }
    mojolearn_member_free(family, state);

    OK(at_new_knn(&family, &state));
    OK(at_fit(family, state, x, y1, 1));
    OK(mojolearn_member_output_form(family, state, MOJOLEARN_OP_PREDICT_PROBA, 0, AT_N, AT_D, 0, -1, form));
    CHECK(form[7] == MOJOLEARN_CALL_FORM_DST, "one output: form[7] is %lld, not MOJOLEARN_CALL_FORM_DST",
          (long long)form[7]);
    OK(at_proba_result(family, state, x, &result));
    if (result != 0) {
        OK(mojolearn_result_form(result, rform));
        CHECK(rform[0] == MOJOLEARN_RESULT_FORM_VALUE && rform[1] == 1 && rform[2] == 0,
              "the one-output RESULT's form is (%lld, %lld, %lld), not (VALUE, 1, 0)", (long long)rform[0],
              (long long)rform[1], (long long)rform[2]);
        mojolearn_result_free(result);
    }
    mojolearn_member_free(family, state);
}

#endif

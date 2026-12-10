/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3mlpseq.h: LANE P3 M-MLPSEQ FROM PLAIN C (2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row M-MLPSEQ).
 * Included by capi/tests/capi_smoke.c before main() (it uses that file's CHECK, OK, REFUSED, EXPECT_TEXT, last_error),
 * called from main() as smoke_p3mlpseq() (part "p3mlpseq").
 *
 * Lane csmoke2-b (2026-12-09) and lane conv-a (2026-12-09): every member check moved to member cases
 * (member_cases_csmoke_b.json p3mlpseq_*; member_cases_conv_a.json p3mlpseq_*: MLPRegressor's partial_fit n_iter_ /
 * loss_curve_, MLPClassifier's classes= keyword and its refusals, the recurrent class_weight dicts by params_, the
 * sequence classifier's scores as the accuracy of its own predict, LSTMRegressor's optimizer_options and
 * validation_loss_, GRURegressor's hidden_sequence; C recoverable at 5962180d95). What stays here (C interface):
 *   MLPRegressor     the list attributes' items: coefs_ a list of 2 (3 x 4, 4 x 1), intercepts_ a list of 2 (4, 1
 *                    values), an item past the list refused (mojolearn_estimator_attribute_items / _item);
 *   output sizing    mojolearn_member_outputs of LSTMClassifier / LSTMRegressor(output='sequence') predict: n x T;
 *   CNNClassifier    weights (Python's weights(), a list attribute): an even count of arrays, the first conv weight
 *                    conv_channels[0] * C * k * k = 8 values (input_shape (1, 1, 3), kernel_size 1) and its bias.
 */
#ifndef MOJOLEARN_SMOKE_P3MLPSEQ_H
#define MOJOLEARN_SMOKE_P3MLPSEQ_H

enum { P3MS_N = MOJOLEARN_CONFORMANCE_ROWS, P3MS_D = MOJOLEARN_CONFORMANCE_COLS };

static int64_t p3ms_items(const char *est, int64_t state, const char *name) {
    int64_t items = -2;
    OK(mojolearn_estimator_attribute_items(est, state, name, &items));
    return items;
}

static void p3ms_item_shape(const char *est, int64_t state, const char *name, int64_t item, int64_t rows,
                            int64_t cols) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute_item(est, state, name, item, NULL, 0, -1, &r, &c, &t));
    CHECK(r == rows && c == cols && t == MOJOLEARN_DTYPE_F32, "%s.%s[%lld]: %lld x %lld dtype %lld, want %lld x %lld F32",
          est, name, (long long)item, (long long)r, (long long)c, (long long)t, (long long)rows, (long long)cols);
}

/* mojolearn_member_fit of a state made by name: X (n rows of `cols`, X_STEPS in `flags` for a sequence), y, `classes`
 * and `flags` (0 FIT) */
static int64_t p3ms_fit(int64_t family, int64_t state, const float *x, int64_t cols, const void *y, int64_t y_rows,
                        int64_t y_dtype, int64_t classes, int64_t flags) {
    return mojolearn_member_fit(family, state, x, P3MS_N, cols, MOJOLEARN_DTYPE_F32, y, y_rows, 1, y_dtype, NULL, 0,
                                MOJOLEARN_DTYPE_F32, classes, flags, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                NULL);
}

static void p3ms_mlp_regressor_case(void) {
    const char *k[3] = {"hidden_layer_sizes", "max_iter", "random_state"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {4, 5, 0};
    int64_t ii[3] = {4, 5, 0};
    int64_t family = -1, state = 0;
    const char *est = "MLPRegressor";
    OK(mojolearn_estimator_new_named(est, 3, k, kk, nn, ii, NULL, NULL, &family, &state));
    OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, MOJOLEARN_CONFORMANCE_Y, P3MS_N, MOJOLEARN_DTYPE_F32, 0,
                0));
    CHECK(p3ms_items(est, state, "coefs_") == 2, "%s coefs_ is a list of 2", est);
    CHECK(p3ms_items(est, state, "intercepts_") == 2, "%s intercepts_ is a list of 2", est);
    p3ms_item_shape(est, state, "coefs_", 0, P3MS_D, 4);
    p3ms_item_shape(est, state, "coefs_", 1, 4, 1);
    p3ms_item_shape(est, state, "intercepts_", 0, 1, 4);
    p3ms_item_shape(est, state, "intercepts_", 1, 1, 1);
    REFUSED(mojolearn_estimator_attribute_item(est, state, "coefs_", 2, NULL, 0, -1, &(int64_t){0}, &(int64_t){0},
                                               &(int64_t){0}), "coefs_[2] of a 2-item list");
    OK(mojolearn_member_free(family, state));
}

/* the two-call sizing of predict for est(max_epochs=2, random_state=0, output='sequence') fitted on one y row per step:
 * n x T */
static void p3ms_sequence_sizing(const char *est, const void *y, int64_t y_dtype, int64_t classes) {
    const int64_t steps = MOJOLEARN_X_STEPS(P3MS_D);
    const char *sk[3] = {"max_epochs", "random_state", "output"};
    int64_t skk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double snn[3] = {2, 0, 0};
    int64_t sii[3] = {2, 0, 0};
    const char *stx[3] = {NULL, NULL, "sequence"};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(est, 3, sk, skk, snn, sii, stx, NULL, &family, &state));
    OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, y, P3MS_N * P3MS_D, y_dtype, classes, steps));
    int64_t out_rows = 0, out_cols = 0, out_dtype = -1;
    OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_PREDICT, 0, P3MS_N, P3MS_D, 0, &out_rows, &out_cols,
                                &out_dtype));
    CHECK(out_rows == P3MS_N && out_cols == P3MS_D, "%s(output='sequence') predict sized %lld x %lld, want %d x %d",
          est, (long long)out_rows, (long long)out_cols, P3MS_N, P3MS_D);
    OK(mojolearn_member_free(family, state));
}

static void p3ms_sequence_cases(void) {
    enum { NT = P3MS_N * P3MS_D };
    int32_t y_labels[NT];
    for (int i = 0; i < NT; i++) y_labels[i] = (MOJOLEARN_CONFORMANCE_X[i] > 0.5f) ? 1 : 0;
    y_labels[0] = 0;
    y_labels[1] = 1; /* both labels present whatever the fixture's values */
    p3ms_sequence_sizing("LSTMClassifier", y_labels, MOJOLEARN_DTYPE_I32, MOJOLEARN_CLASSES_LABELS);
    float y_targets[NT];
    for (int i = 0; i < NT; i++) y_targets[i] = MOJOLEARN_CONFORMANCE_X[i];
    p3ms_sequence_sizing("LSTMRegressor", y_targets, MOJOLEARN_DTYPE_F32, 0);
}

static void p3ms_cnn_case(void) {
    const char *k[5] = {"input_shape", "kernel_size", "pool_size", "max_iter", "random_state"};
    int64_t kk[5] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT,
                     MOJOLEARN_VALUE_INT};
    double nn[5] = {0, 1, 1, 2, 0};
    int64_t ii[5] = {3, 1, 1, 2, 0};
    const double shape[3] = {1, 1, 3};
    const double *tt[5] = {shape, NULL, NULL, NULL, NULL};
    int64_t family = -1, state = 0;
    const char *est = "CNNClassifier";
    OK(mojolearn_estimator_new_named(est, 5, k, kk, nn, ii, NULL, tt, &family, &state));
    OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, MOJOLEARN_CONFORMANCE_Y_CODES, P3MS_N,
                MOJOLEARN_DTYPE_I32, MOJOLEARN_CONFORMANCE_CLASSES, 0));
    int64_t items = p3ms_items(est, state, "weights");
    CHECK(items >= 2 && items % 2 == 0, "%s weights: %lld arrays (a weight and a bias per layer)", est,
          (long long)items);
    p3ms_item_shape(est, state, "weights", 0, 1, 8); /* conv_channels (8,) x C 1 x k 1 x k 1 */
    p3ms_item_shape(est, state, "weights", 1, 1, 8); /* its bias */
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3mlpseq(void) {
    p3ms_mlp_regressor_case();
    p3ms_sequence_cases();
    p3ms_cnn_case();
    printf("capi_smoke: p3mlpseq done\n");
}

#endif /* MOJOLEARN_SMOKE_P3MLPSEQ_H */

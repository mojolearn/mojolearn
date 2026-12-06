/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3mlpseq.h: LANE P3 M-MLPSEQ FROM PLAIN C (2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row M-MLPSEQ).
 * Included by capi/tests/capi_smoke.c before main() (it uses that file's CHECK, OK, REFUSED, EXPECT_TEXT, last_error,
 * attr_i64), called from main() as the other smoke parts are (the wiring lane adds the include and the call):
 *
 *     #include "smoke_p3mlpseq.h"
 *     if (!part || !strcmp(part, "p3mlpseq")) smoke_p3mlpseq();
 *
 * Every expectation is a property of the fit or a text from its Python source (cited); no number is invented.
 *
 *   MLPRegressor     hidden_layer_sizes=4, max_iter=5, random_state=0 on the fixture: n_layers_ 3 (input 3, hidden 4,
 *                    output 1); coefs_ a list of 2 (3 x 4, 4 x 1); intercepts_ a list of 2 (4, 1 values);
 *                    out_activation_ the TEXT "identity" (bindings/member_mlp_boundary_door.mojo _mlp_pack_head over
 *                    sequence/xseq_neural_run.mojo xseq_run_mlp_out_name); loss_curve_ of n_iter_ losses; then two
 *                    partial_fit calls on the SAME state: n_iter_ + 1 each and loss_curve_ one loss longer each (the
 *                    door appends, bindings/member_mlp_boundary_door.mojo:686-688).
 *   MLPClassifier    partial_fit on LABELS (classes = MOJOLEARN_CLASSES_LABELS): the first call without classes= is
 *                    refused (door :849); with classes=[0, 1] it fits, classes_ has 2 items, out_activation_ is
 *                    "logistic"; a later call without classes= continues; classes=[0, 1, 2] is refused (door :855); a
 *                    label outside the classes is refused (bindings/xseq_neural_native_door.mojo:522, NumPy's repr).
 *   LSTMClassifier   12 sequences of 3 steps of 1 feature (the conformance replay's form): partial_fit on labels twice
 *                    (the first call's labels fix classes_), then a label outside them refused (the same words);
 *                    class_weight='balanced' fits; a dict class_weight is refused on the C path in words.
 *   LSTMRegressor    optimizer_options={'weight_decay': 0.1} fits; {'foo': 1} refused in the door's words
 *                    (bindings/xseq_neural_native_door.mojo:178); output='sequence' with y one row per step: the
 *                    two-call sizing answers 3 columns (T x 1) and predict fills 12 x 3 finite values; its score is
 *                    the per-step R^2 (finite, at most 1; unweighted and with per-step weights), a y of one value
 *                    per sequence NumPy's reshape refusal; a refit takes per-step weights as one vector of n T
 *                    words (audit M-MLPSEQ); loss_curve_ has n_iter_ losses; validation_loss_ is absent without
 *                    validation (Python sets it only with validation, bindings/member_rnn_boundary_door.mojo:422).
 *   GRURegressor     sample_weight (one per sequence) fits; hidden_sequence refused in its c_pending words.
 *   CNNClassifier    weights (Python's weights(), a list attribute): SCALARS[3] = 2 (blocks + 1) arrays, the first
 *                    conv weight conv_channels[0] * C * k * k = 8 values (input_shape (1, 1, 3), kernel_size 1).
 */
#ifndef MOJOLEARN_SMOKE_P3MLPSEQ_H
#define MOJOLEARN_SMOKE_P3MLPSEQ_H

enum { P3MS_N = MOJOLEARN_CONFORMANCE_ROWS, P3MS_D = MOJOLEARN_CONFORMANCE_COLS };

#define P3MS_EXPECT_PREFIX(want)                                                            \
    CHECK(strncmp(last_error(), (want), strlen(want)) == 0, "refusal text\n  got:  %s\n  want: %s...", last_error(), \
          (want))

static double p3ms_attr_f64(const char *est, int64_t state, const char *name) {
    int64_t r = 0, c = 0, t = -1;
    double v = NAN;
    OK(mojolearn_estimator_attribute(est, state, name, &v, (int64_t)sizeof v, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(r == 1 && c == 1, "%s.%s: %lld x %lld", est, name, (long long)r, (long long)c);
    return v;
}

static int64_t p3ms_attr_size(const char *est, int64_t state, const char *name) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t));
    return r * c;
}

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

static void p3ms_text(const char *est, int64_t state, const char *name, const char *want) {
    char text[64];
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, name, text, (int64_t)sizeof text, -1, &r, &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_TEXT && r == 1 && c == (int64_t)strlen(want) + 1 && strcmp(text, want) == 0,
          "%s.%s: TEXT '%s' (%lld bytes, dtype %lld), want '%s'", est, name, c > 0 ? text : "", (long long)c,
          (long long)t, want);
}

/* mojolearn_member_fit of a state made by name: X (n rows of `cols`, X_STEPS in `flags` for a sequence), y, the
 * weights, `classes`, `flags` (0 FIT or MOJOLEARN_OP_PARTIAL_FIT), and the fit keywords */
static int64_t p3ms_fit(int64_t family, int64_t state, const float *x, int64_t cols, const void *y, int64_t y_rows,
                        int64_t y_cols, int64_t y_dtype, const float *w, int64_t classes, int64_t flags, int64_t n_kw,
                        const char *const *kw, const int64_t *kinds, const double *nums, const int64_t *ints,
                        const char *const *texts, const double *const *tuples) {
    return mojolearn_member_fit(family, state, x, P3MS_N, cols, MOJOLEARN_DTYPE_F32, y, y_rows, y_cols, y_dtype, w,
                                w ? P3MS_N : 0, MOJOLEARN_DTYPE_F32, classes, flags, 0, NULL, 0, 0, 0, n_kw, kw, kinds,
                                nums, ints, texts, tuples);
}

static void p3ms_mlp_regressor_case(void) {
    const char *k[3] = {"hidden_layer_sizes", "max_iter", "random_state"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {4, 5, 0};
    int64_t ii[3] = {4, 5, 0};
    int64_t family = -1, state = 0;
    const char *est = "MLPRegressor";
    OK(mojolearn_estimator_new_named(est, 3, k, kk, nn, ii, NULL, NULL, &family, &state));
    OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, MOJOLEARN_CONFORMANCE_Y, P3MS_N, 1, MOJOLEARN_DTYPE_F32,
                NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    CHECK(attr_i64(est, state, "n_layers_") == 3, "%s n_layers_ (input, hidden, output)", est);
    CHECK(p3ms_items(est, state, "coefs_") == 2, "%s coefs_ is a list of 2", est);
    CHECK(p3ms_items(est, state, "intercepts_") == 2, "%s intercepts_ is a list of 2", est);
    p3ms_item_shape(est, state, "coefs_", 0, P3MS_D, 4);
    p3ms_item_shape(est, state, "coefs_", 1, 4, 1);
    p3ms_item_shape(est, state, "intercepts_", 0, 1, 4);
    p3ms_item_shape(est, state, "intercepts_", 1, 1, 1);
    REFUSED(mojolearn_estimator_attribute_item(est, state, "coefs_", 2, NULL, 0, -1, &(int64_t){0}, &(int64_t){0},
                                               &(int64_t){0}), "coefs_[2] of a 2-item list");
    p3ms_text(est, state, "out_activation_", "identity");
    double n_iter = p3ms_attr_f64(est, state, "n_iter_");
    CHECK(p3ms_attr_size(est, state, "loss_curve_") == (int64_t)n_iter, "%s loss_curve_ of n_iter_ losses", est);
    for (int call = 1; call <= 2; call++) {
        OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, MOJOLEARN_CONFORMANCE_Y, P3MS_N, 1,
                    MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        double now = p3ms_attr_f64(est, state, "n_iter_");
        CHECK(now == n_iter + call, "%s partial_fit %d: n_iter_ %g, want %g", est, call, now, n_iter + call);
        CHECK(p3ms_attr_size(est, state, "loss_curve_") == (int64_t)now, "%s partial_fit %d: loss_curve_ of %g losses",
              est, call, now);
    }
    OK(mojolearn_member_free(family, state));
}

static void p3ms_mlp_classifier_case(void) {
    const char *k[3] = {"hidden_layer_sizes", "max_iter", "random_state"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {4, 5, 0};
    int64_t ii[3] = {4, 5, 0};
    int64_t family = -1, state = 0;
    const char *est = "MLPClassifier";
    OK(mojolearn_estimator_new_named(est, 3, k, kk, nn, ii, NULL, NULL, &family, &state));
    const int32_t *y = MOJOLEARN_CONFORMANCE_Y_CODES; /* int32 LABELS 0 / 1 */
    const int64_t partial = MOJOLEARN_OP_PARTIAL_FIT, labels = MOJOLEARN_CLASSES_LABELS;
    /* the first call needs classes= */
    REFUSED(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, y, P3MS_N, 1, MOJOLEARN_DTYPE_I32, NULL, labels,
                     partial, 0, NULL, NULL, NULL, NULL, NULL, NULL), "MLPClassifier.partial_fit without classes");
    EXPECT_TEXT("ValueError: classes must be provided on the first MLPClassifier.partial_fit call");
    const char *ck[1] = {"classes"};
    int64_t ckind[1] = {MOJOLEARN_VALUE_ARRAY};
    double ccols[1] = {0};
    int64_t ccount[1] = {2};
    const double two[2] = {0, 1};
    const double *ctup[1] = {two};
    OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, y, P3MS_N, 1, MOJOLEARN_DTYPE_I32, NULL, labels, partial,
                1, ck, ckind, ccols, ccount, NULL, ctup));
    CHECK(p3ms_attr_size(est, state, "classes_") == 2, "%s classes_ of 2 classes", est);
    CHECK(p3ms_attr_f64(est, state, "n_iter_") == 1.0, "%s: one epoch after the first partial_fit", est);
    p3ms_text(est, state, "out_activation_", "logistic");
    /* a later call without classes= continues */
    OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, y, P3MS_N, 1, MOJOLEARN_DTYPE_I32, NULL, labels, partial,
                0, NULL, NULL, NULL, NULL, NULL, NULL));
    CHECK(p3ms_attr_f64(est, state, "n_iter_") == 2.0, "%s: two epochs after the second partial_fit", est);
    /* other classes than the first call's */
    const double three[3] = {0, 1, 2};
    const double *ctup3[1] = {three};
    int64_t ccount3[1] = {3};
    REFUSED(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, y, P3MS_N, 1, MOJOLEARN_DTYPE_I32, NULL, labels,
                     partial, 1, ck, ckind, ccols, ccount3, NULL, ctup3), "MLPClassifier.partial_fit other classes");
    EXPECT_TEXT("ValueError: classes must match the first partial_fit call");
    /* a label the classes do not hold */
    int32_t bad[P3MS_N];
    for (int i = 0; i < P3MS_N; i++) bad[i] = y[i];
    bad[4] = 5;
    REFUSED(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, bad, P3MS_N, 1, MOJOLEARN_DTYPE_I32, NULL, labels,
                     partial, 0, NULL, NULL, NULL, NULL, NULL, NULL), "MLPClassifier.partial_fit label 5");
    EXPECT_TEXT("ValueError: y holds the label 5, which is not one of the fitted classes array([0, 1])");
    /* two labels outside the classes: the door loops over the batch's own classes in the encoder's sorted order
     * (bindings/xseq_neural_native_door.mojo:513-523), so 5 is named although 9 comes first by row (audit M-MLPSEQ:
     * the first missing ROW's label was named) */
    bad[1] = 9;
    REFUSED(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, bad, P3MS_N, 1, MOJOLEARN_DTYPE_I32, NULL, labels,
                     partial, 0, NULL, NULL, NULL, NULL, NULL, NULL), "MLPClassifier.partial_fit labels 9 and 5");
    EXPECT_TEXT("ValueError: y holds the label 5, which is not one of the fitted classes array([0, 1])");
    OK(mojolearn_member_free(family, state));
    /* eleven classes: NumPy right-aligns every integer to the widest (IntegerFormat), np.arange(11)'s repr */
    OK(mojolearn_estimator_new_named(est, 3, k, kk, nn, ii, NULL, NULL, &family, &state));
    const double eleven[11] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const double *ctup11[1] = {eleven};
    int64_t ccount11[1] = {11};
    OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, y, P3MS_N, 1, MOJOLEARN_DTYPE_I32, NULL, labels, partial,
                1, ck, ckind, ccols, ccount11, NULL, ctup11));
    bad[1] = y[1];
    bad[4] = 20;
    REFUSED(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, bad, P3MS_N, 1, MOJOLEARN_DTYPE_I32, NULL, labels,
                     partial, 0, NULL, NULL, NULL, NULL, NULL, NULL), "MLPClassifier(11 classes).partial_fit label 20");
    EXPECT_TEXT("ValueError: y holds the label 20, which is not one of the fitted classes "
                "array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10])");
    OK(mojolearn_member_free(family, state));
}

/* an LSTM / GRU estimator made by name with `n` named values (the fixture as 12 sequences of 3 steps of 1 feature) */
static int64_t p3ms_rnn(const char *est, int64_t n, const char *const *k, const int64_t *kinds, const double *nums,
                        const int64_t *ints, const char *const *texts, int64_t *family) {
    int64_t state = 0;
    OK(mojolearn_estimator_new_named(est, n, k, kinds, nums, ints, texts, NULL, family, &state));
    return state;
}

static void p3ms_rnn_classifier_case(void) {
    const char *est = "LSTMClassifier";
    const int64_t steps = MOJOLEARN_X_STEPS(P3MS_D), labels = MOJOLEARN_CLASSES_LABELS;
    const char *k[2] = {"max_epochs", "random_state"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[2] = {2, 0};
    int64_t ii[2] = {2, 0};
    int64_t family = -1;
    int64_t state = p3ms_rnn(est, 2, k, kk, nn, ii, NULL, &family);
    const int32_t *y = MOJOLEARN_CONFORMANCE_Y_CODES;
    for (int call = 0; call < 2; call++)
        OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, y, P3MS_N, 1, MOJOLEARN_DTYPE_I32, NULL, labels,
                    MOJOLEARN_OP_PARTIAL_FIT | steps, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int32_t bad[P3MS_N];
    for (int i = 0; i < P3MS_N; i++) bad[i] = y[i];
    bad[0] = 7;
    REFUSED(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, bad, P3MS_N, 1, MOJOLEARN_DTYPE_I32, NULL, labels,
                     MOJOLEARN_OP_PARTIAL_FIT | steps, 0, NULL, NULL, NULL, NULL, NULL, NULL),
            "LSTMClassifier.partial_fit label 7");
    /* the classes keep the first y's dtype (bindings/neural_labels_native_pack.mojo:42-50): an int32 y's classes_ is
     * an int32 array, whose NumPy repr names its dtype (audit M-MLPSEQ: the dtype word was missing) */
    EXPECT_TEXT("ValueError: y holds the label 7, which is not one of the fitted classes array([0, 1], dtype=int32)");
    OK(mojolearn_member_free(family, state));
    /* class_weight='balanced' */
    const char *bk[3] = {"max_epochs", "random_state", "class_weight"};
    int64_t bkk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double bnn[3] = {2, 0, 0};
    int64_t bii[3] = {2, 0, 0};
    const char *bt[3] = {NULL, NULL, "balanced"};
    state = p3ms_rnn(est, 3, bk, bkk, bnn, bii, bt, &family);
    OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, y, P3MS_N, 1, MOJOLEARN_DTYPE_I32, NULL, labels, steps, 0,
                NULL, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_member_free(family, state));
    /* a dict class_weight: refused on the C path in words (core/member_schema.mojo _unserved_text) */
    const char *dk[1] = {"class_weight"};
    int64_t dkk[1] = {MOJOLEARN_VALUE_DICT};
    double dnn[1] = {0};
    int64_t dii[1] = {2};
    const double dict[4] = {0, 1, 1.0, 2.0}; /* numeric keys 0, 1 then their weights */
    const double *dtt[1] = {dict};
    const char *dtx[1] = {NULL};
    int64_t refused = mojolearn_estimator_new_named(est, 1, dk, dkk, dnn, dii, dtx, dtt, &family, &state);
    if (refused == 0) {
        REFUSED(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, y, P3MS_N, 1, MOJOLEARN_DTYPE_I32, NULL, labels,
                         steps, 0, NULL, NULL, NULL, NULL, NULL, NULL), "LSTMClassifier(class_weight={0: 1, 1: 2}).fit");
        OK(mojolearn_member_free(family, state));
    }
    P3MS_EXPECT_PREFIX("NotImplementedError: mojolearn core C API: class_weight=");
}

static void p3ms_rnn_regressor_case(void) {
    const char *est = "LSTMRegressor";
    const int64_t steps = MOJOLEARN_X_STEPS(P3MS_D);
    int64_t family = -1;
    /* optimizer_options={'weight_decay': 0.1} */
    const char *ok_k[3] = {"max_epochs", "random_state", "optimizer_options"};
    int64_t ok_kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_DICT};
    double ok_nn[3] = {2, 0, 0};
    int64_t ok_ii[3] = {2, 0, 1};
    const char *ok_tx[3] = {NULL, NULL, "weight_decay"};
    const double wd[1] = {0.1};
    const double *ok_tt[3] = {NULL, NULL, wd};
    int64_t state = 0;
    OK(mojolearn_estimator_new_named(est, 3, ok_k, ok_kk, ok_nn, ok_ii, ok_tx, ok_tt, &family, &state));
    OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, MOJOLEARN_CONFORMANCE_Y, P3MS_N, 1, MOJOLEARN_DTYPE_F32,
                NULL, 0, steps, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    double n_iter = p3ms_attr_f64(est, state, "n_iter_");
    CHECK(p3ms_attr_size(est, state, "loss_curve_") == (int64_t)n_iter, "%s loss_curve_ of n_iter_ losses", est);
    REFUSED(mojolearn_estimator_attribute(est, state, "validation_loss_", NULL, 0, -1, &(int64_t){0}, &(int64_t){0},
                                          &(int64_t){0}), "validation_loss_ without validation");
    P3MS_EXPECT_PREFIX("AttributeError: 'LSTMRegressor' object has no attribute 'validation_loss_'");
    OK(mojolearn_member_free(family, state));
    /* optimizer_options={'foo': 1}: the door's words */
    const char *bad_tx[3] = {NULL, NULL, "foo"};
    const double one[1] = {1};
    const double *bad_tt[3] = {NULL, NULL, one};
    int64_t rc = mojolearn_estimator_new_named(est, 3, ok_k, ok_kk, ok_nn, ok_ii, bad_tx, bad_tt, &family, &state);
    if (rc == 0) {
        REFUSED(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, MOJOLEARN_CONFORMANCE_Y, P3MS_N, 1,
                         MOJOLEARN_DTYPE_F32, NULL, 0, steps, 0, NULL, NULL, NULL, NULL, NULL, NULL),
                "LSTMRegressor(optimizer_options={'foo': 1}).fit");
        OK(mojolearn_member_free(family, state));
    }
    EXPECT_TEXT("optimizer 'adam' takes no option(s) ['foo']; it takes ['betas', 'eps', 'weight_decay']");
    /* output='sequence': one target row per step (12 sequences x 3 steps) */
    const char *sk[3] = {"max_epochs", "random_state", "output"};
    int64_t skk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double snn[3] = {2, 0, 0};
    int64_t sii[3] = {2, 0, 0};
    const char *stx[3] = {NULL, NULL, "sequence"};
    state = p3ms_rnn(est, 3, sk, skk, snn, sii, stx, &family);
    float y_seq[P3MS_N * P3MS_D];
    for (int i = 0; i < P3MS_N * P3MS_D; i++) y_seq[i] = MOJOLEARN_CONFORMANCE_X[i];
    OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, y_seq, P3MS_N * P3MS_D, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                steps, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t out_rows = 0, out_cols = 0, out_dtype = -1;
    OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_PREDICT, 0, P3MS_N, P3MS_D, 0, &out_rows, &out_cols,
                                &out_dtype));
    CHECK(out_rows == P3MS_N && out_cols == P3MS_D, "%s(output='sequence') predict sized %lld x %lld, want %d x %d",
          est, (long long)out_rows, (long long)out_cols, P3MS_N, P3MS_D);
    float pred[P3MS_N * P3MS_D];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, P3MS_N, P3MS_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, pred, P3MS_N, P3MS_D, MOJOLEARN_DTYPE_F32,
                             steps, NULL));
    int finite = 1;
    for (int i = 0; i < P3MS_N * P3MS_D; i++) finite = finite && isfinite(pred[i]);
    CHECK(finite, "%s(output='sequence') predict is not finite", est);
    /* score: Python's R^2 over the flattened steps (bindings/xseq_neural_native_door.mojo xseq_rnn_sequence_score;
     * audit M-MLPSEQ, was refused): y one value per step; a y of one value per sequence is NumPy's reshape refusal.
     * Properties only: an R^2 is finite and at most 1. */
    double value = NAN;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, MOJOLEARN_CONFORMANCE_X, P3MS_N, P3MS_D,
                             MOJOLEARN_DTYPE_F32, y_seq, P3MS_N * P3MS_D, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL, 0,
                             0, 0, steps, &value));
    CHECK(isfinite(value) && value <= 1.0, "%s(output='sequence').score = %g, want a finite R^2 <= 1", est, value);
    REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, MOJOLEARN_CONFORMANCE_X, P3MS_N, P3MS_D,
                                  MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y, P3MS_N, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                                  0, NULL, 0, 0, 0, steps, &value), "per-step score with one y per sequence");
    EXPECT_TEXT("ValueError: cannot reshape array of size 12 into shape (36,)");
    /* the score's sample_weight per step (n T words) and per sequence (n words) */
    float w_steps[P3MS_N * P3MS_D];
    for (int i = 0; i < P3MS_N * P3MS_D; i++) w_steps[i] = 1.0f + (float)(i % 3);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, MOJOLEARN_CONFORMANCE_X, P3MS_N, P3MS_D,
                             MOJOLEARN_DTYPE_F32, y_seq, P3MS_N * P3MS_D, 1, MOJOLEARN_DTYPE_F32, w_steps,
                             P3MS_N * P3MS_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, steps, &value));
    CHECK(isfinite(value) && value <= 1.0, "%s per-step weighted score = %g", est, value);
    /* a refit with per-step sample weights as the C API's one vector of n T words (Python's (n, T)); was refused as a
     * bad shape (audit M-MLPSEQ) */
    OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_N, P3MS_D, MOJOLEARN_DTYPE_F32, y_seq,
                            P3MS_N * P3MS_D, 1, MOJOLEARN_DTYPE_F32, w_steps, P3MS_N * P3MS_D, MOJOLEARN_DTYPE_F32, 0,
                            steps, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_member_free(family, state));
}

static void p3ms_gru_case(void) {
    const char *est = "GRURegressor";
    const int64_t steps = MOJOLEARN_X_STEPS(P3MS_D);
    const char *k[2] = {"max_epochs", "random_state"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[2] = {2, 0};
    int64_t ii[2] = {2, 0};
    int64_t family = -1;
    int64_t state = p3ms_rnn(est, 2, k, kk, nn, ii, NULL, &family);
    float w[P3MS_N];
    for (int i = 0; i < P3MS_N; i++) w[i] = 1.0f + (float)(i % 2);
    OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, MOJOLEARN_CONFORMANCE_Y, P3MS_N, 1, MOJOLEARN_DTYPE_F32,
                w, 0, steps, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    float pred[P3MS_N];
    REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, P3MS_N, P3MS_D,
                                  MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, pred, P3MS_N, 1, MOJOLEARN_DTYPE_F32,
                                  steps | 2 /* the query 1 + 1: hidden_sequence */, NULL), "GRURegressor.hidden_sequence");
    P3MS_EXPECT_PREFIX("NotImplementedError: mojolearn core C API: hidden_sequence is not served yet");
    OK(mojolearn_member_free(family, state));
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
    OK(p3ms_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MS_D, MOJOLEARN_CONFORMANCE_Y_CODES, P3MS_N, 1,
                MOJOLEARN_DTYPE_I32, NULL, MOJOLEARN_CONFORMANCE_CLASSES, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t items = p3ms_items(est, state, "weights");
    CHECK(items >= 2 && items % 2 == 0, "%s weights: %lld arrays (a weight and a bias per layer)", est,
          (long long)items);
    p3ms_item_shape(est, state, "weights", 0, 1, 8); /* conv_channels (8,) x C 1 x k 1 x k 1 */
    p3ms_item_shape(est, state, "weights", 1, 1, 8); /* its bias */
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3mlpseq(void) {
    p3ms_mlp_regressor_case();
    p3ms_mlp_classifier_case();
    p3ms_rnn_classifier_case();
    p3ms_rnn_regressor_case();
    p3ms_gru_case();
    p3ms_cnn_case();
    printf("capi_smoke: p3mlpseq done\n");
}

#endif /* MOJOLEARN_SMOKE_P3MLPSEQ_H */

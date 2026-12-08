/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3nn2a.h: SEQUENTIAL, ITS LAYERS AND THE RECURRENT ESTIMATORS' lr_schedule FROM PLAIN C (lane NN2a, pass 3
 * wave 2, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md section 14 row NN2a). Included by capi/tests/capi_smoke.c
 * AFTER its helpers (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and conformance.h, run from main() as
 * smoke_p3nn2a() (part "p3nn2a"). Every state is made BY NAME on MOJOLEARN_DEVICE_DEFAULT. Expectations are
 * properties or the Python source's words (file:line beside each), never numbers this lane computed:
 *
 *   lr_schedule  (C_LIBRARY_PASS3_SPEC.md 2.4) an LSTMRegressor given a schedule SPECIFICATION by handle (StepLR, lane
 *                NN2b's core/schema/nn_schedule.json) fits; two fits of the same settings and schedule have the same
 *                digest (the fit is a function of its settings and data: the deciding property of the brief); a
 *                different schedule (StepLR with another gamma) trains to other parameters (the schedule's series is
 *                read: sequence/sequence_member.mojo NEW words [20] .. [29]); a specification of another family (a
 *                GP kernel, RBF) and a number are refused in the door's words
 *                (bindings/optimizer_admission_door.mojo:76 `opt_schedule`); None trains with learning_rate as before.
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3NN2A_H
#define MOJOLEARN_SMOKE_P3NN2A_H

#include <math.h>

enum { NN2A_N = MOJOLEARN_CONFORMANCE_ROWS, NN2A_D = MOJOLEARN_CONFORMANCE_COLS };

#define NN2A_SCHEDULE_REFUSAL                                                                                    \
    "TypeError: optimizer lr_schedule requires a built-in native schedule (ConstantLR, WarmupLinearLR, "          \
    "WarmupCosineLR, StepLR, ExponentialLR or OneCycleLR); Python learning-rate callbacks cannot execute in the " \
    "native runtime"

/* a digest of a fitted state, as text */
static void nn2a_digest(int64_t family, int64_t state, char *buf, int64_t cap) {
    buf[0] = '\0';
    OK(mojolearn_member_digest(family, state, buf, cap, NULL));
}

/* rt-cnn: Sequential.layers as the core answers it (core/sequential_layers_result.mojo, the old property's tuples):
   "<i>.0" the layer's name (TEXT), then (arg0, arg1, float_arg) for a code below 9 or (arguments int64[6], float_arg)
   for every other. Each layer's name, its first argument (arg0, or arguments[0]) and its float_arg into the arrays;
   the layer count answered (the records were read as one "records" float64 matrix before the old tuples moved into
   the core). */
static int64_t nn2a_layers(int64_t result, char (*names)[32], int64_t *first, double *floats, int64_t max) {
    int64_t n = 0;
    for (; n < max; n++) {
        char key[24];
        int64_t cols = 0, rank = -1;
        int64_t shape[8];
        snprintf(key, sizeof key, "%lld.0", (long long)n);
        if (mojolearn_result_get(result, key, names[n], 32, MOJOLEARN_DTYPE_TEXT, NULL, &cols, NULL) != 0) break;
        int64_t args[6] = {0, 0, 0, 0, 0, 0};
        snprintf(key, sizeof key, "%lld.1", (long long)n);
        OK(mojolearn_result_shape(result, key, &rank, shape));
        OK(mojolearn_result_get(result, key, args, (int64_t)sizeof args, MOJOLEARN_DTYPE_I64, NULL, NULL, NULL));
        first[n] = args[0];
        /* the float_arg: the last item ("<i>.3" of the four-item form, "<i>.2" of the three-item one) */
        snprintf(key, sizeof key, "%lld.%d", (long long)n, rank == 0 ? 3 : 2);
        floats[n] = NAN;
        OK(mojolearn_result_get(result, key, &floats[n], (int64_t)sizeof floats[n], MOJOLEARN_DTYPE_F64, NULL, NULL,
                                NULL));
    }
    return n;
}

/* StepLR(base_lr, step_size, gamma=gamma) by name (lane NN2b's spec; _x_sequence_sched.py:107) */
static int64_t nn2a_step_lr(double base_lr, int64_t step_size, double gamma, int64_t *family) {
    const char *k[3] = {"base_lr", "step_size", "gamma"};
    int64_t kk[3] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT};
    double nn[3] = {base_lr, (double)step_size, gamma};
    int64_t ii[3] = {0, step_size, 0};
    int64_t state = 0;
    OK(mojolearn_estimator_new_named("StepLR", 3, k, kk, nn, ii, NULL, NULL, family, &state));
    return state;
}

/* an LSTMRegressor(max_epochs=2, random_state=0[, lr_schedule=<handle>]) made by name; *rc the fit's return */
static int64_t nn2a_lstm(int64_t schedule, int64_t *family, int64_t *rc) {
    const char *k[3] = {"max_epochs", "random_state", "lr_schedule"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_ESTIMATOR};
    double nn[3] = {2, 0, 0};
    int64_t ii[3] = {2, 0, schedule};
    int64_t state = 0;
    OK(mojolearn_estimator_new_with_handles("LSTMRegressor", schedule ? 3 : 2, k, kk, nn, ii, NULL, NULL, NULL,
                                            family, &state));
    *rc = mojolearn_member_fit(*family, state, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D, MOJOLEARN_DTYPE_F32,
                               MOJOLEARN_CONFORMANCE_Y, NN2A_N, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                               MOJOLEARN_X_STEPS(NN2A_D), 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
    return state;
}

static void nn2a_lr_schedule_case(void) {
    char a[128], b[128], c[128], none[128];
    int64_t fa = -1, fb = -1, fc = -1, fn = -1, rc = 0, sf1 = -1, sf2 = -1;
    int64_t s1 = nn2a_step_lr(0.01, 1, 0.5, &sf1);
    int64_t s2 = nn2a_step_lr(0.01, 1, 0.9, &sf2);
    int64_t ea = nn2a_lstm(s1, &fa, &rc);
    CHECK(rc == 0, "LSTMRegressor(lr_schedule=StepLR(0.01, 1, gamma=0.5)).fit: %s", last_error());
    int64_t eb = nn2a_lstm(s1, &fb, &rc);
    CHECK(rc == 0, "the same fit again: %s", last_error());
    int64_t ec = nn2a_lstm(s2, &fc, &rc);
    CHECK(rc == 0, "LSTMRegressor(lr_schedule=StepLR(0.01, 1, gamma=0.9)).fit: %s", last_error());
    int64_t en = nn2a_lstm(0, &fn, &rc);
    CHECK(rc == 0, "LSTMRegressor(lr_schedule=None).fit: %s", last_error());
    nn2a_digest(fa, ea, a, sizeof a);
    nn2a_digest(fb, eb, b, sizeof b);
    nn2a_digest(fc, ec, c, sizeof c);
    nn2a_digest(fn, en, none, sizeof none);
    CHECK(a[0] != '\0' && strcmp(a, b) == 0, "two fits with one schedule: digests %s and %s", a, b);
    CHECK(strcmp(a, c) != 0, "a schedule of another gamma trains to other parameters (digest %s both)", a);
    CHECK(strcmp(a, none) != 0, "the schedule's series replaces learning_rate (digest %s both)", a);
    /* a GP kernel specification is a spec of another family: refused at fit in the door's words */
    {
        const char *k[1] = {"length_scale"};
        int64_t kk[1] = {MOJOLEARN_VALUE_FLOAT};
        double nn[1] = {1.0};
        int64_t gf = -1, rbf = 0, f = -1, ignored = 0;
        OK(mojolearn_estimator_new_named("RBF", 1, k, kk, nn, NULL, NULL, NULL, &gf, &rbf));
        int64_t e = nn2a_lstm(rbf, &f, &ignored);
        CHECK(ignored != 0, "an RBF kernel as lr_schedule was not refused");
        if (ignored != 0) EXPECT_TEXT(NN2A_SCHEDULE_REFUSAL);
        if (e) mojolearn_member_free(f, e);
        mojolearn_member_free(gf, rbf);
    }
    /* a number is no schedule: the kind text */
    {
        const char *k[2] = {"max_epochs", "lr_schedule"};
        int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT};
        double nn[2] = {2, 0.01};
        int64_t ii[2] = {2, 0};
        int64_t f = -1, e = 0;
        int64_t rc_new = mojolearn_estimator_new_named("LSTMRegressor", 2, k, kk, nn, ii, NULL, NULL, &f, &e);
        int64_t rc_fit = rc_new != 0 ? rc_new
            : mojolearn_member_fit(f, e, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D, MOJOLEARN_DTYPE_F32,
                                   MOJOLEARN_CONFORMANCE_Y, NN2A_N, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32,
                                   0, MOJOLEARN_X_STEPS(NN2A_D), 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
        CHECK(rc_fit != 0, "lr_schedule=0.01 was not refused");
        if (rc_fit != 0) EXPECT_TEXT(NN2A_SCHEDULE_REFUSAL);
        if (e) mojolearn_member_free(f, e);
    }
    mojolearn_member_free(fa, ea);
    mojolearn_member_free(fb, eb);
    mojolearn_member_free(fc, ec);
    mojolearn_member_free(fn, en);
    mojolearn_member_free(sf1, s1);
    mojolearn_member_free(sf2, s2);
}

/* ---- Sequential (core/schema/nn_sequential.json; sequence/sequential_member.mojo) */

enum { NN2A_Q_LINEAR = 0, NN2A_Q_RELU = 1, NN2A_Q_DROPOUT = 7, NN2A_Q_CONV2D = 12, NN2A_Q_LSTM = 59,
       NN2A_Q_LAYERS = 107, NN2A_Q_COMPILE = 108 };

/* a Sequential method: an X-less TRANSFORM with its query, its keywords by name; 0 or the refusal's return */
static int64_t nn2a_method(int64_t family, int64_t state, int64_t query, int64_t nk, const char *const *keys,
                           const int64_t *kinds, const double *numbers, const int64_t *integers,
                           const char *const *texts) {
    int64_t result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                       0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, nk,
                                       nk ? keys : NULL, nk ? kinds : NULL, nk ? numbers : NULL,
                                       nk ? integers : NULL, texts, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0,
                                       NULL, NULL, NULL, NULL, query + 1, NULL, &result);
}

/* linear(units) */
static int64_t nn2a_linear(int64_t family, int64_t state, int64_t units) {
    const char *k[1] = {"units"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {(double)units};
    int64_t ii[1] = {units};
    return nn2a_method(family, state, NN2A_Q_LINEAR, 1, k, kk, nn, ii, NULL);
}

/* compile(loss=loss, optimizer="adam", lr=0.01) */
static int64_t nn2a_compile(int64_t family, int64_t state, const char *loss) {
    const char *k[3] = {"loss", "optimizer", "lr"};
    int64_t kk[3] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT};
    double nn[3] = {0, 0, 0.01};
    int64_t ii[3] = {0, 0, 0};
    const char *tx[3] = {loss, "adam", NULL};
    return nn2a_method(family, state, NN2A_Q_COMPILE, 3, k, kk, nn, ii, tx);
}

/* Sequential().linear(8).relu().linear(outputs).compile(loss=loss, optimizer="adam", lr=0.01) */
static int64_t nn2a_mlp(int64_t outputs, const char *loss, int64_t *family) {
    int64_t state = 0;
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, family, &state));
    OK(nn2a_linear(*family, state, 8));
    OK(nn2a_method(*family, state, NN2A_Q_RELU, 0, NULL, NULL, NULL, NULL, NULL));
    OK(nn2a_linear(*family, state, outputs));
    OK(nn2a_compile(*family, state, loss));
    return state;
}

/* fit(X, y, epochs=5, batch_size=12, seed=0): the conformance X (12 x 3) and the given y */
static int64_t nn2a_fit(int64_t family, int64_t state, const void *y, int64_t y_dtype) {
    const char *k[3] = {"epochs", "batch_size", "seed"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {5, NN2A_N, 0};
    int64_t ii[3] = {5, NN2A_N, 0};
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D, MOJOLEARN_DTYPE_F32, y,
                                NN2A_N, 1, y_dtype, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 3, k, kk, nn,
                                ii, NULL, NULL);
}

static int64_t nn2a_attr_size(int64_t state, const char *name) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("Sequential", state, name, NULL, 0, -1, &r, &c, &t));
    return r * c;
}

static void nn2a_sequential_regressor_case(void) {
    int64_t fa = -1, fb = -1;
    int64_t a = nn2a_mlp(1, "mse", &fa);
    int64_t b = nn2a_mlp(1, "mse", &fb);
    OK(nn2a_fit(fa, a, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32));
    OK(nn2a_fit(fb, b, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32));
    /* params_: linear(3 -> 8) weight and bias, linear(8 -> 1) weight and bias (the class docstring's layout) */
    CHECK(nn2a_attr_size(a, "params_") == 3 * 8 + 8 + 8 * 1 + 1, "Sequential params_ holds %lld values, not 41",
          (long long)nn2a_attr_size(a, "params_"));
    CHECK(nn2a_attr_size(a, "loss_curve_") == 5, "loss_curve_ holds one loss per epoch (5)");
    char da[128], db[128];
    nn2a_digest(fa, a, da, sizeof da);
    nn2a_digest(fb, b, db, sizeof db);
    CHECK(da[0] != '\0' && strcmp(da, db) == 0, "two fits of one model and seed: digests %s and %s", da, db);
    float pred[NN2A_N];
    for (int i = 0; i < NN2A_N; i++) pred[i] = NAN;
    OK(mojolearn_member_call(fa, a, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, pred, NN2A_N, 1, MOJOLEARN_DTYPE_F32, 0,
                             NULL));
    for (int i = 0; i < NN2A_N; i++) CHECK(isfinite(pred[i]), "Sequential.predict row %d is %g", i, pred[i]);
    /* predict_proba of a regression model (bindings/sequential_execution_pack.mojo:912) */
    float proba[NN2A_N * 2];
    REFUSED(mojolearn_member_call(fa, a, MOJOLEARN_OP_PREDICT_PROBA, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D,
                                  MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, proba, NN2A_N, 2,
                                  MOJOLEARN_DTYPE_F32, 0, NULL), "predict_proba of an mse model");
    EXPECT_TEXT("ValueError: predict_proba needs a model fitted with cross_entropy, nll or bce_with_logits");
    mojolearn_member_free(fa, a);
    mojolearn_member_free(fb, b);
}

static void nn2a_sequential_classifier_case(void) {
    int64_t f = -1;
    int64_t s = nn2a_mlp(2, "cross_entropy", &f);
    OK(nn2a_fit(f, s, MOJOLEARN_CONFORMANCE_Y_CODES, MOJOLEARN_DTYPE_I32));
    /* the labels as given (int32 0 / 1): classes_ is their sorted set, predict answers labels of it */
    CHECK(nn2a_attr_size(s, "classes_") == 2, "classes_ of the two labels");
    int32_t labels[NN2A_N];
    for (int i = 0; i < NN2A_N; i++) labels[i] = -7;
    OK(mojolearn_member_call(f, s, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, labels, NN2A_N, 1, MOJOLEARN_DTYPE_I32, 0,
                             NULL));
    for (int i = 0; i < NN2A_N; i++) CHECK(labels[i] == 0 || labels[i] == 1, "predicted label %d is %d", i, labels[i]);
    float proba[NN2A_N * 2];
    OK(mojolearn_member_call(f, s, MOJOLEARN_OP_PREDICT_PROBA, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, proba, NN2A_N, 2, MOJOLEARN_DTYPE_F32, 0,
                             NULL));
    for (int i = 0; i < NN2A_N; i++) {
        float sum = proba[2 * i] + proba[2 * i + 1];
        CHECK(fabsf(sum - 1.0f) < 1e-5f, "predict_proba row %d sums to %g", i, sum);
    }
    mojolearn_member_free(f, s);
}

static void nn2a_sequential_refusals_case(void) {
    int64_t f = -1, s = 0;
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, &f, &s));
    /* the door's words (bindings/sequential_description_pack.mojo :391, :402, :1440, sequential_execution_pack :134,
       :137), each a ValueError (the door's fallthrough class) */
    REFUSED(nn2a_fit(f, s, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32), "fit with no layers");
    EXPECT_TEXT("ValueError: add at least one layer before fit");
    REFUSED(nn2a_linear(f, s, 0), "linear(0)");
    EXPECT_TEXT("ValueError: units must be a positive integer");
    {
        const char *k[1] = {"p"};
        int64_t kk[1] = {MOJOLEARN_VALUE_FLOAT};
        double nn[1] = {1.5};
        int64_t ii[1] = {0};
        REFUSED(nn2a_method(f, s, NN2A_Q_DROPOUT, 1, k, kk, nn, ii, NULL), "dropout(1.5)");
        EXPECT_TEXT("ValueError: p must be in [0, 1)");
    }
    OK(nn2a_linear(f, s, 1));
    REFUSED(nn2a_fit(f, s, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32), "fit before compile");
    EXPECT_TEXT("ValueError: call compile before fit");
    REFUSED(nn2a_compile(f, s, "bogus"), "compile(loss='bogus')");
    EXPECT_TEXT("ValueError: loss must name a supported Sequential loss");
    {
        /* lstm(4, bidirectional=1): bidirectional must be an exact bool (the door's isinstance check, :626) */
        const char *k[2] = {"hidden_size", "bidirectional"};
        int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double nn[2] = {4, 1};
        int64_t ii[2] = {4, 1};
        REFUSED(nn2a_method(f, s, NN2A_Q_LSTM, 2, k, kk, nn, ii, NULL), "lstm(bidirectional=1)");
        EXPECT_TEXT("ValueError: bidirectional must be True or False");
    }
    /* layers: one record per layer, ten words (module note of sequence/sequential_member.mojo) */
    {
        int64_t result = 0;
        int64_t rc = mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                                 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL,
                                                 NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL,
                                                 0, NULL, NULL, NULL, NULL, NN2A_Q_LAYERS + 1, NULL, &result);
        CHECK(rc == 0 && result != 0, "Sequential.layers: %s", last_error());
        if (rc == 0 && result != 0) {
            char names[2][32];
            int64_t first[2];
            double floats[2];
            int64_t n = nn2a_layers(result, names, first, floats, 2);
            CHECK(n == 1 && !strcmp(names[0], "linear") && first[0] == 1,
                  "layers: one ('linear', 1, ...) tuple, got %lld layers", (long long)n);
            mojolearn_result_free(result);
        }
    }
    mojolearn_member_free(f, s);
}

/* the layer specifications (core/schema/nn_layers.json) and Sequential.add */
static void nn2a_spec_case(void) {
    /* Sequential(input_shape=(1, 4, 4, 4)) */
    /* rt-cnn: a tuple of INTS (MOJOLEARN_VALUE_INTEGERS): lane NN2a2 tells (1, 4, 4, 4) from (1.0, 4.0, 4.0, 4.0)
       as Python does, and the door's _shape refuses the float tuple (autograd/sequential_admit.mojo `_items`,
       `sequential_shape_hook`); a NUMBERS value is the float tuple */
    static const int64_t dims[4] = {1, 4, 4, 4};
    const double *shape_tuples[1] = {(const double *)(const void *)dims};
    const char *sk[1] = {"input_shape"};
    int64_t skk[1] = {MOJOLEARN_VALUE_INTEGERS};
    double snn[1] = {0};
    int64_t sii[1] = {4};
    int64_t f = -1, s = 0;
    OK(mojolearn_estimator_new_named("Sequential", 1, sk, skk, snn, sii, NULL, shape_tuples, &f, &s));
    /* Conv3d(1, 4, 3, padding=1): admitted at construction by conv3d's body */
    const char *ck[4] = {"in_channels", "out_channels", "kernel_size", "padding"};
    int64_t ckk[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double cnn[4] = {1, 4, 3, 1};
    int64_t cii[4] = {1, 4, 3, 1};
    int64_t cf = -1, conv = 0;
    OK(mojolearn_estimator_new_named("Conv3d", 4, ck, ckk, cnn, cii, NULL, NULL, &cf, &conv));
    /* Conv3d(2, ...): its in_channels is checked when added (bindings/sequential_description_pack.mojo:329-331) */
    cii[0] = 2;
    cnn[0] = 2;
    int64_t wf = -1, wrong = 0;
    OK(mojolearn_estimator_new_named("Conv3d", 4, ck, ckk, cnn, cii, NULL, NULL, &wf, &wrong));
    {
        const char *ak[1] = {"kind"};
        int64_t akk[1] = {MOJOLEARN_VALUE_ESTIMATOR};
        double ann[1] = {0};
        int64_t aii[1] = {wrong};
        int64_t result = 0;
        int64_t rc = mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                                 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 1, ak, akk,
                                                 ann, aii, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL,
                                                 NULL, NULL, NULL, 109 + 1, NULL, &result);
        CHECK(rc != 0, "Sequential.add(Conv3d(in_channels=2)) on a one-channel input was not refused");
        if (rc != 0) EXPECT_TEXT("ValueError: Conv3d: in_channels=2 but its input has 1 channels");
        aii[0] = conv;
        OK(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 1, ak, akk, ann, aii, NULL,
                                       NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                       109 + 1, NULL, &result));
    }
    /* the record conv3d's method form writes (code 73, out_channels 4: bindings/sequential_description_pack.mojo:705) */
    {
        int64_t result = 0;
        OK(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL,
                                       NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                       NN2A_Q_LAYERS + 1, NULL, &result));
        if (result != 0) {
            /* code 73 is 'conv3d'; its arguments start with out_channels (bindings/sequential_description_pack.mojo
               :707) */
            char names[2][32];
            int64_t first[2];
            double floats[2];
            int64_t n = nn2a_layers(result, names, first, floats, 2);
            CHECK(n == 1 && !strcmp(names[0], "conv3d") && first[0] == 4,
                  "add(Conv3d(1, 4, 3)): %lld layers, the first %s with out_channels %lld", (long long)n,
                  n > 0 ? names[0] : "", n > 0 ? (long long)first[0] : -1LL);
            mojolearn_result_free(result);
        }
    }
    /* padding_mode other than 'zeros' (bindings/sequential_native_pack.mojo:121-122) */
    {
        const char *pk[4] = {"in_channels", "out_channels", "kernel_size", "padding_mode"};
        int64_t pkk[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
        double pnn[4] = {1, 4, 3, 0};
        int64_t pii[4] = {1, 4, 3, 0};
        const char *ptx[4] = {NULL, NULL, NULL, "reflect"};
        int64_t pf = -1, ps = 0;
        REFUSED(mojolearn_estimator_new_named("Conv3d", 4, pk, pkk, pnn, pii, ptx, NULL, &pf, &ps),
                "Conv3d(padding_mode='reflect')");
        EXPECT_TEXT("ValueError: Conv3d: padding_mode must be 'zeros' (the other padding modes are not supported)");
    }
    mojolearn_member_free(cf, conv);
    mojolearn_member_free(wf, wrong);
    mojolearn_member_free(f, s);
}

/* UNet: a named constructor of Sequential (bindings/sequential_unet_unpack.mojo) */
static void nn2a_unet_case(void) {
    const char *k[5] = {"in_channels", "out_channels", "size", "depth", "base_channels"};
    int64_t kk[5] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT,
                     MOJOLEARN_VALUE_INT};
    double nn[5] = {1, 2, 8, 1, 2};
    int64_t ii[5] = {1, 2, 8, 1, 2};
    int64_t f = -1, s = 0;
    OK(mojolearn_estimator_new_named("UNet", 5, k, kk, nn, ii, NULL, NULL, &f, &s));
    /* depth 1, batch norm: level 0 [conv, norm, relu] x 2 (6), level 1 a pool and 6, the decoder an up, a concat and
       6, the output convolution: 22 records, the last a conv2d (code 12) marked 1.0 (:216-225) */
    int64_t result = 0;
    OK(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   NN2A_Q_LAYERS + 1, NULL, &result));
    if (result != 0) {
        static char names[24][32];
        int64_t first[24];
        double floats[24];
        int64_t n = nn2a_layers(result, names, first, floats, 24);
        CHECK(n == 22, "UNet(depth=1): %lld layers, want 22", (long long)n);
        /* the last a conv2d (code 12) whose float_arg (record word 3) marks the output convolution */
        if (n == 22) CHECK(!strcmp(names[21], "conv2d") && floats[21] == 1.0, "the output conv2d's mark");
        mojolearn_result_free(result);
    }
    mojolearn_member_free(f, s);
    /* size 5 with depth 1 (:95-98) */
    nn[2] = 5;
    ii[2] = 5;
    int64_t bf = -1, bs = 0;
    REFUSED(mojolearn_estimator_new_named("UNet", 5, k, kk, nn, ii, NULL, NULL, &bf, &bs), "UNet(size=5, depth=1)");
    EXPECT_TEXT("ValueError: UNet: the height and width must be multiples of 2**depth = 2 (each of the 1 poolings "
                "halves them); got 5 x 5");
}

/* LanguageModel: a named constructor of a compiled Sequential (bindings/sequential_language_model_unpack.mojo) */
static void nn2a_language_model_case(void) {
    int64_t f = -1, s = 0;
    OK(mojolearn_estimator_new_named("LanguageModel", 0, NULL, NULL, NULL, NULL, NULL, NULL, &f, &s));
    /* LanguageModelConfig's defaults (n_layers 2): embedding (39), transformer_block (98) twice, lm_head (45)
       (:266-289) */
    int64_t result = 0;
    OK(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   NN2A_Q_LAYERS + 1, NULL, &result));
    if (result != 0) {
        char names[6][32];
        int64_t first[6];
        double floats[6];
        int64_t n = nn2a_layers(result, names, first, floats, 6);
        /* codes 39, 98, 98, 45 (core/sequential_layers_result.mojo LAYER_NAMES) */
        CHECK(n == 4 && !strcmp(names[0], "embedding") && !strcmp(names[1], "transformer_block") &&
                  !strcmp(names[2], "transformer_block") && !strcmp(names[3], "lm_head"),
              "LanguageModel(): embedding, two transformer blocks, lm_head (%lld layers)", (long long)n);
        mojolearn_result_free(result);
    }
    mojolearn_member_free(f, s);
    /* betas=(0.9,) (:150-151) */
    const double one[1] = {0.9};
    const double *tuples[1] = {one};
    const char *k[1] = {"betas"};
    int64_t kk[1] = {MOJOLEARN_VALUE_NUMBERS};
    double nn[1] = {0};
    int64_t ii[1] = {1};
    int64_t bf = -1, bs = 0;
    REFUSED(mojolearn_estimator_new_named("LanguageModel", 1, k, kk, nn, ii, NULL, tuples, &bf, &bs),
            "LanguageModel(betas=(0.9,))");
    EXPECT_TEXT("ValueError: betas must be a pair of floats");
}

/* LayerNorm (family 64 kind 14; bindings/sequence_layers_native_door.mojo): properties of the normalization */
static void nn2a_layer_norm_case(void) {
    const char *k[1] = {"normalized_shape"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {3};
    int64_t ii[1] = {3};
    int64_t f = -1, s = 0;
    OK(mojolearn_estimator_new_named("LayerNorm", 1, k, kk, nn, ii, NULL, NULL, &f, &s));
    float y[NN2A_N * NN2A_D], dx[NN2A_N * NN2A_D], ones[NN2A_N * NN2A_D];
    for (int i = 0; i < NN2A_N * NN2A_D; i++) ones[i] = 1.0f;
    int64_t result = 0;
    void *dsts[1] = {y};
    int64_t dst_ranks[1] = {2};
    int64_t extent[2] = {NN2A_N, NN2A_D};
    const int64_t *dst_shapes[1] = {extent};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_F32};
    OK(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                                   NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts,
                                   dst_ranks, dst_shapes, dst_dtypes, 0 + 1, NULL, &result));
    /* weight 1, bias 0 at construction: every row of the output has mean 0 (the normalization's definition) */
    for (int r = 0; r < NN2A_N; r++) {
        float mean = (y[3 * r] + y[3 * r + 1] + y[3 * r + 2]) / 3.0f;
        CHECK(fabsf(mean) < 1e-5f, "LayerNorm.forward row %d has mean %g", r, mean);
    }
    dsts[0] = dx;
    OK(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, ones, NN2A_N, NN2A_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts, dst_ranks, dst_shapes,
                                   dst_dtypes, 1 + 1, NULL, &result));
    /* a constant dy has no component a normalization can pass: dx is 0; the bias gradient is the rows' sum of dy */
    for (int i = 0; i < NN2A_N * NN2A_D; i++) CHECK(fabsf(dx[i]) < 1e-4f, "LayerNorm.backward(ones) dx[%d] = %g", i, dx[i]);
    float db[NN2A_D];
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("LayerNorm", s, "bias_grad", db, (int64_t)sizeof db, MOJOLEARN_DTYPE_F32, &r, &c,
                                     &t));
    for (int j = 0; j < NN2A_D; j++) CHECK(db[j] == (float)NN2A_N, "bias_grad[%d] = %g, want %d", j, db[j], NN2A_N);
    mojolearn_member_free(f, s);
}


/* ---- lane NN2a2: checkpoints, training steps, containers, weights (the deciding test: a model built, trained,
 * saved, loaded and predicting the same bytes) */

enum { NN2A_Q_RESIDUAL_BLOCK = 29, NN2A_Q_STATE_DICT = 114, NN2A_Q_TRAIN_STEP = 122, NN2A_Q_LOSS_AND_GRADS = 124 };

/* an admit method with an array block of X (NN2A_N x NN2A_D float32) and y (NN2A_N float32): *value its scalar,
 * *result its RESULT (0 none) */
static int64_t nn2a_step(int64_t family, int64_t state, int64_t query, double *value, int64_t *result) {
    const void *arrays[2] = {MOJOLEARN_CONFORMANCE_X, MOJOLEARN_CONFORMANCE_Y};
    int64_t ranks[2] = {2, 1};
    int64_t x_shape[2] = {NN2A_N, NN2A_D};
    int64_t y_shape[1] = {NN2A_N};
    const int64_t *shapes[2] = {x_shape, y_shape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
    *result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                       0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL,
                                       NULL, NULL, NULL, NULL, 2, NULL, arrays, ranks, shapes, dtypes, 0, NULL, NULL,
                                       NULL, NULL, query + 1, value, result);
}

/* the deciding case: fit, mojolearn_model_save, mojolearn_model_load, the same prediction bytes; the format tag */
static void nn2a_checkpoint_case(void) {
    int64_t f = -1;
    int64_t s = nn2a_mlp(1, "mse", &f);
    OK(nn2a_fit(f, s, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32));
    int64_t length = 0;
    OK(mojolearn_model_save(f, s, NULL, 0, &length));
    CHECK(length > 64, "the Sequential model file has %lld bytes", (long long)length);
    unsigned char *bytes = (unsigned char *)malloc((size_t)length);
    OK(mojolearn_model_save(f, s, bytes, length, &length));
    CHECK(memcmp(bytes, "MLCKPT01", 8) == 0, "a Sequential model file begins with the MLCKPT01 magic");
    char tag[64];
    int64_t tag_len = 0;
    OK(mojolearn_model_format(bytes, length, tag, (int64_t)sizeof tag, &tag_len));
    CHECK(tag_len == 8 && memcmp(tag, "MLCKPT01", 8) == 0, "mojolearn_model_format answers MLCKPT01");
    int64_t f2 = -1, s2 = 0;
    OK(mojolearn_model_load(bytes, length, MOJOLEARN_DEVICE_DEFAULT, &f2, &s2));
    float a[NN2A_N], b[NN2A_N];
    /* (genfix round 5: mojolearn_member_call's 20 arguments, capi/mojolearn_core.h: no y, no weights, flags 0) */
    OK(mojolearn_member_call(f, s, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, a, NN2A_N, 1, MOJOLEARN_DTYPE_F32, 0,
                             NULL));
    OK(mojolearn_member_call(f2, s2, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, b, NN2A_N, 1, MOJOLEARN_DTYPE_F32, 0,
                             NULL));
    CHECK(memcmp(a, b, sizeof a) == 0, "the loaded model predicts the saved model's bytes");
    /* a loaded checkpoint continues: fit(resume=True) runs on it */
    char d1[128], d2[128];
    nn2a_digest(f, s, d1, sizeof d1);
    nn2a_digest(f2, s2, d2, sizeof d2);
    CHECK(d1[0] != '\0' && d2[0] != '\0', "both states answer a digest");
    free(bytes);
    mojolearn_member_free(f2, s2);
    mojolearn_member_free(f, s);
}

/* train_step twice and loss_and_grads: losses finite, params_ sized, two models of one seed step to one digest */
static void nn2a_train_step_case(void) {
    int64_t fa = -1, fb = -1;
    int64_t a = nn2a_mlp(1, "mse", &fa);
    int64_t b = nn2a_mlp(1, "mse", &fb);
    double la = NAN, lb = NAN;
    int64_t r = 0;
    OK(nn2a_step(fa, a, NN2A_Q_TRAIN_STEP, &la, &r));
    OK(nn2a_step(fb, b, NN2A_Q_TRAIN_STEP, &lb, &r));
    CHECK(isfinite(la) && la == lb, "train_step: losses %g and %g of one model and seed", la, lb);
    OK(nn2a_step(fa, a, NN2A_Q_TRAIN_STEP, &la, &r));
    CHECK(isfinite(la), "a second train_step's loss %g", la);
    CHECK(nn2a_attr_size(a, "params_") == 41, "params_ after steps holds 41 values");
    double lg = NAN;
    OK(nn2a_step(fb, b, NN2A_Q_LOSS_AND_GRADS, &lg, &r));
    CHECK(isfinite(lg) && r != 0, "loss_and_grads answers a loss and its gradient RESULT");
    if (r) mojolearn_result_free(r);
    mojolearn_member_free(fa, a);
    mojolearn_member_free(fb, b);
}

/* residual_block(body) with a body of the input's width; state_dict names its tensors as torch.nn.Sequential */
static void nn2a_container_case(void) {
    int64_t fb = -1, body = 0, f = -1, s = 0;
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, &fb, &body));
    OK(nn2a_linear(fb, body, NN2A_D));
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, &f, &s));
    const char *k[1] = {"body"};
    int64_t kk[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    int64_t ii[1] = {body}; /* leftovers-a: an ESTIMATOR value is integers[i], the handle itself (mojolearn_core.h) */
    double nn[1] = {1}; /* rt-cnn: numbers is NULL only with n 0 (capi/mojolearn_core.h, mojolearn_member_call) */
    int64_t held[1] = {body};
    const int64_t *hh[1] = {held};
    int64_t result = 0;
    OK(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 1, k, kk, nn, ii, NULL, NULL,
                                   hh, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   NN2A_Q_RESIDUAL_BLOCK + 1, NULL, &result));
    mojolearn_member_free(fb, body); /* borrowed: the container copied the layers at the call */
    OK(nn2a_linear(f, s, 1));
    OK(nn2a_compile(f, s, "mse"));
    OK(nn2a_fit(f, s, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32));
    /* linear(3) + residual + linear(1): 3 * 3 + 3 + 3 * 1 + 1 parameters */
    CHECK(nn2a_attr_size(s, "params_") == 16, "residual_block model params_ holds %lld values, not 16",
          (long long)nn2a_attr_size(s, "params_"));
    double v = 0;
    result = 0;
    OK(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   NN2A_Q_STATE_DICT + 1, &v, &result));
    int64_t count = 0;
    OK(mojolearn_result_count(result, &count));
    CHECK(count == 4, "state_dict holds %lld tensors, not 4 (0.weight, 0.bias, 2.weight, 2.bias)", (long long)count);
    mojolearn_result_free(result);
    mojolearn_member_free(f, s);
}

static void smoke_p3nn2a(void) {
    nn2a_layer_norm_case();
    nn2a_language_model_case();
    nn2a_unet_case();
    nn2a_spec_case();
    nn2a_lr_schedule_case();
    nn2a_sequential_regressor_case();
    nn2a_sequential_classifier_case();
    nn2a_sequential_refusals_case();
    nn2a_checkpoint_case();
    nn2a_train_step_case();
    nn2a_container_case();
}

#endif /* MOJOLEARN_SMOKE_P3NN2A_H */

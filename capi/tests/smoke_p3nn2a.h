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

static void smoke_p3nn2a(void) {
    nn2a_lr_schedule_case();
}

#endif /* MOJOLEARN_SMOKE_P3NN2A_H */

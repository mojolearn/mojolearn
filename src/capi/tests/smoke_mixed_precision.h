/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_mixed_precision.h: Sequential.compile(autocast=, grad_scaler=, init_scale=, growth_factor=, backoff_factor=,
 * growth_interval=) FROM PLAIN C (lane mixed-precision, 2026-12-07; autograd/amp.mojo). Included by
 * capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK, EXPECT_TEXT, last_error) and conformance.h, run from main()
 * as smoke_mixed_precision() (part "mixed_precision"). Every state is made BY NAME on MOJOLEARN_DEVICE_DEFAULT.
 *
 * Lane csmoke2-a (2026-12-09): autocast='float32', the identical library's autocast refusal, the scaler alone (sgd,
 * adam, lamb, adadelta), and the fast library's growth / conformance row / tracker / skip / autocast alone / lamb and
 * adadelta under the scaler / growth_factor and backoff_factor refusals moved to member_cases_csmoke_a.json
 * (mixed_precision_*; C recoverable at 830ccb6d3b). What stays here, WAITING on a member case form (FORM NEEDED: a
 * refusal on a column the column words do not name): nadam, radam and adafactor with the scaler make their step
 * scalars in float64 on the device, so an Apple GPU or an identical library's GPU refuses them in their words while
 * the host column and the CUDA / HIP fast columns train them (scale 1024 x 2^5 = 32768, the tracker 0).
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_MIXED_PRECISION_H
#define MOJOLEARN_SMOKE_MIXED_PRECISION_H

#include <math.h>

enum { MP_N = MOJOLEARN_CONFORMANCE_ROWS, MP_D = MOJOLEARN_CONFORMANCE_COLS, MP_Q_LINEAR = 0, MP_Q_RELU = 1,
       MP_Q_COMPILE = 108 };

#define MP_FLOAT64_REFUSAL                                                                                       \
    "NotImplementedError: grad_scaler with nadam, radam or adafactor computes their step scalars in float64 on " \
    "the device, which this build's GPU path does not; choose another optimizer or grad_scaler=False"

static int64_t mp_method(int64_t family, int64_t state, int64_t query, int64_t nk, const char *const *keys,
                         const int64_t *kinds, const double *numbers, const int64_t *integers,
                         const char *const *texts) {
    int64_t result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                       0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, nk,
                                       nk ? keys : NULL, nk ? kinds : NULL, nk ? numbers : NULL,
                                       nk ? integers : NULL, texts, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0,
                                       NULL, NULL, NULL, NULL, query + 1, NULL, &result);
}

/* Sequential().linear(8).relu().linear(1) */
static int64_t mp_model(int64_t *family) {
    int64_t state = 0;
    const char *k[1] = {"units"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double n8[1] = {8}, n1[1] = {1};
    int64_t i8[1] = {8}, i1[1] = {1};
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, family, &state));
    OK(mp_method(*family, state, MP_Q_LINEAR, 1, k, kk, n8, i8, NULL));
    OK(mp_method(*family, state, MP_Q_RELU, 0, NULL, NULL, NULL, NULL, NULL));
    OK(mp_method(*family, state, MP_Q_LINEAR, 1, k, kk, n1, i1, NULL));
    return state;
}

/* compile(loss="mse", optimizer=optimizer, lr=0.01, autocast=autocast, grad_scaler=True, init_scale=1024,
   growth_factor=2, backoff_factor=0.5, growth_interval=1) */
static int64_t mp_compile(int64_t family, int64_t state, const char *optimizer, const char *autocast) {
    const char *k[9] = {"loss", "optimizer", "lr", "autocast", "grad_scaler", "init_scale", "growth_factor",
                        "backoff_factor", "growth_interval"};
    int64_t kk[9] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT,
                     autocast ? MOJOLEARN_VALUE_TEXT : MOJOLEARN_VALUE_NONE, MOJOLEARN_VALUE_BOOL,
                     MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT};
    double nn[9] = {0, 0, 0.01, 0, 1, 1024.0, 2.0, 0.5, 1};
    int64_t ii[9] = {0, 0, 0, 0, 1, 0, 0, 0, 1};
    const char *tx[9] = {"mse", optimizer, NULL, autocast, NULL, NULL, NULL, NULL, NULL};
    return mp_method(family, state, MP_Q_COMPILE, 9, k, kk, nn, ii, tx);
}

/* fit(X, y, epochs=5, batch_size=12, seed=0) */
static int64_t mp_fit(int64_t family, int64_t state) {
    const char *k[3] = {"epochs", "batch_size", "seed"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {5, MP_N, 0};
    int64_t ii[3] = {5, MP_N, 0};
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, MP_N, MP_D, MOJOLEARN_DTYPE_F32,
                                MOJOLEARN_CONFORMANCE_Y, MP_N, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                                0, 0, NULL, 0, 0, 0, 3, k, kk, nn, ii, NULL, NULL);
}

/* grad_scaler_state_ is [32768, 2, 0.5, 1, 0] (five finite steps at growth_interval 1) */
static void mp_expect_grown(int64_t state, const char *what) {
    double s[5];
    int64_t r = 0, c = 0, t = -1;
    for (int i = 0; i < 5; i++) s[i] = NAN;
    OK(mojolearn_estimator_attribute("Sequential", state, "grad_scaler_state_", s, 5 * (int64_t)sizeof(double),
                                     MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(r * c == 5 && s[0] == 32768.0 && s[1] == 2.0 && s[2] == 0.5 && s[3] == 1.0 && s[4] == 0.0,
          "%s: grad_scaler_state_ [%g, %g, %g, %g, %g], want [32768, 2, 0.5, 1, 0]", what, s[0], s[1], s[2], s[3],
          s[4]);
}

/* nadam, radam, adafactor with the scaler (autocast None in every library; bfloat16 in a fast one): trained, or
   refused in MP_FLOAT64_REFUSAL's words */
static void mp_float64_scalars(const char *autocast) {
    const char *opts[3] = {"nadam", "radam", "adafactor"};
    for (int o = 0; o < 3; o++) {
        int64_t f = -1;
        int64_t s = mp_model(&f);
        int64_t rc = mp_compile(f, s, opts[o], autocast);
        if (rc == 0) rc = mp_fit(f, s);
        if (rc != 0) {
            EXPECT_TEXT(MP_FLOAT64_REFUSAL);
        } else {
            mp_expect_grown(s, opts[o]);
        }
        mojolearn_member_free(f, s);
    }
}

static void smoke_mixed_precision(void) {
    int64_t device = -1, vendor = -1, mode = -1;
    OK(mojolearn_core_column(&device, &vendor, &mode));
    mp_float64_scalars(NULL);
    if (mode == MOJOLEARN_MODE_FAST) mp_float64_scalars("bfloat16");
}

#endif /* MOJOLEARN_SMOKE_MIXED_PRECISION_H */

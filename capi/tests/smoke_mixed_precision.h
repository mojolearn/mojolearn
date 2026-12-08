/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_mixed_precision.h: Sequential.compile(autocast=, grad_scaler=, init_scale=, growth_factor=, backoff_factor=,
 * growth_interval=) FROM PLAIN C (lane mixed-precision, 2026-12-07; autograd/amp.mojo). Included by
 * capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and conformance.h, run from
 * main() as smoke_mixed_precision() (part "mixed_precision"). Every state is made BY NAME on MOJOLEARN_DEVICE_DEFAULT.
 *
 * In every library grad_scaler WITHOUT autocast trains (amp-fix, 2026-12-08: mp_scaler_alone). In an identical
 * library (the CPU column, every identical GPU library) compile then refuses autocast in the fast-mode words and the
 * part ends there. In a fast library the expectations are the reference's rules, derived by hand
 * (torch.amp.GradScaler; the conformance fixture is 12 rows, one batch of 12 a step, five epochs: five optimizer steps):
 *
 *   growth   autocast='bfloat16', grad_scaler=True, init_scale=1024, growth_interval=1: every step of this small
 *            model is finite (bfloat16 keeps float32's range), so every update grows the scale: 1024 * 2^5 = 32768,
 *            the tracker 0; grad_scaler_state_ = [32768, 2, 0.5, 1, 0].
 *   tracker  the same with growth_interval=2000 (the default): no growth in five steps: [1024, 2, 0.5, 2000, 5].
 *   skip     autocast='float16', init_scale=2^126: the scaled output gradient (about 2^126 times a value of order 1)
 *            overflows float16 at the cast of the Linear output, so every step is skipped and backs off once:
 *            2^126 * 0.5^5 = 2^121, the tracker 0; the parameters stay finite.
 *   every    (lane mixed-precision2) lamb, nadam, radam, adadelta and adafactor with the scaler: the same five finite
 *            steps grow the scale to 32768 (their step counters are the device's now); adafactor under autocast.
 *   row      (genfix5) the fast-only conformance row: Sequential's conformance lane model, sgd, bfloat16, the scaler at
 *            growth_interval=1, fitted as that lane (2 epochs of one batch): two finite steps, 65536 * 2^2 = 262144.
 *   refusals autocast='float32' (both libraries, before the mode check); growth_factor=1.0 and backoff_factor=1.0 in
 *            torch's words.
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_MIXED_PRECISION_H
#define MOJOLEARN_SMOKE_MIXED_PRECISION_H

#include <math.h>

enum { MP_N = MOJOLEARN_CONFORMANCE_ROWS, MP_D = MOJOLEARN_CONFORMANCE_COLS, MP_Q_LINEAR = 0, MP_Q_RELU = 1,
       MP_Q_COMPILE = 108 };

/* amp-fix (2026-12-08, THE IDENTICAL-BUILD RULE, autograd/amp_words.mojo nn_amp_admit_build): autocast alone is
   fast-mode training; the scaler without autocast trains in every library */
#define MP_FAST_REFUSAL                                                                                         \
    "ValueError: autocast is fast-mode training: float16 and bfloat16 products do not give float32's bits, so " \
    "the identical build does not train with it; use the fast build, or grad_scaler alone"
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

/* compile(loss="mse", optimizer=optimizer, lr=0.01, autocast=autocast, grad_scaler=scaler, init_scale=init,
   growth_factor=growth, backoff_factor=backoff, growth_interval=interval) */
static int64_t mp_compile(int64_t family, int64_t state, const char *optimizer, const char *autocast, int scaler,
                          double init, double growth, double backoff, int64_t interval) {
    const char *k[9] = {"loss", "optimizer", "lr", "autocast", "grad_scaler", "init_scale", "growth_factor",
                        "backoff_factor", "growth_interval"};
    int64_t kk[9] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT,
                     autocast ? MOJOLEARN_VALUE_TEXT : MOJOLEARN_VALUE_NONE, MOJOLEARN_VALUE_BOOL,
                     MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT};
    double nn[9] = {0, 0, 0.01, 0, scaler ? 1 : 0, init, growth, backoff, (double)interval};
    int64_t ii[9] = {0, 0, 0, 0, scaler ? 1 : 0, 0, 0, 0, interval};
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

/* grad_scaler_state_ (five float64: scale, growth_factor, backoff_factor, growth_interval, growth tracker) */
static void mp_state(int64_t state, double out[5]) {
    int64_t r = 0, c = 0, t = -1;
    for (int i = 0; i < 5; i++) out[i] = NAN;
    OK(mojolearn_estimator_attribute("Sequential", state, "grad_scaler_state_", out, 5 * (int64_t)sizeof(double),
                                     MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(r * c == 5, "grad_scaler_state_ holds %lld values, not 5", (long long)(r * c));
}

static void mp_expect_state(int64_t state, double scale, double interval, double tracker, const char *what) {
    double s[5];
    mp_state(state, s);
    CHECK(s[0] == scale && s[1] == 2.0 && s[2] == 0.5 && s[3] == interval && s[4] == tracker,
          "%s: grad_scaler_state_ [%g, %g, %g, %g, %g], want [%g, 2, 0.5, %g, %g]", what, s[0], s[1], s[2], s[3],
          s[4], scale, interval, tracker);
}

/* genfix5 (mixed-precision WIRING 3, the FAST-ONLY CONFORMANCE ROW): Sequential's conformance lane model
   (core/schema/nn_sequential.json conformance_verify: linear(4), relu, linear(1), mse, sgd lr 0.01) compiled with
   autocast='bfloat16', grad_scaler=True, growth_interval=1 and fitted as that lane fits (epochs 2, batch_size 12, seed
   0): it succeeds in a fast library, and its two steps are finite (bfloat16 keeps float32's range; the scaled
   gradients are of order 2^16 x 10^2), so each update grows the default init_scale: 65536 * 2^2 = 262144, the tracker
   0. The core verify has no fast lane by design (core/core_verify.mojo `verify_ready`: a fast library has no reference)
   and the estimator conformance cases have no mode column, so the row is replayed here, in the fast library only. */
static void mp_conformance_row(void) {
    int64_t f = -1, s = 0;
    const char *k[1] = {"units"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double n4[1] = {4}, n1[1] = {1};
    int64_t i4[1] = {4}, i1[1] = {1};
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, &f, &s));
    OK(mp_method(f, s, MP_Q_LINEAR, 1, k, kk, n4, i4, NULL));
    OK(mp_method(f, s, MP_Q_RELU, 0, NULL, NULL, NULL, NULL, NULL));
    OK(mp_method(f, s, MP_Q_LINEAR, 1, k, kk, n1, i1, NULL));
    OK(mp_compile(f, s, "sgd", "bfloat16", 1, 65536.0, 2.0, 0.5, 1));
    const char *fk[3] = {"epochs", "batch_size", "seed"};
    int64_t fkk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double fn[3] = {2, 12, 0};
    int64_t fi[3] = {2, 12, 0};
    OK(mojolearn_member_fit(f, s, MOJOLEARN_CONFORMANCE_X, MP_N, MP_D, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y,
                            MP_N, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 3, fk,
                            fkk, fn, fi, NULL, NULL));
    mp_expect_state(s, 262144.0, 1.0, 0.0, "the fast-only conformance row (sgd, bfloat16, growth_interval=1)");
    mojolearn_member_free(f, s);
}

/* amp-fix (2026-12-08): grad_scaler WITHOUT autocast, in EVERY library (identical too: float32 arithmetic, a
   power-of-two scale, a deterministic skip rule). The model's five float32 steps are finite, so growth_interval=1
   grows 1024 to 1024 * 2^5 = 32768, the tracker 0, for every optimizer. nadam, radam and adafactor make their step
   scalars in float64 on the device: an Apple GPU and an identical library's GPU refuse them in their words (the host
   column trains them). */
static void mp_scaler_alone(void) {
    const char *opts[7] = {"sgd", "adam", "lamb", "adadelta", "nadam", "radam", "adafactor"};
    for (int o = 0; o < 7; o++) {
        int64_t f = -1;
        int64_t s = mp_model(&f);
        OK(mp_compile(f, s, opts[o], NULL, 1, 1024.0, 2.0, 0.5, 1));
        int64_t rc = mp_fit(f, s);
        if (o >= 4 && rc != 0) {
            EXPECT_TEXT(MP_FLOAT64_REFUSAL);
            mojolearn_member_free(f, s);
            continue;
        }
        CHECK(rc == 0, "grad_scaler without autocast, %s: fit refused (%s)", opts[o], last_error());
        mp_expect_state(s, 32768.0, 1.0, 0.0, opts[o]);
        mojolearn_member_free(f, s);
    }
}

static void smoke_mixed_precision(void) {
    int64_t f = -1;
    int64_t s = mp_model(&f);
    /* the dtype is checked before the mode (both libraries) */
    REFUSED(mp_compile(f, s, "adam", "float32", 0, 65536.0, 2.0, 0.5, 2000), "autocast='float32'");
    EXPECT_TEXT("ValueError: autocast must be None, 'float16' or 'bfloat16'");
    /* the scaler alone trains in both libraries (amp-fix) */
    mp_scaler_alone();
    int64_t rc = mp_compile(f, s, "adam", "bfloat16", 1, 1024.0, 2.0, 0.5, 1);
    if (rc != 0) {
        /* an identical library: autocast is fast-mode training */
        EXPECT_TEXT(MP_FAST_REFUSAL);
        mojolearn_member_free(f, s);
        return;
    }
    /* growth: five finite steps at growth_interval 1 */
    OK(mp_fit(f, s));
    mp_expect_state(s, 32768.0, 1.0, 0.0, "bfloat16, growth_interval=1");
    mojolearn_member_free(f, s);

    /* the fast-only conformance row (genfix5) */
    mp_conformance_row();

    /* tracker: no growth before the interval */
    s = mp_model(&f);
    OK(mp_compile(f, s, "adam", "bfloat16", 1, 1024.0, 2.0, 0.5, 2000));
    OK(mp_fit(f, s));
    mp_expect_state(s, 1024.0, 2000.0, 5.0, "bfloat16, growth_interval=2000");
    mojolearn_member_free(f, s);

    /* skip: float16 overflow at 2^126, five skipped steps */
    s = mp_model(&f);
    OK(mp_compile(f, s, "sgd", "float16", 1, ldexp(1.0, 126), 2.0, 0.5, 2000));
    OK(mp_fit(f, s));
    mp_expect_state(s, ldexp(1.0, 121), 2000.0, 0.0, "float16, init_scale=2^126");
    float pred[MP_N];
    for (int i = 0; i < MP_N; i++) pred[i] = NAN;
    OK(mojolearn_member_call(f, s, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, MP_N, MP_D, MOJOLEARN_DTYPE_F32,
                             NULL, 0, 0, 0, NULL, 0, 0, pred, MP_N, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    for (int i = 0; i < MP_N; i++) CHECK(isfinite(pred[i]), "skipped steps left row %d at %g", i, pred[i]);
    mojolearn_member_free(f, s);

    /* autocast alone (bfloat16, no scaler) trains every optimizer of the instance, lamb included */
    s = mp_model(&f);
    OK(mp_compile(f, s, "lamb", "bfloat16", 0, 65536.0, 2.0, 0.5, 2000));
    OK(mp_fit(f, s));
    int64_t ar = 0, ac = 0, at = -1;
    REFUSED(mojolearn_estimator_attribute("Sequential", s, "grad_scaler_state_", NULL, 0, -1, &ar, &ac, &at),
            "grad_scaler_state_ without the scaler");
    mojolearn_member_free(f, s);

    /* lane mixed-precision2: the scaler steps every optimizer (the counters of lamb, nadam, radam, adadelta and
       adafactor moved to the device): five finite bfloat16 steps at growth_interval 1 grow the scale to 32768, as
       adam's above; adafactor also trains under autocast alone */
    const char *every[5] = {"lamb", "nadam", "radam", "adadelta", "adafactor"};
    for (int o = 0; o < 5; o++) {
        s = mp_model(&f);
        OK(mp_compile(f, s, every[o], "bfloat16", 1, 1024.0, 2.0, 0.5, 1));
        if (o >= 1 && o != 3 && mp_fit(f, s) != 0) {
            /* nadam, radam, adafactor: float64 step scalars on the device; an Apple GPU has none */
            EXPECT_TEXT("NotImplementedError: grad_scaler with nadam, radam or adafactor computes their step scalars "
                        "in float64 on the device, which this build's GPU path does not; choose another optimizer "
                        "or grad_scaler=False");
            mojolearn_member_free(f, s);
            continue;
        }
        if (o == 0 || o == 3) OK(mp_fit(f, s));
        mp_expect_state(s, 32768.0, 1.0, 0.0, every[o]);
        mojolearn_member_free(f, s);
    }
    s = mp_model(&f);
    OK(mp_compile(f, s, "adafactor", "bfloat16", 0, 65536.0, 2.0, 0.5, 2000));
    OK(mp_fit(f, s));
    mojolearn_member_free(f, s);

    /* refusals in torch's words */
    s = mp_model(&f);
    REFUSED(mp_compile(f, s, "adam", "float16", 1, 65536.0, 1.0, 0.5, 2000), "growth_factor=1.0");
    EXPECT_TEXT("ValueError: The growth factor must be > 1.0.");
    REFUSED(mp_compile(f, s, "adam", "float16", 1, 65536.0, 2.0, 1.0, 2000), "backoff_factor=1.0");
    EXPECT_TEXT("ValueError: The backoff factor must be < 1.0.");
    mojolearn_member_free(f, s);
}

#endif /* MOJOLEARN_SMOKE_MIXED_PRECISION_H */

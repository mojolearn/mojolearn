/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_seq_dtypes.h: SEQUENTIAL IN FLOAT64 AND FLOAT16 FROM PLAIN C (lane seq-dtypes, 2026-12-07;
 * sequence/seq_wide.mojo, sequence/sequential_member.mojo `to` / `_wide_*`). Included by capi/tests/capi_smoke.c AFTER
 * its helpers (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and conformance.h, run from main() as smoke_seq_dtypes()
 * (part "seq_dtypes"). Every state is made BY NAME on MOJOLEARN_DEVICE_DEFAULT. Expectations are properties, the
 * member's words, or values derived by hand from words the library itself returns (never numbers this lane computed):
 *
 *   convert  a float32 Sequential (linear(3 -> 1)) fitted, then .to(dtype='float64'): params_ reads back as the float32
 *            words widened exactly, and predict answers, row by row, the float64 value fma(x2, w2, fma(x1, w1,
 *            x0 w0)) + b of those words (the linear body: k ascending, one fma a term from 0, the bias added after;
 *            x0 w0 is exact in binary64, so fma(x0, w0, 0) is that product): bit for bit, derived here by hand.
 *   fit      a float64 regressor (linear(8), relu, linear(1), mse, adam) fits; two fits of one seed have one digest;
 *            params_ holds 41 values; predict writes finite float64 values; a float32 output buffer is refused in
 *            the member's words.
 *   half     a float16 classifier (cross_entropy) fits on the int32 labels; predict answers labels of classes_;
 *            predict_proba rows sum to 1 within float16's resolution (2^-10 a term).
 *   refusals to(dtype='bfloat16'); a float16 model with an rms_norm layer at fit (the plan's words; lane
 *            seq-dtypes2: silu fits, a float64 model's state_dict answers); on the Apple column (no float64)
 *            to(dtype='float64') in PyTorch's MPS words.
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_SEQ_DTYPES_H
#define MOJOLEARN_SMOKE_SEQ_DTYPES_H

#include <math.h>
#include <string.h>

enum { SDT_N = MOJOLEARN_CONFORMANCE_ROWS, SDT_D = MOJOLEARN_CONFORMANCE_COLS };
enum { SDT_Q_LINEAR = 0, SDT_Q_RELU = 1, SDT_Q_SILU = 31, SDT_Q_RMS_NORM = 53, SDT_Q_COMPILE = 108,
       SDT_Q_STATE_DICT = 114, SDT_Q_TO = 118 };

#define SDT_MPS_F64 \
    "TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead."

/* a Sequential method: an X-less TRANSFORM with its query and its keywords by name; 0 or the refusal's return */
static int64_t sdt_method(int64_t family, int64_t state, int64_t query, int64_t nk, const char *const *keys,
                          const int64_t *kinds, const double *numbers, const int64_t *integers,
                          const char *const *texts) {
    int64_t result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                       0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, nk,
                                       nk ? keys : NULL, nk ? kinds : NULL, nk ? numbers : NULL,
                                       nk ? integers : NULL, texts, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0,
                                       NULL, NULL, NULL, NULL, query + 1, NULL, &result);
}

static int64_t sdt_linear(int64_t family, int64_t state, int64_t units) {
    const char *k[1] = {"units"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {(double)units};
    int64_t ii[1] = {units};
    return sdt_method(family, state, SDT_Q_LINEAR, 1, k, kk, nn, ii, NULL);
}

/* compile(loss=loss, optimizer=optimizer, lr=0.01) */
static int64_t sdt_compile(int64_t family, int64_t state, const char *loss, const char *optimizer) {
    const char *k[3] = {"loss", "optimizer", "lr"};
    int64_t kk[3] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT};
    double nn[3] = {0, 0, 0.01};
    int64_t ii[3] = {0, 0, 0};
    const char *tx[3] = {loss, optimizer, NULL};
    return sdt_method(family, state, SDT_Q_COMPILE, 3, k, kk, nn, ii, tx);
}

/* compile(loss, optimizer, lr=0.01, eps=eps) (lane rt4-neural: a float16 model's Adam takes an eps a float16 word
   holds; torch.optim.Adam's default 1e-8 rounds to 0 in float16, so a parameter whose gradient (or its square)
   rounds to 0 steps by 0 / 0 or m / 0, as PyTorch's model.half() with Adam does: sequence/seq_wide.mojo
   `_opt_body`, "each tensor op rounded to the storage type") */
static int64_t sdt_compile_eps(int64_t family, int64_t state, const char *loss, const char *optimizer, double eps) {
    const char *k[4] = {"loss", "optimizer", "lr", "eps"};
    int64_t kk[4] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT};
    double nn[4] = {0, 0, 0.01, eps};
    int64_t ii[4] = {0, 0, 0, 0};
    const char *tx[4] = {loss, optimizer, NULL, NULL};
    return sdt_method(family, state, SDT_Q_COMPILE, 4, k, kk, nn, ii, tx);
}

/* to(dtype=dtype) */
static int64_t sdt_to(int64_t family, int64_t state, const char *dtype) {
    const char *k[1] = {"dtype"};
    int64_t kk[1] = {MOJOLEARN_VALUE_TEXT};
    double nn[1] = {0};
    int64_t ii[1] = {0};
    const char *tx[1] = {dtype};
    return sdt_method(family, state, SDT_Q_TO, 1, k, kk, nn, ii, tx);
}

/* fit(X, y, epochs=3, batch_size=6, seed=0) on the conformance X (12 x 3) */
static int64_t sdt_fit(int64_t family, int64_t state, const void *y, int64_t y_dtype) {
    const char *k[3] = {"epochs", "batch_size", "seed"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {3, 6, 0};
    int64_t ii[3] = {3, 6, 0};
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, SDT_N, SDT_D, MOJOLEARN_DTYPE_F32, y, SDT_N,
                                1, y_dtype, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 3, k, kk, nn, ii,
                                NULL, NULL);
}

static void sdt_digest(int64_t family, int64_t state, char *buf, int64_t cap) {
    buf[0] = '\0';
    OK(mojolearn_member_digest(family, state, buf, cap, NULL));
}

/* convert: the float64 predict of a converted float32 linear model, derived by hand from its own params_ */
static void sdt_convert_case(void) {
    int64_t f = -1, s = 0;
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, &f, &s));
    OK(sdt_linear(f, s, 1));
    OK(sdt_compile(f, s, "mse", "sgd"));
    OK(sdt_fit(f, s, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32));
    float p32[SDT_D + 1];
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("Sequential", s, "params_", p32, (int64_t)sizeof p32, MOJOLEARN_DTYPE_F32, &r,
                                     &c, &t));
    CHECK(r * c == SDT_D + 1, "linear(3 -> 1) params_ holds %lld values, not 4", (long long)(r * c));
    int64_t rc = sdt_to(f, s, "float64");
#ifdef __APPLE__
    if (rc != 0) {
        /* the Apple GPU column has no float64 (the CPU column on a Mac has) */
        EXPECT_TEXT(SDT_MPS_F64);
        mojolearn_member_free(f, s);
        return;
    }
#endif
    CHECK(rc == 0, "to(dtype='float64'): %s", last_error());
    double p64[SDT_D + 1];
    OK(mojolearn_estimator_attribute("Sequential", s, "params_", p64, (int64_t)sizeof p64, MOJOLEARN_DTYPE_F64, &r,
                                     &c, &t));
    for (int j = 0; j <= SDT_D; j++)
        CHECK(p64[j] == (double)p32[j], "params_[%d] after to(float64) is %.17g, the float32 word was %.9g", j,
              p64[j], (double)p32[j]);
    double pred[SDT_N];
    for (int i = 0; i < SDT_N; i++) pred[i] = NAN;
    OK(mojolearn_member_call(f, s, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, SDT_N, SDT_D, MOJOLEARN_DTYPE_F32,
                             NULL, 0, 0, 0, NULL, 0, 0, pred, SDT_N, 1, MOJOLEARN_DTYPE_F64, 0, NULL));
    const float *x = (const float *)MOJOLEARN_CONFORMANCE_X;
    for (int i = 0; i < SDT_N; i++) {
        /* weight (in, out) row-major then the bias: w_k = params_[k], b = params_[3] */
        double acc = 0.0;
        for (int k = 0; k < SDT_D; k++) acc = fma((double)x[i * SDT_D + k], p64[k], acc);
        double want = acc + p64[SDT_D];
        CHECK(pred[i] == want, "float64 predict row %d is %.17g, by hand %.17g", i, pred[i], want);
    }
    /* a float32 output buffer for a float64 model */
    float wrong[SDT_N];
    REFUSED(mojolearn_member_call(f, s, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, SDT_N, SDT_D,
                                  MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, wrong, SDT_N, 1, MOJOLEARN_DTYPE_F32,
                                  0, NULL), "a float32 output of a float64 model");
    EXPECT_TEXT("TypeError: a float64 Sequential writes float64 outputs");
    /* back to float32: the words round back to the float32 words they came from */
    OK(sdt_to(f, s, "float32"));
    float back[SDT_D + 1];
    OK(mojolearn_estimator_attribute("Sequential", s, "params_", back, (int64_t)sizeof back, MOJOLEARN_DTYPE_F32, &r,
                                     &c, &t));
    CHECK(memcmp(back, p32, sizeof back) == 0, "to(float64) then to(float32) changed params_");
    mojolearn_member_free(f, s);
}

/* fit: a float64 regressor and a float16 classifier */
static void sdt_fit_case(void) {
    int64_t fa = -1, fb = -1, a = 0, b = 0;
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, &fa, &a));
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, &fb, &b));
    int64_t states[2] = {a, b};
    int64_t fams[2] = {fa, fb};
    int apple_f64 = 0;
    for (int m = 0; m < 2; m++) {
        OK(sdt_linear(fams[m], states[m], 8));
        OK(sdt_method(fams[m], states[m], SDT_Q_RELU, 0, NULL, NULL, NULL, NULL, NULL));
        OK(sdt_linear(fams[m], states[m], 1));
        OK(sdt_compile(fams[m], states[m], "mse", "adam"));
        int64_t rc = sdt_to(fams[m], states[m], "float64");
        if (rc != 0) {
            EXPECT_TEXT(SDT_MPS_F64);
            apple_f64 = 1;
            break;
        }
        OK(sdt_fit(fams[m], states[m], MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32));
    }
    if (!apple_f64) {
        char da[128], db[128];
        sdt_digest(fa, a, da, sizeof da);
        sdt_digest(fb, b, db, sizeof db);
        CHECK(da[0] != '\0' && strcmp(da, db) == 0, "two float64 fits of one seed: digests %s and %s", da, db);
        int64_t r = 0, c = 0, t = -1;
        OK(mojolearn_estimator_attribute("Sequential", a, "params_", NULL, 0, -1, &r, &c, &t));
        CHECK(r * c == 3 * 8 + 8 + 8 + 1, "float64 params_ holds %lld values, not 41", (long long)(r * c));
        CHECK(t == MOJOLEARN_DTYPE_F64, "float64 params_ is stored as dtype %lld", (long long)t);
        double pred[SDT_N];
        for (int i = 0; i < SDT_N; i++) pred[i] = NAN;
        OK(mojolearn_member_call(fa, a, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, SDT_N, SDT_D,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, pred, SDT_N, 1, MOJOLEARN_DTYPE_F64,
                                 0, NULL));
        for (int i = 0; i < SDT_N; i++) CHECK(isfinite(pred[i]), "float64 predict row %d is %g", i, pred[i]);
        /* lane seq-dtypes2: state_dict of a float64 model answers (its tensors in float64) */
        OK(sdt_method(fa, a, SDT_Q_STATE_DICT, 0, NULL, NULL, NULL, NULL, NULL));
    }
    mojolearn_member_free(fa, a);
    mojolearn_member_free(fb, b);
    /* the float16 classifier (every column: Apple GPUs have half) */
    int64_t f = -1, s = 0;
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, &f, &s));
    OK(sdt_linear(f, s, 8));
    OK(sdt_method(f, s, SDT_Q_RELU, 0, NULL, NULL, NULL, NULL, NULL));
    OK(sdt_linear(f, s, 2));
    /* lane rt4-neural (smoke 3347bc5613: loss_curve_ nan from epoch 0, predict_proba 0xFE00 NaNs): Adam's default eps
       1e-8 is 0 in float16 (PyTorch's half Adam NaNs the same way); 1e-4 is a float16 word */
    OK(sdt_compile_eps(f, s, "cross_entropy", "adam", 1e-4));
    OK(sdt_to(f, s, "float16"));
    OK(sdt_fit(f, s, MOJOLEARN_CONFORMANCE_Y_CODES, MOJOLEARN_DTYPE_I32));
    /* lane rt3 (smoke a81d6963ca: every row's float16 predict_proba was two 0xFE00 NaNs, the labels 0 / 1): this
       line tells a fit that diverged (a non-finite loss_curve_, float64 for a float16 model) from a predict_proba
       path that makes NaN out of a finite model */
    {
        double curve[64];
        int64_t r = 0, c = 0, t = -1;
        for (int i = 0; i < 64; i++) curve[i] = NAN;
        OK(mojolearn_estimator_attribute("Sequential", s, "loss_curve_", curve, (int64_t)sizeof curve,
                                         MOJOLEARN_DTYPE_F64, &r, &c, &t));
        int64_t epochs = r * (c > 0 ? c : 1);
        printf("capi_smoke: seq_dtypes float16 fit: %lld epochs, loss %g .. %g\n", (long long)epochs,
               epochs > 0 ? curve[0] : NAN, epochs > 0 ? curve[epochs > 64 ? 63 : epochs - 1] : NAN);
        fflush(stdout);
        for (int64_t i = 0; i < epochs && i < 64; i++)
            CHECK(isfinite(curve[i]), "float16 fit: loss_curve_[%lld] is %g", (long long)i, curve[i]);
    }
    int32_t labels[SDT_N];
    for (int i = 0; i < SDT_N; i++) labels[i] = -7;
    OK(mojolearn_member_call(f, s, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, SDT_N, SDT_D, MOJOLEARN_DTYPE_F32,
                             NULL, 0, 0, 0, NULL, 0, 0, labels, SDT_N, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
    for (int i = 0; i < SDT_N; i++) CHECK(labels[i] == 0 || labels[i] == 1, "float16 label %d is %d", i, labels[i]);
    uint16_t proba[SDT_N * 2];
    OK(mojolearn_member_call(f, s, MOJOLEARN_OP_PREDICT_PROBA, MOJOLEARN_CONFORMANCE_X, SDT_N, SDT_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, proba, SDT_N, 2, MOJOLEARN_DTYPE_F16, 0,
                             NULL));
    printf("capi_smoke: seq_dtypes float16 predict_proba row 0 bits %04x %04x\n", (unsigned)proba[0],
           (unsigned)proba[1]);
    fflush(stdout);
    for (int i = 0; i < SDT_N; i++) {
        /* binary16 -> double by its fields (no _Float16 needed): sign, 5-bit exponent, 10-bit fraction */
        double sum = 0.0;
        for (int j = 0; j < 2; j++) {
            uint16_t h = proba[2 * i + j];
            int e = (h >> 10) & 31;
            double frac = (double)(h & 1023);
            /* e 31: infinity or NaN (rt4-neural: a NaN pair 0xFE00 0xFE00 was decoded as -2 * 98304 = -196608) */
            double v = e == 31 ? (frac == 0.0 ? INFINITY : NAN)
                                : (e == 0 ? ldexp(frac, -24) : ldexp(1024.0 + frac, e - 25));
            sum += (h & 0x8000) ? -v : v;
        }
        CHECK(fabs(sum - 1.0) <= 2.0 * ldexp(1.0, -10), "float16 predict_proba row %d sums to %.6f", i, sum);
    }
    mojolearn_member_free(f, s);
}

static void sdt_refusals_case(void) {
    int64_t f = -1, s = 0;
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, &f, &s));
    REFUSED(sdt_to(f, s, "bfloat16"), "to(dtype='bfloat16')");
    EXPECT_TEXT("ValueError: Sequential.to: dtype must be 'float32', 'float64' or 'float16' (or torch.float32, "
                "torch.float64, torch.float16), got 'bfloat16'");
    /* lane seq-dtypes2: silu has a float16 form now (the fit answers); rms_norm is still refused by name */
    OK(sdt_linear(f, s, 4));
    OK(sdt_method(f, s, SDT_Q_SILU, 0, NULL, NULL, NULL, NULL, NULL));
    OK(sdt_linear(f, s, 1));
    /* rt4 round 2: Adam at its default eps 1e-8 (0 in float16) is refused at a float16 fit (below); this fit takes an
       eps a float16 word holds */
    OK(sdt_compile_eps(f, s, "mse", "adam", 1e-4));
    if (sdt_to(f, s, "float16") == 0) {
        OK(sdt_fit(f, s, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32));
    } else {
        CHECK(0, "to(dtype='float16'): %s", last_error());
    }
    mojolearn_member_free(f, s);
    /* rt4 round 2 (smoke 3347bc5613: NaN loss at the defaults): a float16 model whose Adam eps rounds to 0 in float16
       (torch.optim.Adam's default 1e-8) is refused at fit in words naming the alternatives, never trained to NaN */
    {
        int64_t fe = -1, se = 0;
        OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, &fe, &se));
        OK(sdt_linear(fe, se, 4));
        OK(sdt_method(fe, se, SDT_Q_RELU, 0, NULL, NULL, NULL, NULL, NULL));
        OK(sdt_linear(fe, se, 1));
        OK(sdt_compile(fe, se, "mse", "adam"));
        if (sdt_to(fe, se, "float16") == 0) {
            REFUSED(sdt_fit(fe, se, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32),
                    "a float16 model with Adam's default eps 1e-8 (0 in float16)");
            CHECK(strstr(last_error(), "ValueError: Sequential(dtype='float16').fit: eps=") != NULL
                      && strstr(last_error(), "rounds to 0 in float16") != NULL
                      && strstr(last_error(), "call .to(dtype='float32') first") != NULL,
                  "float16 eps refusal words: %s", last_error());
        } else {
            CHECK(0, "to(dtype='float16'): %s", last_error());
        }
        mojolearn_member_free(fe, se);
    }
    int64_t g = -1, u = 0;
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, &g, &u));
    OK(sdt_linear(g, u, 4));
    OK(sdt_method(g, u, SDT_Q_RMS_NORM, 0, NULL, NULL, NULL, NULL, NULL));
    OK(sdt_linear(g, u, 1));
    OK(sdt_compile(g, u, "mse", "adam"));
    if (sdt_to(g, u, "float16") == 0) {
        REFUSED(sdt_fit(g, u, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32), "a float16 model with an rms_norm layer");
        EXPECT_TEXT("ValueError: Sequential(dtype='float16'): layer 1 (rms_norm) has no float16 form; a float16 model "
                    "is made of linear, relu, sigmoid, tanh, softmax, log_softmax, layer_norm, batch_norm, dropout, "
                    "residual, branch, concat, multiply, flatten, reshape, identity, gelu, silu, softplus, leaky_relu, "
                    "elu, embedding (the first layer), conv1d, conv2d, conv_transpose1d, conv_transpose2d, max_pool1d, "
                    "max_pool2d, avg_pool1d, avg_pool2d, adaptive_avg_pool1d, adaptive_avg_pool2d, rnn / lstm / gru "
                    "and multihead_attention (the transformer encoder layer's parts) layers (call "
                    ".to(dtype='float32') to run this model in float32)");
    } else {
        CHECK(0, "to(dtype='float16'): %s", last_error());
    }
    mojolearn_member_free(g, u);
}

static void smoke_seq_dtypes(void) {
    sdt_convert_case();
    sdt_fit_case();
    sdt_refusals_case();
    printf("capi_smoke: seq_dtypes ok\n");
}

#endif

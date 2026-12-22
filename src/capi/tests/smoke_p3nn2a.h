/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3nn2a.h: SEQUENTIAL'S LAYER RECORDS AND STATE DICT FROM PLAIN C (lane NN2a, pass 3 wave 2, 2026-12-07;
 * docs/plans/C_LIBRARY_NN_SURFACE.md section 14 row NN2a). Included by capi/tests/capi_smoke.c AFTER its helpers (CHECK,
 * OK, REFUSED, EXPECT_TEXT, last_error) and conformance.h, run from main() as smoke_p3nn2a() (part "p3nn2a"). Every
 * state is made BY NAME on MOJOLEARN_DEVICE_DEFAULT. Expectations are properties or the Python source's words (file:line
 * beside each), never numbers this lane computed.
 *
 * What stays here reads the fields of a "named" output (Sequential.layers' "<i>.<k>" records, state_dict's tensor
 * count), which the member case form cannot name. Lane conv-b (2026-12-09) moved the rest to member cases
 * conv_b.p3nn2a_* of capi/tests/member_cases_conv_b.json: the lr_schedule case (digests, the RBF and number refusals),
 * the Conv3d in_channels refusal of add, LayerNorm's properties, the checkpoint round trip, train_step /
 * loss_and_grads and the residual_block model's params_ count (recoverable at 5962180d95).
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3NN2A_H
#define MOJOLEARN_SMOKE_P3NN2A_H

#include <math.h>

enum { NN2A_N = MOJOLEARN_CONFORMANCE_ROWS, NN2A_D = MOJOLEARN_CONFORMANCE_COLS };

/* rt-cnn: Sequential.layers as the core answers it (core/sequential_layers_result.mojo, the old property's tuples):
   "<i>.0" the layer's name (TEXT), then (arg0, arg1, float_arg) for a code below 9 or (arguments int64[6], float_arg)
   for every other. Each layer's name, its first argument (arg0, or arguments[0]) and its float_arg into the arrays;
   the layer count answered (the records were read as one "records" float64 matrix before the old tuples moved into
   the core). */
/* (restored at the 2026-12-10 compile round: lane conv-b removed these two as unused in this header, but
 * smoke_dist_train.h, included after it, calls both) */
/* a digest of a fitted state, as text */
static void nn2a_digest(int64_t family, int64_t state, char *buf, int64_t cap) {
    buf[0] = '\0';
    OK(mojolearn_member_digest(family, state, buf, cap, NULL));
}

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

/* linear(out_features) (PyTorch's name; lane w640: was units) */
static int64_t nn2a_linear(int64_t family, int64_t state, int64_t units) {
    const char *k[1] = {"out_features"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {(double)units};
    int64_t ii[1] = {units};
    return nn2a_method(family, state, NN2A_Q_LINEAR, 1, k, kk, nn, ii, NULL);
}

/* configure(<loss_class>(), optim.Adam(lr=0.01)) (lane w690: lane w650's object form; was compile(loss=<name>,
   optimizer="adam", lr=0.01), whose string tables are gone): the loss and the optimizer made by name, handed over by
   handle, freed after the call (configure reads their words once) */
static int64_t nn2a_compile(int64_t family, int64_t state, const char *loss_class) {
    int64_t lf = -1, loss = 0, of = -1, opt = 0;
    int64_t rc = mojolearn_estimator_new_named(loss_class, 0, NULL, NULL, NULL, NULL, NULL, NULL, &lf, &loss);
    if (rc != 0) return rc;
    const char *ok[1] = {"lr"};
    int64_t okk[1] = {MOJOLEARN_VALUE_FLOAT};
    double onn[1] = {0.01};
    int64_t oii[1] = {0};
    rc = mojolearn_estimator_new_named("Adam", 1, ok, okk, onn, oii, NULL, NULL, &of, &opt);
    if (rc != 0) {
        mojolearn_member_free(lf, loss);
        return rc;
    }
    const char *k[2] = {"loss", "optimizer"};
    int64_t kk[2] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_ESTIMATOR};
    double nn[2] = {0, 0};
    int64_t ii[2] = {loss, opt};
    rc = nn2a_method(family, state, NN2A_Q_COMPILE, 2, k, kk, nn, ii, NULL);
    mojolearn_member_free(of, opt);
    mojolearn_member_free(lf, loss);
    return rc;
}

/* Sequential().linear(8).relu().linear(outputs).configure(<loss_class>(), optim.Adam(lr=0.01)) */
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

/* lane csmoke2-b: nn2a_sequential_regressor_case (params_ 41, loss_curve_ 5, two fits one digest, predict finite,
   predict_proba of an mse model refused), nn2a_sequential_classifier_case (classes_, predicted labels, proba rows) and
   the refusals of a Sequential (no layers, linear(0), dropout(1.5), fit before compile, compile('bogus'),
   lstm(bidirectional=1)) are the member cases csmoke_b.p3nn2a_sequential_*; the layers records stay (their field
   layout "<i>.<k>" is read by nn2a_layers) */
static void nn2a_sequential_refusals_case(void) {
    int64_t f = -1, s = 0;
    OK(mojolearn_estimator_new_named("Sequential", 0, NULL, NULL, NULL, NULL, NULL, NULL, &f, &s));
    OK(nn2a_linear(f, s, 1));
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
    /* lane conv-b: add(Conv3d(in_channels=2)) refused on the one-channel input is the member case
       conv_b.p3nn2a_spec_case_conv3d_in_channels */
    {
        const char *ak[1] = {"module"};  /* append(module) (lane w640: was add(kind)) */
        int64_t akk[1] = {MOJOLEARN_VALUE_ESTIMATOR};
        double ann[1] = {0};
        int64_t aii[1] = {conv};
        int64_t result = 0;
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
    /* lane csmoke2-b: padding_mode='reflect' is the member case csmoke_b.p3nn2a_conv3d_padding_mode */
    mojolearn_member_free(cf, conv);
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
    /* lane csmoke2-b: size 5 with depth 1 refused is the member case csmoke_b.p3nn2a_unet_size */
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
    /* lane csmoke2-b: betas=(0.9,) refused is the member case csmoke_b.p3nn2a_language_model_betas */
}


/* ---- lane NN2a2: containers (the residual_block model's params_ count is the member case
 * conv_b.p3nn2a_container_case_params; its state_dict's tensor count stays: a count of a named output's fields) */

enum { NN2A_Q_RESIDUAL_BLOCK = 29, NN2A_Q_STATE_DICT = 114 };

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
    OK(nn2a_compile(f, s, "MSELoss"));
    OK(nn2a_fit(f, s, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32));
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
    nn2a_language_model_case();
    nn2a_unet_case();
    nn2a_spec_case();
    nn2a_sequential_refusals_case();
    nn2a_container_case();
}

#endif /* MOJOLEARN_SMOKE_P3NN2A_H */

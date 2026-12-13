/* SPDX-License-Identifier: Apache-2.0
 * Smoke part `dist_train` (lane dist-train, 2026-12-07): Sequential.fit(devices=, logical_shards=, checkpoint_every=,
 * checkpoint_path=) through the C library (autograd/model.mojo THE FIT PLAN). Expectations are properties, never
 * numbers this lane computed:
 *
 *   devices      the conformance MLP (Sequential().linear(8).relu().linear(1), mse, adam lr 0.01; fit epochs 5,
 *                batch 12, seed 0) fitted with devices=(0,) and logical_shards=2, and again on the devices of
 *                MOJOLEARN_SMOKE_DEVICES ("0" by default; "0,1" on the two-L40S pod) with logical_shards=2: the two
 *                digests are equal (THE DEVICE-COUNT RULE: the fit depends on logical_shards, never on the device
 *                count). On the CPU library only devices=(0,) runs (any other list is refused in the host door's
 *                words "CPU replay uses devices=(0,)"); the part reads the column from the refusal and skips the
 *                second device list there.
 *   period       the same fit with checkpoint_every=1 and a checkpoint_path: the same digest (a period changes nothing
 *                the fit computes), and the file exists afterwards.
 *   refusals     logical_shards without devices; checkpoint_every without checkpoint_path; devices=(0, 0).
 *
 * genfix6 (lane driver-gaps W-DG8, 2026-12-08):
 *   steps plan   (a) train_steps on the conformance MLP with the conformance rows stacked twice (X (2, 12, 3), y (2, 12,
 *                1)), seed 0, devices=(0,), logical_shards=2 (values 1 and 2 after seed: THE FIT PLAN of a step): params_
 *                equal those of fit(epochs=2, batch_size=12, shuffle=False, seed=0, devices=(0,), logical_shards=2) on
 *                the same rows (the fit's two batches are the two steps), and the steps on MOJOLEARN_SMOKE_DEVICES give
 *                the same params_ (the CPU library replays devices=(0,) only: the refusal names it).
 *   step settle  (b) train_step with devices=(0,) then evaluate on the same rows: evaluate settles the training
 *                session first, so its loss equals the loss of a twin model whose state was read back (params_) before
 *                its evaluate (a host evaluate of the same parameters).
 *   program      (c) Program.fit on arrays (pred = x @ w + b, x (4, 1), SGD lr 0.0625, mse, batch_size 1, no
 *   period       shuffle, 2 epochs = 8 batches) with checkpoint_every=3: the run is the uninterrupted fit's (a period
 *                changes nothing); the file holds the last period (epoch 1, next batch 2: inside the epoch), a FRESH
 *                session's load_training of it and fit(epochs=1) on the same arrays train batches 2 and 3 of epoch 1:
 *                run(x) equals the uninterrupted fit's bit for bit (checks/native_tests/program_periodic_check.mojo
 *                case 1's resume, through the C library). (The brief's checkpoint_every=2 would write its last period
 *                at the fit's end, so a resume would train nothing: 3 puts it inside an epoch.)
 *
 * Reuses smoke_p3nn2a.h's nn2a_mlp / nn2a_digest / NN2A_Q_TRAIN_STEP and smoke_p3nn1.h's nn1_session / nn1_tensor /
 * nn1_linear / nn1_call / NN1_Q_* (include this part after both). sequence/sequential_member.mojo `_fit_plan_words`.
 */
#ifndef MOJOLEARN_SMOKE_DIST_TRAIN_H
#define MOJOLEARN_SMOKE_DIST_TRAIN_H

#include <stdio.h>
#include <stdlib.h>

/* fit(X, y, epochs=5, batch_size=12, seed=0, devices=<list>, logical_shards=<l>, checkpoint_every=<k>,
 * checkpoint_path=<path>): a keyword is left out when its value is "none" (n_dev 0, shards 0, every 0, path NULL) */
static int64_t dtrain_fit(int64_t family, int64_t state, const double *devices, int64_t n_dev, int64_t shards,
                          int64_t every, const char *path) {
    const char *k[7];
    int64_t kk[7], ii[7];
    double nn[7];
    const char *tx[7];
    const double *tu[7];
    int64_t n = 0;
    k[n] = "epochs"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = 5; ii[n] = 5; tx[n] = NULL; tu[n] = NULL; n++;
    k[n] = "batch_size"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = NN2A_N; ii[n] = NN2A_N; tx[n] = NULL; tu[n] = NULL; n++;
    k[n] = "seed"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = 0; ii[n] = 0; tx[n] = NULL; tu[n] = NULL; n++;
    if (n_dev > 0) {
        k[n] = "devices"; kk[n] = MOJOLEARN_VALUE_NUMBERS; nn[n] = 0; ii[n] = n_dev; tx[n] = NULL; tu[n] = devices; n++;
    }
    if (shards > 0) {
        k[n] = "logical_shards"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = (double)shards; ii[n] = shards; tx[n] = NULL;
        tu[n] = NULL; n++;
    }
    if (every > 0) {
        k[n] = "checkpoint_every"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = (double)every; ii[n] = every; tx[n] = NULL;
        tu[n] = NULL; n++;
    }
    if (path != NULL) {
        k[n] = "checkpoint_path"; kk[n] = MOJOLEARN_VALUE_TEXT; nn[n] = 0; ii[n] = 0; tx[n] = path; tu[n] = NULL; n++;
    }
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D, MOJOLEARN_DTYPE_F32,
                                MOJOLEARN_CONFORMANCE_Y, NN2A_N, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                                0, 0, NULL, 0, 0, 0, n, k, kk, nn, ii, tx, tu);
}

/* the device list of MOJOLEARN_SMOKE_DEVICES (comma-separated ids), default "0"; at most 8 */
static int64_t dtrain_devices(double *out) {
    const char *text = getenv("MOJOLEARN_SMOKE_DEVICES");
    if (text == NULL || text[0] == '\0') text = "0";
    int64_t n = 0;
    const char *p = text;
    while (*p != '\0' && n < 8) {
        out[n++] = (double)strtol(p, (char **)&p, 10);
        if (*p == ',') p++;
        else break;
    }
    return n;
}

/* ---- genfix6 (lane driver-gaps W-DG8) */

enum { DTRAIN_Q_EVALUATE = 112, DTRAIN_Q_TRAIN_STEPS = 123, DTRAIN_PARAMS = 41 /* 3*8 + 8 + 8*1 + 1 */,
       DTRAIN_Q_PROGRAM_FIT = 2009, DTRAIN_Q_LOAD_TRAINING = 1270 };

/* fit(X, y, epochs=2, batch_size=12, shuffle=False, seed=0, devices=<list>, logical_shards=<l>) */
static int64_t dtrain_fit_two(int64_t family, int64_t state, const double *devices, int64_t n_dev, int64_t shards) {
    const char *k[6] = {"epochs", "batch_size", "shuffle", "seed", "devices", "logical_shards"};
    int64_t kk[6] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT,
                     MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT};
    double nn[6] = {2, NN2A_N, 0, 0, 0, (double)shards};
    int64_t ii[6] = {2, NN2A_N, 0, 0, n_dev, shards};
    const char *tx[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    const double *tu[6] = {NULL, NULL, NULL, NULL, devices, NULL};
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D, MOJOLEARN_DTYPE_F32,
                                MOJOLEARN_CONFORMANCE_Y, NN2A_N, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                                0, 0, NULL, 0, 0, 0, 6, k, kk, nn, ii, tx, tu);
}

/* a step method (train_step / train_steps / evaluate: an admit TRANSFORM with an array block X, y) with seed=0 and,
 * when n_dev > 0, devices=<list>, logical_shards=<shards>; `steps` 0: X (12, 3), y (12,) (one batch), else X
 * (steps, 12, 3), y (steps, 12, 1) from `x` / `y`; *value its scalar (a loss), *result its RESULT (0 none) */
static int64_t dtrain_step(int64_t family, int64_t state, int64_t query, const double *devices, int64_t n_dev,
                           int64_t shards, int64_t steps, const float *x, const float *y, double *value,
                           int64_t *result) {
    const char *k[3] = {"seed", "devices", "logical_shards"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT};
    double nn[3] = {0, 0, (double)shards};
    int64_t ii[3] = {0, n_dev, shards};
    const double *tu[3] = {NULL, devices, NULL};
    int64_t nk = n_dev > 0 ? 3 : 1;
    if (query == DTRAIN_Q_EVALUATE) nk = 0; /* evaluate takes no seed and no plan */
    const void *arrays[2] = {x, y};
    int64_t ranks[2] = {steps > 0 ? 3 : 2, steps > 0 ? 3 : 1};
    int64_t x_one[2] = {NN2A_N, NN2A_D}, y_one[1] = {NN2A_N};
    int64_t x_many[3] = {steps, NN2A_N, NN2A_D}, y_many[3] = {steps, NN2A_N, 1};
    const int64_t *shapes[2] = {steps > 0 ? x_many : x_one, steps > 0 ? y_many : y_one};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
    *result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                       0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, nk, nk ? k : NULL,
                                       nk ? kk : NULL, nk ? nn : NULL, nk ? ii : NULL, NULL, nk ? tu : NULL, NULL, 2,
                                       NULL, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL, query + 1, value,
                                       result);
}

/* params_ (DTRAIN_PARAMS float32 words) into `dst`; 0 or the refusal's return */
static int64_t dtrain_params(int64_t state, float *dst) {
    int64_t r = 0, c = 0, t = -1;
    return mojolearn_estimator_attribute("Sequential", state, "params_", dst, (int64_t)(DTRAIN_PARAMS * sizeof(float)),
                                         MOJOLEARN_DTYPE_F32, &r, &c, &t);
}

/* (a): train_steps with a plan equals the planned fit of the same batches; the listed devices give the same */
static void dtrain_steps_plan(const double *listed, int64_t n_listed) {
    double zero[1] = {0.0};
    static float xs[2 * NN2A_N * NN2A_D];
    static float ys[2 * NN2A_N];
    for (int s = 0; s < 2; s++) {
        memcpy(xs + s * NN2A_N * NN2A_D, MOJOLEARN_CONFORMANCE_X, sizeof(float) * NN2A_N * NN2A_D);
        memcpy(ys + s * NN2A_N, MOJOLEARN_CONFORMANCE_Y, sizeof(float) * NN2A_N);
    }
    float p_fit[DTRAIN_PARAMS], p_steps[DTRAIN_PARAMS], p_listed[DTRAIN_PARAMS];
    int64_t ff = -1, fs = -1, fl = -1, result = 0;
    double loss = NAN;
    int64_t a = nn2a_mlp(1, "mse", &ff);
    OK(dtrain_fit_two(ff, a, zero, 1, 2));
    OK(dtrain_params(a, p_fit));
    int64_t b = nn2a_mlp(1, "mse", &fs);
    OK(dtrain_step(fs, b, DTRAIN_Q_TRAIN_STEPS, zero, 1, 2, 2, xs, ys, &loss, &result));
    if (result) mojolearn_result_free(result);
    OK(dtrain_params(b, p_steps));
    CHECK(memcmp(p_fit, p_steps, sizeof p_fit) == 0,
          "Sequential.train_steps(devices=(0,), logical_shards=2): params_ differ from the planned fit of the same "
          "two batches");
    int64_t c = nn2a_mlp(1, "mse", &fl);
    int64_t rc = dtrain_step(fl, c, DTRAIN_Q_TRAIN_STEPS, listed, n_listed, n_listed > 2 ? n_listed : 2, 2, xs, ys,
                             &loss, &result);
    if (rc != 0 && strstr(last_error(), "devices=(0,)") != NULL) {
        /* the CPU library: only devices=(0,) replays */
        OK(dtrain_step(fl, c, DTRAIN_Q_TRAIN_STEPS, zero, 1, 2, 2, xs, ys, &loss, &result));
    } else {
        OK(rc);
    }
    if (result) mojolearn_result_free(result);
    OK(dtrain_params(c, p_listed));
    if (n_listed <= 2) {
        CHECK(memcmp(p_steps, p_listed, sizeof p_steps) == 0,
              "Sequential.train_steps(logical_shards=2): devices (0,) and the listed devices give other params_");
    }
    OK(mojolearn_member_free(ff, a));
    OK(mojolearn_member_free(fs, b));
    OK(mojolearn_member_free(fl, c));
}

/* (b): a planned train_step, then evaluate: the session is settled first, the loss is a host evaluate's */
static void dtrain_step_settle(void) {
    double zero[1] = {0.0};
    float held[DTRAIN_PARAMS];
    int64_t fa = -1, fb = -1, result = 0;
    double la = NAN, lb = NAN, ea = NAN, eb = NAN;
    const float *x = MOJOLEARN_CONFORMANCE_X, *y = MOJOLEARN_CONFORMANCE_Y;
    int64_t a = nn2a_mlp(1, "mse", &fa);
    int64_t b = nn2a_mlp(1, "mse", &fb);
    OK(dtrain_step(fa, a, NN2A_Q_TRAIN_STEP, zero, 1, 2, 0, x, y, &la, &result));
    if (result) mojolearn_result_free(result);
    OK(dtrain_step(fb, b, NN2A_Q_TRAIN_STEP, zero, 1, 2, 0, x, y, &lb, &result));
    if (result) mojolearn_result_free(result);
    CHECK(isfinite(la) && la == lb, "train_step(devices=(0,), logical_shards=2): losses %g and %g of one model", la, lb);
    OK(dtrain_step(fa, a, DTRAIN_Q_EVALUATE, NULL, 0, 0, 0, x, y, &ea, &result));
    if (result) mojolearn_result_free(result);
    OK(dtrain_params(b, held)); /* the twin's state read back (settled) before its evaluate */
    OK(dtrain_step(fb, b, DTRAIN_Q_EVALUATE, NULL, 0, 0, 0, x, y, &eb, &result));
    if (result) mojolearn_result_free(result);
    CHECK(isfinite(ea) && ea == eb, "evaluate after a planned train_step gives %g, after a settled one %g", ea, eb);
    OK(mojolearn_member_free(fa, a));
    OK(mojolearn_member_free(fb, b));
}

/* Program.fit(x, y, optimizer=opt, loss='mse', epochs, batch_size=1, shuffle=False, seed=0, targets=True
 * [, checkpoint_every=every, checkpoint_path=path]) on the program (family, handle) */
static int64_t dtrain_program_fit(int64_t family, int64_t program, int64_t opt, int64_t epochs, const float *x,
                                  const float *y, int64_t every, const char *path) {
    /* lane rt3 (smoke a81d6963ca :302 / :309 "targets is derived from the call's array block; do not give it"): Python's
       Program.fit(*arrays, targets=None, ...) takes targets as an ARRAY (origin/main python/mojolearn/ops.py:4005);
       the C form carries it as the block entries named "targets" and the core derives the member's "targets given"
       word from them (core/member_call_forms.mojo `member_call_block_keywords`, lane wiring-core row 27). This test
       still gave the old C form's bool keyword with an unnamed block: the arrays are named now, the bool goes. */
    const char *k[8] = {"optimizer", "loss", "epochs", "batch_size", "shuffle", "seed", "checkpoint_every",
                        "checkpoint_path"};
    int64_t kk[8] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT,
                     MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double nn[8] = {(double)opt, 0, (double)epochs, 1, 0, 0, (double)every, 0};
    int64_t ii[8] = {opt, 0, epochs, 1, 0, 0, every, 0};
    const char *tx[8] = {NULL, "mse", NULL, NULL, NULL, NULL, NULL, path};
    int64_t nk = every > 0 ? 8 : 6;
    const char *names[2] = {"arrays", "targets"};
    const void *arrays[2] = {x, y}; /* the inputs in capture order, then the targets */
    int64_t ranks[2] = {2, 2};
    int64_t shape[2] = {4, 1};
    const int64_t *shapes[2] = {shape, shape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
    int64_t result = 0;
    int64_t rc = mojolearn_member_call_named(family, program, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32,
                                             NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, nk, k, kk,
                                             nn, ii, tx, NULL, NULL, 2, names, arrays, ranks, shapes, dtypes, 0, NULL,
                                             NULL, NULL, NULL, DTRAIN_Q_PROGRAM_FIT + 1, NULL, &result);
    if (result) mojolearn_result_free(result);
    return rc;
}

/* Program.run(x) into out[4] */
static void dtrain_program_run(int64_t family, int64_t program, const float *x, float *out) {
    const void *arrays[1] = {x};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {4, 1};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    void *outs[1] = {out};
    int64_t out_ranks[1] = {2};
    const int64_t *out_shapes[1] = {shape};
    int64_t out_dtypes[1] = {MOJOLEARN_DTYPE_F32};
    OK(nn1_call(family, program, NN1_Q_PROGRAM_RUN, 0, NULL, NULL, NULL, NULL, NULL, 1, arrays, ranks, shapes, dtypes,
                1, outs, out_ranks, out_shapes, out_dtypes, NULL, NULL));
}

/* a recording session with pred = x @ w + b (x a (4, 1) input; w (1, 1) = 0.5 and b (1, 1) = 0 trained) captured, and
 * optimizer('sgd', lr=0.0625): *session, program[2] (family, handle), *opt; 0 when every step answered */
static int dtrain_program(int64_t *family, int64_t *session, int64_t program[2], int64_t *opt) {
    static float x0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    static float w[1] = {0.5f};
    static float b[1] = {0.0f};
    program[0] = 0;
    program[1] = 0;
    *opt = 0;
    /* capture takes an inference session (autograd/ops_api.mojo capture): record 0, plain tensors (rt-classical, the
       cause of smoke_p1c2.h:324) */
    OK(nn1_session(0, family, session));
    if (*session == 0) return 1;
    int64_t xid = nn1_tensor(*family, *session, x0, 4, 1, 0);
    int64_t wid = nn1_tensor(*family, *session, w, 1, 1, 0);
    int64_t bid = nn1_tensor(*family, *session, b, 1, 1, 0);
    int64_t oid = nn1_linear(*family, *session, xid, wid, bid, NULL);
    int64_t ckinds[2] = {MOJOLEARN_VALUE_TENSORS, MOJOLEARN_VALUE_TENSORS};
    double cnumbers[2] = {1.0, 1.0};
    int64_t ccounts[2] = {1, 1};
    const int64_t *clists[2] = {&xid, &oid};
    void *pdsts[1] = {program};
    int64_t prank[1] = {1};
    int64_t ptwo[1] = {2};
    const int64_t *pshape[1] = {ptwo};
    int64_t pdtype[1] = {MOJOLEARN_DTYPE_I64};
    OK(nn1_call(*family, *session, NN1_Q_CAPTURE, 2, ckinds, cnumbers, ccounts, NULL, clists, 0, NULL, NULL, NULL, NULL,
                1, pdsts, prank, pshape, pdtype, NULL, NULL));
    int64_t okinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT};
    double onumbers[2] = {0.0, 0.0625};
    int64_t ointegers[2] = {0, 0};
    const char *otexts[2] = {"sgd", NULL};
    void *odsts[1] = {opt};
    int64_t scalar_rank[1] = {0};
    int64_t i64[1] = {MOJOLEARN_DTYPE_I64};
    OK(nn1_call(*family, *session, NN1_Q_OPTIMIZER, 2, okinds, onumbers, ointegers, otexts, NULL, 0, NULL, NULL, NULL,
                NULL, 1, odsts, scalar_rank, NULL, i64, NULL, NULL));
    return program[1] == 0 || *opt == 0;
}

/* (c): Program.fit on arrays with a period; Session.load_training of the file and fit continue bit for bit */
static void dtrain_program_period(void) {
    static const float x[4] = {1.0f, 2.0f, 3.0f, 1.0f};
    static const float y[4] = {1.0f, 0.0f, 2.0f, 3.0f};
    float whole[4] = {0}, period[4] = {0}, resumed[4] = {0};
    char path[512];
    const char *tmp = getenv("TMPDIR");
    snprintf(path, sizeof path, "%s/mojolearn-smoke-dist-train-program.ckpt",
             (tmp != NULL && tmp[0] != '\0') ? tmp : "/tmp");
    /* the uninterrupted fit */
    int64_t f1 = -1, s1 = 0, p1[2], o1 = 0;
    if (dtrain_program(&f1, &s1, p1, &o1) == 0) {
        OK(dtrain_program_fit(p1[0], p1[1], o1, 2, x, y, 0, NULL));
        dtrain_program_run(p1[0], p1[1], x, whole);
        OK(mojolearn_member_free(p1[0], p1[1]));
    }
    /* the same fit with checkpoint_every=3: the same run, and a file */
    int64_t f2 = -1, s2 = 0, p2[2], o2 = 0;
    if (dtrain_program(&f2, &s2, p2, &o2) == 0) {
        OK(dtrain_program_fit(p2[0], p2[1], o2, 2, x, y, 3, path));
        dtrain_program_run(p2[0], p2[1], x, period);
        CHECK(memcmp(whole, period, sizeof whole) == 0, "Program.fit(checkpoint_every=3) on arrays changed the fit");
        OK(mojolearn_member_free(p2[0], p2[1]));
    }
    /* a fresh session loads the last period (epoch 1, next batch 2) and fit(epochs=1) trains batches 2 and 3; an
       inference session, record 0 (autograd/program_training_checkpoint.mojo:545 refuses a recording one, as
       origin/main ops.py Session.load_training: "The session must not record"; rt4-graph, smoke 3347bc5613 :335) */
    int64_t f3 = -1, s3 = 0;
    OK(nn1_session(0, &f3, &s3));
    if (s3 != 0) {
        int64_t lkinds[1] = {MOJOLEARN_VALUE_TEXT};
        double lnumbers[1] = {0.0};
        int64_t lintegers[1] = {0};
        const char *ltexts[1] = {path};
        int64_t loaded[2] = {0, 0};
        int64_t lopt = 0;
        int64_t lparams[2] = {0, 0};
        void *ldsts[3] = {loaded, &lopt, lparams};
        int64_t lranks[3] = {1, 0, 1};
        int64_t two[1] = {2};
        const int64_t *lshapes[3] = {two, NULL, two};
        int64_t ldtypes[3] = {MOJOLEARN_DTYPE_I64, MOJOLEARN_DTYPE_I64, MOJOLEARN_DTYPE_I64};
        OK(nn1_call(f3, s3, DTRAIN_Q_LOAD_TRAINING, 1, lkinds, lnumbers, lintegers, ltexts, NULL, 0, NULL, NULL, NULL,
                    NULL, 3, ldsts, lranks, lshapes, ldtypes, NULL, NULL));
        if (loaded[1] != 0) {
            OK(dtrain_program_fit(loaded[0], loaded[1], lopt, 1, x, y, 0, NULL));
            dtrain_program_run(loaded[0], loaded[1], x, resumed);
            CHECK(memcmp(whole, resumed, sizeof whole) == 0,
                  "Session.load_training of a period inside an epoch and fit(epochs=1) differ from the uninterrupted "
                  "fit (%g vs %g)", (double)resumed[0], (double)whole[0]);
            OK(mojolearn_member_free(loaded[0], loaded[1]));
        }
        OK(mojolearn_member_free(f3, s3));
    }
    remove(path);
    if (s1 != 0) OK(mojolearn_member_free(f1, s1));
    if (s2 != 0) OK(mojolearn_member_free(f2, s2));
}

static void smoke_dist_train(void) {
    double zero[1] = {0.0};
    double listed[8];
    int64_t n_listed = dtrain_devices(listed);
    char da[128], db[128], dc[128];
    /* devices=(0,), logical_shards=2 */
    int64_t fa = -1;
    int64_t a = nn2a_mlp(1, "mse", &fa);
    OK(dtrain_fit(fa, a, zero, 1, 2, 0, NULL));
    nn2a_digest(fa, a, da, sizeof da);
    /* the listed devices, logical_shards=2 (the CPU library refuses any list but (0,)) */
    int64_t fb = -1;
    int64_t b = nn2a_mlp(1, "mse", &fb);
    int64_t rc = dtrain_fit(fb, b, listed, n_listed, n_listed > 2 ? n_listed : 2, 0, NULL);
    if (rc != 0 && strstr(last_error(), "CPU replay uses devices=(0,)") != NULL) {
        OK(dtrain_fit(fb, b, zero, 1, 2, 0, NULL));
    } else {
        OK(rc);
    }
    nn2a_digest(fb, b, db, sizeof db);
    CHECK(da[0] != '\0' && strcmp(da, db) == 0,
          "Sequential.fit(logical_shards=2): devices (0,) and the listed devices give digests %s and %s", da, db);
    /* a checkpoint after every batch changes nothing the fit computes */
    char path[512];
    const char *tmp = getenv("TMPDIR");
    snprintf(path, sizeof path, "%s/mojolearn-smoke-dist-train.ckpt", (tmp != NULL && tmp[0] != '\0') ? tmp : "/tmp");
    int64_t fc = -1;
    int64_t c = nn2a_mlp(1, "mse", &fc);
    OK(dtrain_fit(fc, c, zero, 1, 2, 1, path));
    nn2a_digest(fc, c, dc, sizeof dc);
    CHECK(strcmp(da, dc) == 0, "Sequential.fit(checkpoint_every=1): digest %s, without the period %s", dc, da);
    FILE *f = fopen(path, "rb");
    CHECK(f != NULL, "Sequential.fit(checkpoint_every=1) wrote no checkpoint at %s", path);
    if (f != NULL) {
        fclose(f);
        remove(path);
    }
    /* refusals in the member's words */
    REFUSED(dtrain_fit(fc, c, NULL, 0, 2, 0, NULL), "logical_shards without devices");
    EXPECT_TEXT("ValueError: Sequential.fit: logical_shards applies with devices");
    REFUSED(dtrain_fit(fc, c, zero, 1, 0, 2, NULL), "checkpoint_every without checkpoint_path");
    EXPECT_TEXT("ValueError: Sequential.fit: checkpoint_every needs checkpoint_path, the file each period replaces");
    double twice[2] = {0.0, 0.0};
    REFUSED(dtrain_fit(fc, c, twice, 2, 2, 0, NULL), "devices=(0, 0)");
    EXPECT_TEXT("ValueError: distributed program: duplicate physical device ID");
    OK(mojolearn_member_free(fa, a));
    OK(mojolearn_member_free(fb, b));
    OK(mojolearn_member_free(fc, c));
    /* genfix6 (lane driver-gaps W-DG8) */
    dtrain_steps_plan(listed, n_listed);
    dtrain_step_settle();
    dtrain_program_period();
}

#endif

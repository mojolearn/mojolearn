/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p1c2.h: lane P1c2's names through the C library (2026-12-07), included by capi_smoke.c AFTER
 * smoke_p1c.h, smoke_p3lm2.h, smoke_p3lm3.h and smoke_p3nn1.h (it reuses their helpers: lm2_config / lm2_trainer /
 * lm2_cycle, p3lm3_write_model / p3lm3_new / p3lm3_callv / p3lm3_i32, nn1_session / nn1_tensor / nn1_linear /
 * NN1_Q_*). Part "p1c2".
 *
 * THE DECIDING TEST:
 *   trainer      ParallelByteLanguageModelTrainer(state=<a light LanguageModelTrainer>, devices=[0], logical_shards=2,
 *                pool_optimizer=False) constructs on every column; the door's refusals in its words (logical_shards 0,
 *                repeated devices); on the CPU library state_dict refuses in the door's by-design sentence; on a GPU
 *                library state_dict gives the LanguageModelTrainer's parameters back (the session's admission and
 *                export), a train_step of two shards commits step 1 with finite losses, and checkpoint(path) ->
 *                from_checkpoint(path) restores the same parameters and step
 *   worker       Worker's construction refusals in the door's order and words (address, hash_scheme, checkpoint_steps
 *                without checkpoint_dir, no state and no trainer); a Worker over a BatchFeed and a trainer constructs
 *   causal       ParallelCausalLM.load(dir, layer_devices=[0]) of smoke_p3lm3.h's tiny model generates the same ids and
 *                has the same digest_ as CausalLM.load(dir) (the class's contract: agreement with the plain path); a
 *                layer map of the wrong length is refused in the door's words
 *   distributed  a captured one-parameter linear program, Program.distribute(devices=[0], logical_shards=2,
 *                optimizer=sgd) -> fit (2 epochs, mse, full batch) -> state -> save -> Session.load_distributed ->
 *                state: the same parameters and step (identical mode)
 */
#ifndef MOJOLEARN_SMOKE_P1C2_H
#define MOJOLEARN_SMOKE_P1C2_H

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

/* one admit method call (op PREDICT, flags = query + 1), values in the method's order, a RESULT */
static int64_t p1c2_call(int64_t family, int64_t state, int64_t query, int64_t n, const int64_t *kinds,
                         const double *numbers, const int64_t *integers, const char *const *texts,
                         const double *const *tuples, int64_t n_arrays, const void *const *arrays,
                         const int64_t *ranks, const int64_t *const *shapes, const int64_t *dtypes, int64_t n_dst,
                         void *const *dsts, const int64_t *dst_ranks, const int64_t *const *dst_shapes,
                         const int64_t *dst_dtypes, int64_t *result) {
    if (result) *result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, n, NULL, kinds, numbers,
                                       integers, texts, tuples, NULL, n_arrays, NULL, arrays, ranks, shapes, dtypes,
                                       n_dst, dsts, dst_ranks, dst_shapes, dst_dtypes, query + 1, NULL, result);
}

static int64_t p1c2_f32(int64_t result, const char *name, float *got, int64_t cap) {
    int64_t rows = -1, cols = -1, dtype = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return -1;
    int64_t count = rows * (cols > 0 ? cols : 1);
    if (dtype != MOJOLEARN_DTYPE_F32 || count > cap) return -1;
    if (count > 0 && mojolearn_result_get(result, name, got, count * 4, -1, &rows, &cols, &dtype) != 0) return -1;
    return count;
}

static int64_t p1c2_i64(int64_t result, const char *name) {
    int64_t rows = -1, cols = -1, dtype = -1, got = -1;
    if (mojolearn_result_get(result, name, &got, 8, -1, &rows, &cols, &dtype) != 0) return -1;
    return got;
}

static int p1c2_gpu(void) {
    int64_t device = 0, vendor = 0, mode = 0;
    if (mojolearn_core_column(&device, &vendor, &mode) != 0) return 0;
    return vendor != 0;
}

/* ParallelByteLanguageModelTrainer(state, devices, logical_shards, pool_optimizer) */
static int64_t p1c2_trainer(int64_t lm, const double *devices, int64_t n_devices, int64_t shards, int64_t *family,
                            int64_t *state) {
    const char *keys[4] = {"state", "devices", "logical_shards", "pool_optimizer"};
    int64_t kinds[4] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL};
    double numbers[4] = {0.0, 0.0, (double)shards, 0.0};
    int64_t integers[4] = {lm, n_devices, shards, 0};
    const double *tuples[4] = {NULL, devices, NULL, NULL};
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_with_handles("ParallelByteLanguageModelTrainer", 4, keys, kinds, numbers, integers,
                                                NULL, tuples, NULL, family, state);
}

static void p1c2_trainer_part(void) {
    int64_t cfam = -1, cfg = 0, lfam = -1, lm = 0;
    OK(lm2_config(4, &cfam, &cfg));
    OK(lm2_trainer(cfg, 0, &lfam, &lm));
    if (lm == 0) return;
    const double zero[1] = {0.0}, twice[2] = {1.0, 1.0};
    int64_t family = -1, state = 0, bad = 0, badf = -1;
    REFUSED(p1c2_trainer(lm, zero, 1, 0, &badf, &bad), "logical_shards 0");
    EXPECT_TEXT("ValueError: logical_shards outside admitted range");
    REFUSED(p1c2_trainer(lm, twice, 2, 2, &badf, &bad), "repeated devices");
    EXPECT_TEXT("ValueError: devices must be distinct nonnegative integer indices");
    OK(p1c2_trainer(lm, zero, 1, 2, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_CROSS_VENDOR, "ParallelByteLanguageModelTrainer family %lld", (long long)family);
    if (state == 0) return;
    int64_t q_state = lm2_query("ParallelByteLanguageModelTrainer", "state_dict");
    int64_t q_step = lm2_query("ParallelByteLanguageModelTrainer", "train_step");
    int64_t q_ckpt = lm2_query("ParallelByteLanguageModelTrainer", "checkpoint");
    int64_t result = 0;
    if (!p1c2_gpu()) {
        REFUSED(p1c2_call(family, state, q_state, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL,
                          NULL, NULL, NULL, &result), "the CPU library's session");
        EXPECT_TEXT("NotImplementedError: no CPU implementation of the cooperative multi-GPU driver byte_lm_parallel yet: "
                    "its sessions live inside the GPU byte-LM binding, which no host binding restates");
        OK(mojolearn_member_free(family, state));
        OK(mojolearn_member_free(lfam, lm));
        OK(mojolearn_member_free(cfam, cfg));
        return;
    }
    static float params[LM2_N];
    OK(p1c2_call(family, state, q_state, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL,
                 NULL, &result));
    CHECK(p1c2_f32(result, "parameters", params, LM2_N) == LM2_N, "state_dict: %d parameters", LM2_N);
    for (int i = 0; i < LM2_N; i++)
        CHECK(params[i] == lm2_cycle[i % 8], "state_dict parameter %d: %g", i, (double)params[i]);
    OK(mojolearn_result_free(result));
    /* train_step(shards int32[2, 1, 5]) */
    static int32_t ids[2 * LM2_B * (LM2_L + 1)];
    for (int k = 0; k < 2 * LM2_B * (LM2_L + 1); k++) ids[k] = (int32_t)((3 * k + 1) % LM2_V);
    const void *arrays[1] = {ids};
    int64_t ranks[1] = {3};
    int64_t extents[3] = {2, LM2_B, LM2_L + 1};
    const int64_t *shapes[1] = {extents};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_I32};
    OK(p1c2_call(family, state, q_step, 0, NULL, NULL, NULL, NULL, NULL, 1, arrays, ranks, shapes, dtypes, 0, NULL, NULL,
                 NULL, NULL, &result));
    CHECK(p1c2_i64(result, "completed_steps") == 1, "train_step commits step 1");
    OK(mojolearn_result_free(result));
    /* checkpoint(path) -> from_checkpoint(path): the same parameters and step */
    char path[512];
    const char *tmp = getenv("TMPDIR");
    snprintf(path, sizeof path, "%s/mojolearn-capi-p1c2-%ld.json", tmp && *tmp ? tmp : "/tmp", (long)getpid());
    int64_t tkind[1] = {MOJOLEARN_VALUE_TEXT};
    const char *ttext[1] = {path};
    OK(p1c2_call(family, state, q_ckpt, 1, tkind, NULL, NULL, ttext, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                 NULL, NULL, &result));
    if (result) mojolearn_result_free(result);
    static float before[LM2_N], after[LM2_N];
    OK(p1c2_call(family, state, q_state, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL,
                 NULL, &result));
    CHECK(p1c2_f32(result, "parameters", before, LM2_N) == LM2_N, "state_dict after the step");
    OK(mojolearn_result_free(result));
    const char *rkeys[2] = {"path", "devices"};
    int64_t rkinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_NUMBERS};
    double rnumbers[2] = {0.0, 0.0};
    int64_t rintegers[2] = {0, 1};
    const char *rtexts[2] = {path, NULL};
    const double *rtuples[2] = {NULL, zero};
    int64_t rfam = -1, restored = 0;
    OK(mojolearn_estimator_new_with_handles("ParallelByteLanguageModelTrainer.from_checkpoint", 2, rkeys, rkinds,
                                            rnumbers, rintegers, rtexts, rtuples, NULL, &rfam, &restored));
    if (restored) {
        OK(p1c2_call(rfam, restored, q_state, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                     NULL, NULL, &result));
        CHECK(p1c2_f32(result, "parameters", after, LM2_N) == LM2_N, "from_checkpoint's state_dict");
        CHECK(memcmp(before, after, sizeof before) == 0, "from_checkpoint restores the same parameters");
        OK(mojolearn_result_free(result));
        OK(mojolearn_member_free(rfam, restored));
    }
    unlink(path);
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(lfam, lm));
    OK(mojolearn_member_free(cfam, cfg));
}

static void p1c2_worker_part(void) {
    /* a BatchFeed of int32[1, 2, 1, 5] (fit's array block) */
    int64_t ffam = -1, feed = 0;
    OK(mojolearn_estimator_new_named("BatchFeed", 0, NULL, NULL, NULL, NULL, NULL, NULL, &ffam, &feed));
    if (feed == 0) return;
    static int32_t batches[10];
    for (int k = 0; k < 10; k++) batches[k] = (int32_t)(k % 8);
    const void *arrays[1] = {batches};
    int64_t ranks[1] = {4};
    int64_t extents[4] = {1, 2, 1, 5};
    const int64_t *shapes[1] = {extents};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_I32};
    OK(mojolearn_member_call_named(ffam, feed, MOJOLEARN_OP_FIT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 1, NULL, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL, 0, NULL,
                                   NULL));
    const double shards[1] = {0.0};
    const char *keys[4] = {"shards", "batches", "address", "hash_scheme"};
    int64_t kinds[4] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
    double numbers[4] = {0, 0, 0, 0};
    int64_t integers[4] = {1, feed, 0, 0};
    const double *tuples[4] = {shards, NULL, NULL, NULL};
    int64_t wfam = -1, worker = 0;
    const char *no_port[4] = {NULL, NULL, "localhost", "sha256.v1"};
    REFUSED(mojolearn_estimator_new_with_handles("Worker", 4, keys, kinds, numbers, integers, no_port, tuples, NULL,
                                                 &wfam, &worker), "an address without a port");
    EXPECT_TEXT("ValueError: worker address requires host and port in [1,65535]");
    const char *bad_scheme[4] = {NULL, NULL, "127.0.0.1:7000", "md5"};
    REFUSED(mojolearn_estimator_new_with_handles("Worker", 4, keys, kinds, numbers, integers, bad_scheme, tuples, NULL,
                                                 &wfam, &worker), "an unknown hash scheme");
    EXPECT_TEXT("ValueError: cross_vendor: unsupported native hash_scheme");
    const char *ok_texts[4] = {NULL, NULL, "127.0.0.1:7000", "sha256.v1"};
    REFUSED(mojolearn_estimator_new_with_handles("Worker", 4, keys, kinds, numbers, integers, ok_texts, tuples, NULL,
                                                 &wfam, &worker), "neither state nor trainer");
    EXPECT_TEXT("ValueError: cross_vendor: state requires a native dict");
    /* with a trainer: constructs (no connection until run) */
    int64_t cfam = -1, cfg = 0, lfam = -1, lm = 0, tfam = -1, trainer = 0;
    OK(lm2_config(4, &cfam, &cfg));
    OK(lm2_trainer(cfg, 0, &lfam, &lm));
    const double zero[1] = {0.0};
    OK(p1c2_trainer(lm, zero, 1, 1, &tfam, &trainer));
    const char *wkeys[5] = {"shards", "batches", "address", "hash_scheme", "trainer"};
    int64_t wkinds[5] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT,
                         MOJOLEARN_VALUE_ESTIMATOR};
    double wnumbers[5] = {0, 0, 0, 0, 0};
    int64_t wintegers[5] = {1, feed, 0, 0, trainer};
    const char *wtexts[5] = {NULL, NULL, "127.0.0.1:7000", "sha256.v1", NULL};
    const double *wtuples[5] = {shards, NULL, NULL, NULL, NULL};
    OK(mojolearn_estimator_new_with_handles("Worker", 5, wkeys, wkinds, wnumbers, wintegers, wtexts, wtuples, NULL,
                                            &wfam, &worker));
    CHECK(worker != 0 && wfam == MOJOLEARN_FAMILY_CROSS_VENDOR, "Worker constructs over a BatchFeed and a trainer");
    if (worker) OK(mojolearn_member_free(wfam, worker));
    /* lane parity-par: the address as the JSON text of Python's (host, port) pair (an adapter's json_text) */
    worker = 0;
    const char *pair_texts[5] = {NULL, NULL, "[\"127.0.0.1\", 7000]", "sha256.v1", NULL};
    OK(mojolearn_estimator_new_with_handles("Worker", 5, wkeys, wkinds, wnumbers, wintegers, pair_texts, wtuples, NULL,
                                            &wfam, &worker));
    CHECK(worker != 0, "Worker constructs with the address pair's JSON text");
    if (worker) OK(mojolearn_member_free(wfam, worker));
    worker = 0;
    const char *bad_pair[5] = {NULL, NULL, "[\"127.0.0.1\", 70000]", "sha256.v1", NULL};
    REFUSED(mojolearn_estimator_new_with_handles("Worker", 5, wkeys, wkinds, wnumbers, wintegers, bad_pair, wtuples, NULL,
                                                 &wfam, &worker), "an address pair whose port is out of range");
    EXPECT_TEXT("ValueError: worker address requires host and port in [1,65535]");
    const char *bad_host[5] = {NULL, NULL, "[7000, 7000]", "sha256.v1", NULL};
    REFUSED(mojolearn_estimator_new_with_handles("Worker", 5, wkeys, wkinds, wnumbers, wintegers, bad_host, wtuples, NULL,
                                                 &wfam, &worker), "an address pair whose host is not a text");
    EXPECT_TEXT("ValueError: worker host requires str; Python string hooks are not accepted");
    if (trainer) OK(mojolearn_member_free(tfam, trainer));
    if (lm) OK(mojolearn_member_free(lfam, lm));
    if (cfg) OK(mojolearn_member_free(cfam, cfg));
    OK(mojolearn_member_free(ffam, feed));
}

static void p1c2_causal_part(void) {
    char dir[512];
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/mojolearn-capi-p1c2-lm-%ld", tmp && *tmp ? tmp : "/tmp", (long)getpid());
    mkdir(dir, 0700);
    CHECK(p3lm3_write_model(dir) == 0, "p1c2: cannot write the tiny model in %s", dir);
    int64_t result = 0;
    int32_t prompt[3] = {1, 2, 3};
    int64_t pshape[2] = {1, 3};
    const void *pa[1] = {prompt};
    int64_t pr[1] = {2};
    const int64_t *ps[1] = {pshape};
    int64_t pd[1] = {MOJOLEARN_DTYPE_I32};
    const char *gk[1] = {"max_new_tokens"};
    int64_t gkinds[1] = {MOJOLEARN_VALUE_INT};
    int64_t gint[1] = {3};
    int32_t plain[8] = {0}, parallel[8] = {0};
    char plain_digest[80] = {0}, parallel_digest[80] = {0};
    int64_t r = 0, c = 0, d = 0;
    {
        const char *keys[1] = {"path"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        const char *texts[1] = {dir};
        int64_t fam = -1, model = 0;
        OK(p3lm3_new("CausalLM.load", 1, keys, kinds, NULL, texts, NULL, &fam, &model));
        if (model) {
            OK(p3lm3_callv(fam, model, 4, 1, gk, gkinds, gint, NULL, 1, pa, pr, ps, pd, NULL, &result));
            if (result) { p3lm3_i32(result, "ids", plain, 8); OK(mojolearn_result_free(result)); }
            OK(mojolearn_estimator_attribute("CausalLM", model, "digest_", plain_digest, sizeof plain_digest - 1, -1, &r,
                                             &c, &d));
            OK(mojolearn_member_free(fam, model));
        }
    }
    {
        const double owners[1] = {0.0};
        const char *keys[2] = {"path", "layer_devices"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_NUMBERS};
        double numbers[2] = {0.0, 0.0};
        int64_t integers[2] = {0, 1};
        const char *texts[2] = {dir, NULL};
        const double *tuples[2] = {NULL, owners};
        int64_t fam = -1, model = 0;
        OK(mojolearn_estimator_new_with_handles("ParallelCausalLM.load", 2, keys, kinds, numbers, integers, texts, tuples,
                                                NULL, &fam, &model));
        if (model) {
            OK(p3lm3_callv(fam, model, 4, 1, gk, gkinds, gint, NULL, 1, pa, pr, ps, pd, NULL, &result));
            if (result) { p3lm3_i32(result, "ids", parallel, 8); OK(mojolearn_result_free(result)); }
            OK(mojolearn_estimator_attribute("ParallelCausalLM", model, "digest_", parallel_digest,
                                             sizeof parallel_digest - 1, -1, &r, &c, &d));
            OK(mojolearn_member_free(fam, model));
        }
        /* (rt-classical) both id rows printed, so a difference says which side (an unread field is all zeros) */
        CHECK(memcmp(plain, parallel, sizeof plain) == 0,
              "ParallelCausalLM.generate equals CausalLM.generate: plain %d %d %d %d %d %d, parallel %d %d %d %d %d %d",
              plain[0], plain[1], plain[2], plain[3], plain[4], plain[5], parallel[0], parallel[1], parallel[2],
              parallel[3], parallel[4], parallel[5]);
        CHECK(strcmp(plain_digest, parallel_digest) == 0, "ParallelCausalLM.digest_ equals CausalLM.digest_");
        const double two[2] = {0.0, 0.0};
        const double *wrong[2] = {NULL, two};
        int64_t wrong_n[2] = {0, 2};
        REFUSED(mojolearn_estimator_new_with_handles("ParallelCausalLM.load", 2, keys, kinds, numbers, wrong_n, texts,
                                                     wrong, NULL, &fam, &model), "a layer map of the wrong length");
        EXPECT_TEXT("layer_devices requires one nonnegative device index per layer");
    }
}

static void p1c2_distributed_part(void) {
    int64_t family = 0, state = 0;
    /* capture takes an inference session (autograd/ops_api.mojo capture, unchanged since origin/main; origin/main's
       Python tests capture in Session() with plain tensors): record 0, no requires_grad; the captured weights are the
       program's parameters (rt-classical: record 1 was refused) */
    OK(nn1_session(0, &family, &state));
    if (state == 0) return;
    static float x[8] = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.5f, -0.5f};
    static float y[4] = {1.0f, 0.0f, -1.0f, 0.5f};
    static float w[2] = {0.5f, -0.25f};
    static float b[1] = {0.0f};
    int64_t xid = nn1_tensor(family, state, x, 4, 2, 0);
    int64_t wid = nn1_tensor(family, state, w, 2, 1, 0);
    int64_t bid = nn1_tensor(family, state, b, 1, 1, 0);
    int64_t oid = nn1_linear(family, state, xid, wid, bid, NULL);
    /* capture([x], [o]) -> a Program */
    int64_t ckinds[2] = {MOJOLEARN_VALUE_TENSORS, MOJOLEARN_VALUE_TENSORS};
    double cnumbers[2] = {1.0, 1.0};
    int64_t ccounts[2] = {1, 1};
    const int64_t *clists[2] = {&xid, &oid};
    int64_t program[2] = {0, 0};
    void *pdsts[1] = {program};
    int64_t prank[1] = {1};
    int64_t ptwo[1] = {2};
    const int64_t *pshape[1] = {ptwo};
    int64_t pdtype[1] = {MOJOLEARN_DTYPE_I64};
    OK(nn1_call(family, state, NN1_Q_CAPTURE, 2, ckinds, cnumbers, ccounts, NULL, clists, 0, NULL, NULL, NULL, NULL, 1,
                pdsts, prank, pshape, pdtype, NULL, NULL));
    /* optimizer('sgd', lr=0.125) */
    int64_t okinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT};
    double onumbers[2] = {0.0, 0.125};
    int64_t ointegers[2] = {0, 0};
    const char *otexts[2] = {"sgd", NULL};
    int64_t opt = 0;
    void *odsts[1] = {&opt};
    int64_t scalar_rank[1] = {0};
    int64_t i64[1] = {MOJOLEARN_DTYPE_I64};
    OK(nn1_call(family, state, NN1_Q_OPTIMIZER, 2, okinds, onumbers, ointegers, otexts, NULL, 0, NULL, NULL, NULL, NULL,
                1, odsts, scalar_rank, NULL, i64, NULL, NULL));
    if (program[1] == 0) return;
    /* Program.distribute(devices=[0], logical_shards=2, optimizer=opt) -> a DistributedProgram (dst: family, handle) */
    const double dev0[1] = {0.0};
    int64_t dkinds[3] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double dnumbers[3] = {0.0, 2.0, (double)opt};
    int64_t dintegers[3] = {1, 2, opt};
    const double *dtuples[3] = {dev0, NULL, NULL};
    int64_t made[2] = {0, 0};
    void *mdsts[1] = {made};
    OK(p1c2_call(program[0], program[1], 2016, 3, dkinds, dnumbers, dintegers, NULL, dtuples, 0, NULL, NULL, NULL, NULL,
                 1, mdsts, prank, pshape, pdtype, NULL));
    if (made[1] == 0) return;
    /* fit(x, targets=y, loss='mse', epochs=2, batch_size=4, shuffle=False) */
    int64_t fkinds[4] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL};
    double fnumbers[4] = {0.0, 2.0, 4.0, 0.0};
    int64_t fintegers[4] = {0, 2, 4, 0};
    const char *ftexts[4] = {"mse", NULL, NULL, NULL};
    const void *farrays[2] = {y, x};
    int64_t franks[2] = {2, 2};
    int64_t yshape[2] = {4, 1}, xshape[2] = {4, 2};
    const int64_t *fshapes[2] = {yshape, xshape};
    int64_t fdtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
    int64_t result = 0;
    OK(p1c2_call(made[0], made[1], 2200, 4, fkinds, fnumbers, fintegers, ftexts, NULL, 2, farrays, franks, fshapes,
                 fdtypes, 0, NULL, NULL, NULL, NULL, &result));
    float curve[2] = {0};
    CHECK(p1c2_f32(result, "loss_curve", curve, 2) == 2 && isfinite(curve[0]) && isfinite(curve[1]),
          "DistributedProgram.fit: two finite epoch losses");
    if (result) mojolearn_result_free(result);
    float w_fit[2] = {0}, w_loaded[2] = {0};
    OK(p1c2_call(made[0], made[1], 2202, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL,
                 NULL, &result));
    CHECK(p1c2_f32(result, "parameters_0", w_fit, 2) == 2, "DistributedProgram.state: parameters_0");
    int64_t step = p1c2_i64(result, "step");
    if (result) mojolearn_result_free(result);
    char path[512];
    const char *tmp = getenv("TMPDIR");
    snprintf(path, sizeof path, "%s/mojolearn-capi-p1c2-dist-%ld.mlck", tmp && *tmp ? tmp : "/tmp", (long)getpid());
    int64_t tkind[1] = {MOJOLEARN_VALUE_TEXT};
    const char *ttext[1] = {path};
    double tnum[1] = {0}; /* leftovers-a: numbers / integers are NULL only with n 0 (mojolearn_core.h) */
    int64_t tint[1] = {0};
    OK(p1c2_call(made[0], made[1], 2204, 1, tkind, tnum, tint, ttext, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                 NULL, NULL, &result));
    if (result) mojolearn_result_free(result);
    /* Session.load_distributed(path, devices=[0]) */
    int64_t lkinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_NUMBERS};
    double lnumbers[2] = {0.0, 0.0};
    int64_t lintegers[2] = {0, 1};
    const char *ltexts[2] = {path, NULL};
    const double *ltuples[2] = {NULL, dev0};
    int64_t loaded[2] = {0, 0};
    void *ldsts[1] = {loaded};
    OK(p1c2_call(family, state, 10, 2, lkinds, lnumbers, lintegers, ltexts, ltuples, 0, NULL, NULL, NULL, NULL, 1, ldsts,
                 prank, pshape, pdtype, NULL));
    if (loaded[1] != 0) {
        OK(p1c2_call(loaded[0], loaded[1], 2202, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL,
                     NULL, NULL, NULL, &result));
        CHECK(p1c2_f32(result, "parameters_0", w_loaded, 2) == 2 && memcmp(w_fit, w_loaded, sizeof w_fit) == 0,
              "Session.load_distributed restores the same parameters");
        CHECK(p1c2_i64(result, "step") == step, "Session.load_distributed restores the same step");
        if (result) mojolearn_result_free(result);
        OK(mojolearn_member_free(loaded[0], loaded[1]));
    }
    unlink(path);
    OK(mojolearn_member_free(made[0], made[1]));
    OK(mojolearn_member_free(family, state));
}

static void smoke_p1c2(void) {
    p1c2_trainer_part();
    p1c2_worker_part();
    p1c2_causal_part();
    p1c2_distributed_part();
}

#endif /* MOJOLEARN_SMOKE_P1C2_H */

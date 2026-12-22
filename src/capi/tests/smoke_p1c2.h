/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p1c2.h: lane P1c2's names through the C library (2026-12-07), included by capi_smoke.c AFTER
 * smoke_p1c.h, smoke_p3lm2.h, smoke_p3lm3.h and smoke_p3nn1.h (it reuses smoke_p3lm3.h's p3lm3_write_model / p3lm3_new
 * / p3lm3_callv / p3lm3_i32). Part "p1c2".
 *
 * THE DECIDING TEST:
 *   causal       CausalLM.load(dir, devices=[0]) of smoke_p3lm3.h's tiny model (its one layer placed on device 0)
 *                generates the same ids and has the same digest_ as CausalLM.load(dir) (the placement's contract:
 *                agreement with the plain path); a layer map of the wrong length is refused in words
 *                (lane w540-p4, NO_DUPLICATES P4: was the class the retired layer-placed causal LM class.load(dir, layer_devices=[0]))
 *
 * It stays in C: the model directory it loads is written here (a safetensors file of computed weights and its
 * config.json in a directory), bytes the member case form would carry as a printed hex file. Lane conv-b (2026-12-09)
 * moved the trainer (then the retired multi-device byte LM trainer class, now LanguageModelTrainer(devices=), lane w540-p4: refusals,
 * the CPU library's by-design refusal, the GPU state_dict / train_step / save -> load walk (lane w685: were
 * export_checkpoint -> from_checkpoint)), worker (Worker's construction refusals and
 * constructions) and distributed (Program.distribute -> fit) parts to member cases conv_b.p1c2_* of
 * capi/tests/member_cases_conv_b.json (recoverable at 5962180d95).
 */
#ifndef MOJOLEARN_SMOKE_P1C2_H
#define MOJOLEARN_SMOKE_P1C2_H

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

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
        const char *keys[2] = {"path", "devices"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_NUMBERS};
        double numbers[2] = {0.0, 0.0};
        int64_t integers[2] = {0, 1};
        const char *texts[2] = {dir, NULL};
        const double *tuples[2] = {NULL, owners};
        int64_t fam = -1, model = 0;
        OK(mojolearn_estimator_new_with_handles("CausalLM.load", 2, keys, kinds, numbers, integers, texts, tuples,
                                                NULL, &fam, &model));
        if (model) {
            OK(p3lm3_callv(fam, model, 4, 1, gk, gkinds, gint, NULL, 1, pa, pr, ps, pd, NULL, &result));
            if (result) { p3lm3_i32(result, "ids", parallel, 8); OK(mojolearn_result_free(result)); }
            OK(mojolearn_estimator_attribute("CausalLM", model, "digest_", parallel_digest,
                                             sizeof parallel_digest - 1, -1, &r, &c, &d));
            OK(mojolearn_member_free(fam, model));
        }
        /* (rt-classical) both id rows printed, so a difference says which side (an unread field is all zeros) */
        CHECK(memcmp(plain, parallel, sizeof plain) == 0,
              "CausalLM(devices).generate equals CausalLM.generate: plain %d %d %d %d %d %d, placed %d %d %d %d %d %d",
              plain[0], plain[1], plain[2], plain[3], plain[4], plain[5], parallel[0], parallel[1], parallel[2],
              parallel[3], parallel[4], parallel[5]);
        CHECK(strcmp(plain_digest, parallel_digest) == 0, "CausalLM(devices).digest_ equals CausalLM.digest_");
        const double two[2] = {0.0, 0.0};
        const double *wrong[2] = {NULL, two};
        int64_t wrong_n[2] = {0, 2};
        REFUSED(mojolearn_estimator_new_with_handles("CausalLM.load", 2, keys, kinds, numbers, wrong_n, texts,
                                                     wrong, NULL, &fam, &model), "a layer map of the wrong length");
        EXPECT_TEXT("ValueError: devices requires one nonnegative device index per layer");
    }
}

static void smoke_p1c2(void) {
    p1c2_causal_part();
}

#endif /* MOJOLEARN_SMOKE_P1C2_H */

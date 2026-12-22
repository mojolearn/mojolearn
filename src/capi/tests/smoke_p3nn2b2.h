/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3nn2b2.h: the NN_OPTIM family (66: the ten torch-style optimizers, nn.ParamGroup) through the C
 * library (lane nn2b2, 2026-12-07), included by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT /
 * last_error) and after smoke_p3nn2b.h (its n2b_f64 / n2b_new / n2b_field). Part "p3nn2b2".
 *
 * THE CASES (LIGHT: a few float32 values each, every expected value exact by the update's definition: powers of two):
 *   SGD(lr=0.5): bind_params(p) then step([g]) writes p - 0.5 g into the caller's p IN PLACE; state_dict t == 1;
 *   SGD(lr=1.0) with two nn.ParamGroup (lr 0.5 and 0.25, one array each): each group steps with its own rate (the
 *     door's pg_training_construct / pg_training_operation);
 *   RMSprop(lr=0.25): one step moves every parameter against its gradient's sign; state_dict t == 1;
 *   refusals in the doors' words: SGD(nesterov=True) with momentum 0 (training/optimizer_config.mojo:50), a step with
 *     a gradient count that is not the registry's (training/optim_member.mojo, the door's words).
 * Every method is mojolearn_member_call_named: op PREDICT with flags = query + 1 (training/optim_member.mojo Q_*),
 * the params (held by the adapter) the leading arrays of the block, a RESULT read with mojolearn_result_get.
 */
#ifndef MOJOLEARN_SMOKE_P3NN2B2_H
#define MOJOLEARN_SMOKE_P3NN2B2_H

#include <math.h>
#include <string.h>

/* training/optim_member.mojo Q_* */
enum { N2B2_BIND = 0, N2B2_STEP = 1, N2B2_STATE_DICT = 4 };

/* one admit call: keywords, an array block of `na` float32 rank-1 arrays of `len` each, a RESULT */
static int64_t n2b2_call(int64_t family, int64_t state, int64_t query, int64_t nk, const char *const *keys,
                         const int64_t *kinds, const double *numbers, const int64_t *integers,
                         const int64_t *const *handles, int64_t na, float *const *arrays, const int64_t *lens,
                         int64_t *result) {
    int64_t ranks[8], dtypes[8];
    const int64_t *shapes[8];
    for (int64_t i = 0; i < na && i < 8; i++) {
        ranks[i] = 1;
        dtypes[i] = MOJOLEARN_DTYPE_F32;
        shapes[i] = &lens[i];
    }
    double value = 0.0;
    *result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                       0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, nk, nk ? keys : NULL,
                                       nk ? kinds : NULL, nk ? numbers : NULL, nk ? integers : NULL, NULL, NULL,
                                       handles, na, NULL, (const void *const *)arrays, na ? ranks : NULL,
                                       na ? shapes : NULL, na ? dtypes : NULL, 0, NULL, NULL, NULL, NULL, query + 1,
                                       &value, result);
}

/* state_dict()['state'][0]['step'] (lane w690: the optimizers' state_dict is PyTorch's layout since lanes w655 /
   w667, the RESULT keys "state.<i>.<buffer>", "step" a float; was the flat "t" counter); -1 when absent */
static double n2b2_step(int64_t result) {
    double t[1] = {-1.0};
    int64_t n = n2b_field(result, "state.0.step", t, 8, MOJOLEARN_DTYPE_F64);
    return n == 1 ? t[0] : -1.0;
}

static void n2b2_sgd(void) {
    int64_t family = -1, state = 0, result = 0;
    const char *keys[1] = {"lr"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
    double num[1] = {0.5};
    int64_t ints[1] = {0};
    OK(n2b_new("SGD", 1, keys, kinds, num, ints, &family, &state));
    if (state == 0) return;
    float p[4] = {1.0f, 2.0f, -1.0f, 0.5f};
    float g[4] = {0.5f, -1.0f, 0.25f, 2.0f};
    int64_t lens[2] = {4, 4};
    float *bind[1] = {p};
    OK(n2b2_call(family, state, N2B2_BIND, 0, NULL, NULL, NULL, NULL, NULL, 1, bind, lens, &result));
    if (result) mojolearn_result_free(result);
    float *step[2] = {p, g};
    OK(n2b2_call(family, state, N2B2_STEP, 0, NULL, NULL, NULL, NULL, NULL, 2, step, lens, &result));
    if (result) mojolearn_result_free(result);
    CHECK(p[0] == 0.75f && p[1] == 2.5f && p[2] == -1.125f && p[3] == -0.5f,
          "SGD(lr=0.5).step: p = [%g, %g, %g, %g] (expected [0.75, 2.5, -1.125, -0.5], in place)", p[0], p[1], p[2], p[3]);
    OK(n2b2_call(family, state, N2B2_STATE_DICT, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, &result));
    /* (lane w690: torch's SGD keeps no state without momentum (torch/optim/sgd.py; training/optim_member.mojo
       `state_dict`): no entry for tensor 0, where the flat form's t counted the step) */
    CHECK(n2b2_step(result) < 0.0, "SGD(momentum=0).state_dict has a state entry for tensor 0");
    if (result) mojolearn_result_free(result);
    /* a step with two gradients for one parameter: the door's count refusal */
    float g2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float *bad[3] = {p, g, g2};
    int64_t lens3[3] = {4, 4, 4};
    REFUSED(n2b2_call(family, state, N2B2_STEP, 0, NULL, NULL, NULL, NULL, NULL, 3, bad, lens3, &result),
            "SGD.step with 2 gradients for 1 parameter");
    EXPECT_TEXT("ValueError: mojolearn.SGD.step: 2 gradients for 1 parameter tensors");
    OK(mojolearn_member_free(family, state));
    /* lane csmoke2-b: SGD(nesterov=True) with momentum 0 is the member case
       csmoke_b.p3nn2b2_sgd_nesterov_without_momentum; the steps above update the lent parameters in place (a C
       interface lifetime rule) and pass their arrays positionally, so they stay */
}

static void n2b2_groups(void) {
    int64_t gfam = -1, g1 = 0, g2 = 0, family = -1, state = 0, result = 0;
    const char *gkeys[2] = {"params", "lr"};
    int64_t gkinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT};
    double gnum1[2] = {1.0, 0.5};
    int64_t gint1[2] = {1, 0};
    double gnum2[2] = {1.0, 0.25};
    int64_t gint2[2] = {1, 0};
    OK(n2b_new("ParamGroup", 2, gkeys, gkinds, gnum1, gint1, &gfam, &g1));
    OK(n2b_new("ParamGroup", 2, gkeys, gkinds, gnum2, gint2, &gfam, &g2));
    const char *keys[1] = {"lr"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
    double num[1] = {1.0};
    int64_t ints[1] = {0};
    OK(n2b_new("SGD", 1, keys, kinds, num, ints, &family, &state));
    if (state == 0 || g1 == 0 || g2 == 0) return;
    float p1[2] = {1.0f, 2.0f}, p2[2] = {-1.0f, 0.5f};
    float d1[2] = {0.5f, -1.0f}, d2[2] = {0.25f, 2.0f};
    int64_t lens[4] = {2, 2, 2, 2};
    const char *bkeys[1] = {"groups"};
    int64_t bkinds[1] = {MOJOLEARN_VALUE_ESTIMATOR_LIST};
    double bnum[1] = {2.0};
    int64_t bint[1] = {2};
    int64_t group_handles[2] = {g1, g2};
    const int64_t *bhandles[1] = {group_handles};
    float *bind[2] = {p1, p2};
    OK(n2b2_call(family, state, N2B2_BIND, 1, bkeys, bkinds, bnum, bint, bhandles, 2, bind, lens, &result));
    if (result) mojolearn_result_free(result);
    float *step[4] = {p1, p2, d1, d2};
    OK(n2b2_call(family, state, N2B2_STEP, 0, NULL, NULL, NULL, NULL, NULL, 4, step, lens, &result));
    if (result) mojolearn_result_free(result);
    CHECK(p1[0] == 0.75f && p1[1] == 2.5f && p2[0] == -1.0625f && p2[1] == 0.0f,
          "SGD with groups (lr 0.5, 0.25): p1 [%g, %g], p2 [%g, %g] (expected [0.75, 2.5], [-1.0625, 0])",
          p1[0], p1[1], p2[0], p2[1]);
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(gfam, g1));
    OK(mojolearn_member_free(gfam, g2));
}

static void n2b2_rmsprop(void) {
    int64_t family = -1, state = 0, result = 0;
    const char *keys[1] = {"lr"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
    double num[1] = {0.25};
    int64_t ints[1] = {0};
    OK(n2b_new("RMSprop", 1, keys, kinds, num, ints, &family, &state));
    if (state == 0) return;
    float p[4] = {1.0f, 2.0f, -1.0f, 0.5f};
    const float before[4] = {1.0f, 2.0f, -1.0f, 0.5f};
    float g[4] = {0.5f, -1.0f, 0.25f, 2.0f};
    int64_t lens[2] = {4, 4};
    float *bind[1] = {p};
    OK(n2b2_call(family, state, N2B2_BIND, 0, NULL, NULL, NULL, NULL, NULL, 1, bind, lens, &result));
    if (result) mojolearn_result_free(result);
    float *step[2] = {p, g};
    OK(n2b2_call(family, state, N2B2_STEP, 0, NULL, NULL, NULL, NULL, NULL, 2, step, lens, &result));
    if (result) mojolearn_result_free(result);
    int64_t against = 0;
    for (int i = 0; i < 4; i++)
        if ((g[i] > 0.0f && p[i] < before[i]) || (g[i] < 0.0f && p[i] > before[i])) against++;
    CHECK(against == 4, "RMSprop.step: %lld of 4 parameters moved against their gradient", (long long)against);
    OK(n2b2_call(family, state, N2B2_STATE_DICT, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, &result));
    CHECK(n2b2_step(result) == 1.0, "RMSprop.state_dict: state[0]['step'] is not 1 after one step");
    if (result) mojolearn_result_free(result);
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3nn2b2(void) {
    n2b2_sgd();
    n2b2_groups();
    n2b2_rmsprop();
}

#endif /* MOJOLEARN_SMOKE_P3NN2B2_H */

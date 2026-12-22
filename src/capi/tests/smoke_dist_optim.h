/* SPDX-License-Identifier: Apache-2.0
 * Smoke part `dist_optim` (lane dist-optim, 2026-12-07): the optimizers' gradient all-reduce through the C library,
 * expectations derived by hand (every value exact in float32):
 *
 *   SGD(lr=0.5, momentum=0.9), p = [1, 2, -1, 0.5], two replicas g_a = [0.5, -1, 0.25, 2], g_b = [1.5, 1, -0.25, 0]:
 *   step_all_reduce([[g_a], [g_b]]) averages as DistributedDataParallel (each / 2, then summed in rank order):
 *   mean = [1, 0, 0, 1], so p becomes [0.5, 2, -1, 0] in place (a first momentum step is the plain step);
 *   state_dict()['state'][0]['step'] == 1.
 *   step_all_reduce with world_size=3 and two replica lists, not joined: refused in the member's words.
 *   leave() without join(): refused.
 *
 * Reuses smoke_p3nn2b2.h's n2b2_call / n2b2_step (include this part after it). training/optim_member.mojo Q_*.
 */
#ifndef MOJOLEARN_SMOKE_DIST_OPTIM_H
#define MOJOLEARN_SMOKE_DIST_OPTIM_H

enum { DOPT_STEP_ALL_REDUCE = 31, DOPT_LEAVE = 33 };

static void smoke_dist_optim(void) {
    int64_t family = -1, state = 0, result = 0;
    /* lane w690: momentum=0.9, so the optimizer keeps PyTorch's state (torch's SGD keeps none without momentum, and
       the state_dict is PyTorch's layout since lanes w655 / w667: state[0]['step'], was the flat t); its first step
       is the plain step (the buffer starts as the gradient, dampening 0), so the expected p is unchanged */
    const char *keys[2] = {"lr", "momentum"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT};
    double num[2] = {0.5, 0.9};
    int64_t ints[2] = {0, 0};
    OK(n2b_new("SGD", 2, keys, kinds, num, ints, &family, &state));
    if (state == 0) return;
    float p[4] = {1.0f, 2.0f, -1.0f, 0.5f};
    float ga[4] = {0.5f, -1.0f, 0.25f, 2.0f};
    float gb[4] = {1.5f, 1.0f, -0.25f, 0.0f};
    int64_t lens[3] = {4, 4, 4};
    float *bind[1] = {p};
    OK(n2b2_call(family, state, N2B2_BIND, 0, NULL, NULL, NULL, NULL, NULL, 1, bind, lens, &result));
    if (result) mojolearn_result_free(result);
    float *block[3] = {p, ga, gb};
    OK(n2b2_call(family, state, DOPT_STEP_ALL_REDUCE, 0, NULL, NULL, NULL, NULL, NULL, 3, block, lens, &result));
    if (result) mojolearn_result_free(result);
    CHECK(p[0] == 0.5f && p[1] == 2.0f && p[2] == -1.0f && p[3] == 0.0f,
          "SGD(lr=0.5).step_all_reduce: p = [%g, %g, %g, %g] (expected [0.5, 2, -1, 0], in place)", p[0], p[1], p[2],
          p[3]);
    OK(n2b2_call(family, state, N2B2_STATE_DICT, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, &result));
    CHECK(n2b2_step(result) == 1.0, "SGD.state_dict: state[0]['step'] is not 1 after one step_all_reduce");
    if (result) mojolearn_result_free(result);
    /* world_size larger than the replicas given, not joined */
    const char *wkeys[1] = {"world_size"};
    int64_t wkinds[1] = {MOJOLEARN_VALUE_INT};
    double wnum[1] = {3.0};
    int64_t wint[1] = {3};
    REFUSED(n2b2_call(family, state, DOPT_STEP_ALL_REDUCE, 1, wkeys, wkinds, wnum, wint, NULL, 3, block, lens, &result),
            "SGD.step_all_reduce(world_size=3) with 2 replicas, not joined");
    EXPECT_TEXT("ValueError: mojolearn.SGD.step_all_reduce: world_size=3 with 2 replica gradient lists: the other "
                "replicas' gradients are in other processes; join() their Coordinator first");
    REFUSED(n2b2_call(family, state, DOPT_LEAVE, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, &result),
            "SGD.leave() without join()");
    EXPECT_TEXT("RuntimeError: mojolearn optimizer: leave() without join()");
    OK(mojolearn_member_free(family, state));
}

#endif

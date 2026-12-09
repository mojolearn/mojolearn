/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3nn2b.h: the NN_SCHEDULE (67) and NN_GENERATOR (68) families through the C library (lane NN2b
 * OPTIM-FN, 2026-12-07), included by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT /
 * last_error). Part "p3nn2b". (The training functions' cases are capi/tests/function_conformance_nn2b.json.)
 *
 * THE DECIDING TEST (docs/plans/C_LIBRARY_NN_SURFACE.md 14 row NN2b): the oracle fixtures replayed through C, LIGHT
 * (a few values each, copied from the fixture's "out" lines as float64 bit patterns):
 *   checks/oracle_fixtures/generator/Generator.oracle case "uniform_unit" (seed 0, stream 0, uniform on [0, 1)): its
 *     first 4 draws, exactly (each a float32 widened); the next call draws stream 1 (another value)
 *   checks/oracle_fixtures/training/StepLR.oracle case "base" (base_lr 0.1, step_size 30, gamma 0.1): lr_at(1) and
 *     lr_at(31), within the fixture's plain tolerance 1e-7 (torch's float64 against the float32 rate)
 *   WarmupLinearLR: the property of its definition (lr_at(warmup) == peak_lr exactly) and (lane nn2b2) the fixture
 *     checks/oracle_fixtures/training/WarmupLinearLR.oracle case "decay" at ten steps (`n2b_warmup_linear_fixture`).
 * Refusals: the doors' words (training/optimizer_schedule_plan.mojo:49, bindings/generator_draw_native_door.mojo:309,
 * bindings/generator_state_native_pack.mojo:24).
 *
 * Every method is mojolearn_member_call_named: op TRANSFORM with flags = query + 1, X-less (dropout: X), keywords,
 * a RESULT read with mojolearn_result_get.
 */
#ifndef MOJOLEARN_SMOKE_P3NN2B_H
#define MOJOLEARN_SMOKE_P3NN2B_H

#include <math.h>
#include <string.h>

enum { N2B_CAP = 64 };
/* training/generator_member.mojo GEN_Q_*, training/schedule_member.mojo SCHED_Q_* */
enum { N2B_GEN_UNIFORM = 0, N2B_GEN_NORMAL = 1, N2B_GEN_DROPOUT = 6, N2B_GEN_STATE = 8, N2B_GEN_NEXT = 10 };
enum { N2B_LR_AT = 0, N2B_LR_VALUES = 1, N2B_BITS_AT = 2 };

static double n2b_f64(int64_t bits) {
    double d;
    memcpy(&d, &bits, sizeof d);
    return d;
}

static int64_t n2b_new(const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
                       const double *numbers, const int64_t *integers, int64_t *family, int64_t *state) {
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(name, n, n ? keys : NULL, n ? kinds : NULL, n ? numbers : NULL,
                                         n ? integers : NULL, NULL, NULL, family, state);
}

/* one X-less method call (x NULL) or one over X (rows x cols float32), its keywords, a RESULT */
static int64_t n2b_call(int64_t family, int64_t state, int64_t query, const float *x, int64_t rows, int64_t cols,
                        int64_t nk, const char *const *keys, const int64_t *kinds, const double *numbers,
                        const int64_t *integers, int64_t *result) {
    *result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, x, x ? rows : 0, x ? cols : 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                       MOJOLEARN_DTYPE_F32, nk, nk ? keys : NULL, nk ? kinds : NULL,
                                       nk ? numbers : NULL, nk ? integers : NULL, NULL, NULL, NULL, 0, NULL, NULL,
                                       NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, query + 1, NULL, result);
}

/* RESULT field `name` into buf (`width` bytes an element, `want` its dtype); its element count, -1 when refused */
static int64_t n2b_field(int64_t result, const char *name, void *buf, int64_t width, int64_t want) {
    int64_t rows = -1, cols = -1, dtype = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return -1;
    int64_t count = rows * (cols > 0 ? cols : 1);
    CHECK(dtype == want, "RESULT field %s has dtype %lld (expected %lld)", name, (long long)dtype, (long long)want);
    CHECK(count >= 0 && count <= N2B_CAP, "RESULT field %s has %lld elements", name, (long long)count);
    if (dtype != want || count < 0 || count > N2B_CAP) return -1;
    if (count > 0 && mojolearn_result_get(result, name, buf, count * width, -1, &rows, &cols, &dtype) != 0) return -1;
    return count;
}

/* Generator.oracle "uniform_unit": the first 4 of its 37 draws (float64 bit patterns of float32 values) */
static const int64_t n2b_uniform_unit[4] = {4600860201170501632LL, 4606106240118947840LL, 4604801931028725760LL,
                                            4603628914793775104LL};

static void n2b_generator(void) {
    int64_t family = -1, state = 0, result = 0;
    const char *ckeys[1] = {"seed"};
    int64_t ckinds[1] = {MOJOLEARN_VALUE_INT};
    double cnum[1] = {0.0};
    int64_t cint[1] = {0};
    OK(n2b_new("Generator", 1, ckeys, ckinds, cnum, cint, &family, &state));
    if (state == 0) return;
    /* uniform(shape=4): stream 0, the fixture's first 4 draws exactly */
    const char *ukeys[1] = {"shape"};
    int64_t ukinds[1] = {MOJOLEARN_VALUE_INT};
    double unum[1] = {4.0};
    int64_t uint_[1] = {4};
    OK(n2b_call(family, state, N2B_GEN_UNIFORM, NULL, 0, 0, 1, ukeys, ukinds, unum, uint_, &result));
    float got[N2B_CAP];
    int64_t n = n2b_field(result, "values", got, 4, MOJOLEARN_DTYPE_F32);
    CHECK(n == 4, "Generator.uniform(4): %lld values", (long long)n);
    int64_t bad = 0;
    for (int64_t i = 0; i < 4 && n == 4; i++)
        if ((double)got[i] != n2b_f64(n2b_uniform_unit[i])) bad++;
    CHECK(bad == 0, "Generator.uniform(4): %lld of 4 draws differ from Generator.oracle uniform_unit", (long long)bad);
    if (result) mojolearn_result_free(result);
    /* the next call draws stream 1: another first value */
    OK(n2b_call(family, state, N2B_GEN_UNIFORM, NULL, 0, 0, 1, ukeys, ukinds, unum, uint_, &result));
    float again[N2B_CAP];
    n = n2b_field(result, "values", again, 4, MOJOLEARN_DTYPE_F32);
    CHECK(n == 4 && again[0] != got[0], "Generator.uniform: the second call drew the first call's stream");
    if (result) mojolearn_result_free(result);
    /* lane csmoke2-b: state_dict's counter, normal(std=-1), dropout(p=0) and Generator(seed=-1) are the member cases
       csmoke_b.p3nn2b_generator and _generator_negative_seed; the oracle draws as float64 bit patterns (FORM NEEDED
       BITS) and the second stream's other first value (FORM NEEDED ELEMENT) stay */
    OK(mojolearn_member_free(family, state));
}

/* lane nn2b2: checks/oracle_fixtures/training/WarmupLinearLR.oracle case "decay" (PEAK and LOW float64 bit patterns,
 * WARMUP 5, TOTAL 50, items 60, plain tolerance 1e-7): lr_values(60) at ten steps (t, the fixture's out value bits) */
static const int64_t n2b_wl_steps[10] = {1, 2, 5, 6, 7, 28, 49, 50, 51, 60};
static const int64_t n2b_wl_want[10] = {4551510721996783616LL, 4556014321624154112LL, 4562254509136412672LL,
                                        4562153052039113751LL, 4561956767357317211LL, 4557695569270762519LL,
                                        4539847191364271400LL, 4532020583461814272LL, 4532020583461814272LL,
                                        4532020583461814272LL};

static void n2b_warmup_linear_fixture(void) {
    int64_t family = -1, state = 0, result = 0;
    const char *keys[4] = {"peak_lr", "warmup_steps", "total_steps", "min_lr"};
    int64_t kinds[4] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT};
    double num[4] = {n2b_f64(4562254508917369340LL), 5.0, 50.0, n2b_f64(4532020583610935537LL)};
    int64_t ints[4] = {0, 5, 50, 0};
    OK(n2b_new("WarmupLinearLR", 4, keys, kinds, num, ints, &family, &state));
    if (state == 0) return;
    const char *vkeys[1] = {"n"};
    int64_t vkinds[1] = {MOJOLEARN_VALUE_INT};
    double vnum[1] = {60.0};
    int64_t vint[1] = {60};
    OK(n2b_call(family, state, N2B_LR_VALUES, NULL, 0, 0, 1, vkeys, vkinds, vnum, vint, &result));
    float values[N2B_CAP];
    int64_t n = n2b_field(result, "values", values, 4, MOJOLEARN_DTYPE_F32);
    CHECK(n == 60, "WarmupLinearLR.lr_values(60): %lld rates", (long long)n);
    for (int k = 0; k < 10 && n == 60; k++) {
        double want = n2b_f64(n2b_wl_want[k]);
        double got = (double)values[n2b_wl_steps[k] - 1];
        CHECK(fabs(got - want) <= 1e-7 * fabs(want), "WarmupLinearLR.lr_at(%lld) = %.17g (WarmupLinearLR.oracle decay %.17g)",
              (long long)n2b_wl_steps[k], got, want);
    }
    if (result) mojolearn_result_free(result);
    OK(mojolearn_member_free(family, state));
}

static void n2b_schedules(void) {
    int64_t family = -1, state = 0, result = 0;
    const char *keys[3] = {"base_lr", "step_size", "gamma"};
    int64_t kinds[3] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT};
    double num[3] = {0.1, 30.0, 0.1};
    int64_t ints[3] = {0, 30, 0};
    OK(n2b_new("StepLR", 3, keys, kinds, num, ints, &family, &state));
    if (state != 0) {
        /* lane csmoke2-b: lr_at(1) / lr_at(31) against StepLR.oracle base, lr_at(0), StepLR(step_size=0) and
           WarmupLinearLR.lr_at(4) == peak_lr are the member cases csmoke_b.p3nn2b_step_lr*, _warmup_linear_peak;
           lr_values' first and last rates (FORM NEEDED ELEMENT) and the WarmupLinearLR oracle in bit patterns (FORM
           NEEDED BITS) stay */
        /* lr_values(31): 31 float32 rates, the last the step-31 rate */
        const char *vkeys[1] = {"n"};
        int64_t vkinds[1] = {MOJOLEARN_VALUE_INT};
        double vnum[1] = {31.0};
        int64_t vint[1] = {31};
        OK(n2b_call(family, state, N2B_LR_VALUES, NULL, 0, 0, 1, vkeys, vkinds, vnum, vint, &result));
        float values[N2B_CAP];
        int64_t n = n2b_field(result, "values", values, 4, MOJOLEARN_DTYPE_F32);
        CHECK(n == 31 && fabs((double)values[30] - 0.01) <= 1e-7 * 0.01 && fabs((double)values[0] - 0.1) <= 1e-7 * 0.1,
              "StepLR.lr_values(31): %lld rates", (long long)n);
        if (result) mojolearn_result_free(result);
        OK(mojolearn_member_free(family, state));
    }
    n2b_warmup_linear_fixture();
}

static void smoke_p3nn2b(void) {
    n2b_generator();
    n2b_schedules();
}

#endif /* MOJOLEARN_SMOKE_P3NN2B_H */

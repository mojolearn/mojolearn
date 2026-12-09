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
    /* state_dict: seed 0, counter 2 (two streams consumed) */
    OK(n2b_call(family, state, N2B_GEN_STATE, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, &result));
    int64_t counter[1] = {-1};
    n = n2b_field(result, "counter", counter, 8, MOJOLEARN_DTYPE_I64);
    CHECK(n == 1 && counter[0] == 2, "Generator.state_dict: counter %lld (expected 2)", (long long)counter[0]);
    if (result) mojolearn_result_free(result);
    /* normal(shape=2, std=-1): bindings/generator_draw_native_door.mojo:309 */
    const char *nkeys[2] = {"shape", "std"};
    int64_t nkinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT};
    double nnum[2] = {2.0, -1.0};
    int64_t nint[2] = {2, 0};
    REFUSED(n2b_call(family, state, N2B_GEN_NORMAL, NULL, 0, 0, 2, nkeys, nkinds, nnum, nint, &result),
            "Generator.normal with std < 0");
    /* dropout(x, p=0.0): p 0 keeps every element at scale 1 */
    float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const char *dkeys[1] = {"p"};
    int64_t dkinds[1] = {MOJOLEARN_VALUE_FLOAT};
    double dnum[1] = {0.0};
    int64_t dint[1] = {0};
    OK(n2b_call(family, state, N2B_GEN_DROPOUT, x, 2, 2, 1, dkeys, dkinds, dnum, dint, &result));
    float y[N2B_CAP];
    n = n2b_field(result, "values", y, 4, MOJOLEARN_DTYPE_F32);
    CHECK(n == 4 && y[0] == 1.0f && y[1] == 2.0f && y[2] == 3.0f && y[3] == 4.0f,
          "Generator.dropout(p=0): y differs from x");
    if (result) mojolearn_result_free(result);
    OK(mojolearn_member_free(family, state));
    /* Generator(seed=-1): bindings/generator_state_native_pack.mojo:24 */
    cnum[0] = -1.0;
    cint[0] = -1;
    REFUSED(n2b_new("Generator", 1, ckeys, ckinds, cnum, cint, &family, &state), "Generator with a negative seed");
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
        /* StepLR.oracle "base": lr_at(1) 0.1, lr_at(31) 0.01 (plain tolerance 1e-7) */
        const int64_t steps[2] = {1, 31};
        const double want[2] = {0.1, 0.01};
        for (int k = 0; k < 2; k++) {
            const char *tkeys[1] = {"t"};
            int64_t tkinds[1] = {MOJOLEARN_VALUE_INT};
            double tnum[1] = {(double)steps[k]};
            int64_t tint[1] = {steps[k]};
            OK(n2b_call(family, state, N2B_LR_AT, NULL, 0, 0, 1, tkeys, tkinds, tnum, tint, &result));
            double lr[1] = {-1.0};
            int64_t n = n2b_field(result, "lr", lr, 8, MOJOLEARN_DTYPE_F64);
            CHECK(n == 1 && fabs(lr[0] - want[k]) <= 1e-7 * want[k], "StepLR.lr_at(%lld) = %.17g (StepLR.oracle %.17g)",
                  (long long)steps[k], lr[0], want[k]);
            if (result) mojolearn_result_free(result);
        }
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
        /* lr_at(0): steps are one-based (training/optimizer_schedule_plan.mojo optimizer_schedule_refusal) */
        const char *zkeys[1] = {"t"};
        int64_t zkinds[1] = {MOJOLEARN_VALUE_INT};
        double znum[1] = {0.0};
        int64_t zint[1] = {0};
        REFUSED(n2b_call(family, state, N2B_LR_AT, NULL, 0, 0, 1, zkeys, zkinds, znum, zint, &result),
                "StepLR.lr_at(0)");
        EXPECT_TEXT("ValueError: schedule step t is ONE-BASED");
        OK(mojolearn_member_free(family, state));
    }
    /* StepLR(step_size=0): training/optimizer_schedule_plan.mojo:49 */
    ints[1] = 0;
    num[1] = 0.0;
    REFUSED(n2b_new("StepLR", 3, keys, kinds, num, ints, &family, &state), "StepLR with step_size 0");
    EXPECT_TEXT("ValueError: StepLR: step_size must be >= 1");
    /* WarmupLinearLR(peak_lr=0.5, warmup_steps=4): lr_at(4) == peak_lr exactly (the definition) */
    const char *wkeys[2] = {"peak_lr", "warmup_steps"};
    int64_t wkinds[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT};
    double wnum[2] = {0.5, 4.0};
    int64_t wint[2] = {0, 4};
    OK(n2b_new("WarmupLinearLR", 2, wkeys, wkinds, wnum, wint, &family, &state));
    if (state != 0) {
        const char *tkeys[1] = {"t"};
        int64_t tkinds[1] = {MOJOLEARN_VALUE_INT};
        double tnum[1] = {4.0};
        int64_t tint[1] = {4};
        OK(n2b_call(family, state, N2B_LR_AT, NULL, 0, 0, 1, tkeys, tkinds, tnum, tint, &result));
        double lr[1] = {-1.0};
        int64_t n = n2b_field(result, "lr", lr, 8, MOJOLEARN_DTYPE_F64);
        CHECK(n == 1 && lr[0] == 0.5, "WarmupLinearLR.lr_at(4) = %.17g (expected peak_lr 0.5)", lr[0]);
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

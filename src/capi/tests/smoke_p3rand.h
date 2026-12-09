/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3rand.h: the COPULA (52) and RANDSTREAM (53) families through the C library (lane N-RAND, pass 3,
 * 2026-12-06), included by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part
 * "p3rand".
 *
 * THE DECIDING TEST (C_LIBRARY_PASS3_SPEC.md 7.1 row N-RAND): the draws and densities equal the oracle fixtures
 * checks/oracle_fixtures/randstreams and checks/oracle_fixtures/mcrisk (each case below names its file and case; the
 * expected words are copied from its "in" / "out" lines: float32 inputs as their int32 bits, outputs as float64 bits;
 * tolerances from the case's "why" line, exact where it says exact). A random stream's draws are a function of
 * (seed, stream, call, element) only: the fixture's STREAM word is the request's stream id (stream << 32) | call, so
 * the case "seeded" (stream id 3) is RandomStream(20261204) at its fourth call, reached here by load_state_dict. The
 * copulas' samples have no fixture: their checks are properties (shape, range, the same random_state the same bits,
 * another one other bits). Refusals: the Python door's words (bindings/randstreams_door.mojo,
 * bindings/mcrisk_native_door.mojo, mcrisk/mcrisk_run.mojo, randstreams/qmc.mojo; file:line at each case).
 *
 * Every method is mojolearn_member_call_named: RANDSTREAM's methods op TRANSFORM with flags = query + 1, X-less,
 * keywords, a RESULT; a copula's rvs op TRANSFORM (RESULT samples), fit_corr_param TRANSFORM query 0 (RESULT param),
 * logpdf SCORE_SAMPLES, pdf PREDICT, cdf DECISION (X = u, one float32 per row into the dst).
 */
#ifndef MOJOLEARN_SMOKE_P3RAND_H
#define MOJOLEARN_SMOKE_P3RAND_H

#include <math.h>
#include <string.h>

enum { P3R_CAP = 256 };

static double p3r_f64(int64_t bits) {
    double d;
    memcpy(&d, &bits, sizeof d);
    return d;
}

static float p3r_f32(int32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

/* a state by name from up to 4 named values */
static int64_t p3r_new(const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
                       const double *numbers, const int64_t *integers, const char *const *texts,
                       const double *const *tuples, int64_t *family, int64_t *state) {
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(name, n, n ? keys : NULL, n ? kinds : NULL, n ? numbers : NULL,
                                         n ? integers : NULL, texts, tuples, family, state);
}

/* one method call: X (rows x cols float32, NULL: none), keywords, flags = query + 1 (query -1: none), a float32 dst
   of `rows` (NULL: none); *result the RESULT handle (0 none) */
static int64_t p3r_call(int64_t family, int64_t state, int64_t op, int64_t query, const float *x, int64_t rows,
                        int64_t cols, int64_t nk, const char *const *keys, const int64_t *kinds,
                        const double *numbers, const int64_t *integers, const char *const *texts,
                        const double *const *tuples, float *dst, int64_t *result) {
    int64_t n_dst = dst ? 1 : 0;
    void *dsts[1] = {dst};
    int64_t dst_ranks[1] = {1};
    int64_t extent[1] = {rows};
    const int64_t *dst_shapes[1] = {extent};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_F32};
    *result = 0;
    return mojolearn_member_call_named(family, state, op, x, x ? rows : 0, x ? cols : 0, MOJOLEARN_DTYPE_F32, NULL,
                                       0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, nk,
                                       nk ? keys : NULL, nk ? kinds : NULL, nk ? numbers : NULL,
                                       nk ? integers : NULL, texts, tuples, NULL, 0, NULL, NULL, NULL, NULL, NULL,
                                       n_dst, n_dst ? dsts : NULL, n_dst ? dst_ranks : NULL,
                                       n_dst ? dst_shapes : NULL, n_dst ? dst_dtypes : NULL,
                                       query >= 0 ? query + 1 : 0, NULL, result);
}

/* RESULT field `name` into buf (`width` bytes an element, `want` its dtype); its element count, -1 when refused */
static int64_t p3r_field(int64_t result, const char *name, void *buf, int64_t width, int64_t want) {
    int64_t rows = -1, cols = -1, dtype = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return -1;
    int64_t count = rows * (cols > 0 ? cols : 1);
    CHECK(dtype == want, "RESULT field %s has dtype %lld (expected %lld)", name, (long long)dtype, (long long)want);
    CHECK(count >= 0 && count <= P3R_CAP, "RESULT field %s has %lld elements", name, (long long)count);
    if (dtype != want || count < 0 || count > P3R_CAP) return -1;
    if (count > 0 && mojolearn_result_get(result, name, buf, count * width, -1, &rows, &cols, &dtype) != 0) return -1;
    return count;
}

/* lane runtime-decisions: the rank of the RESULT's "values" field and its extents into ext[0 .. 7] (-1 when refused):
 * the core lays a draw out in size's shape (the output's "shape_block"), so the old "shape" field is gone */
static int64_t p3r_values_rank(int64_t result, int64_t *ext) {
    int64_t rank = -1;
    if (mojolearn_result_shape(result, "values", &rank, ext) != 0) return -1;
    return rank;
}

/* the float32 RESULT field `name` equals the fixture's float64 bit patterns exactly (each a float32 widened) */
static void p3r_expect_exact(int64_t result, const char *name, const int64_t *want, int64_t n, const char *what) {
    float got[P3R_CAP];
    int64_t count = p3r_field(result, name, got, 4, MOJOLEARN_DTYPE_F32);
    CHECK(count >= n, "%s: %lld values (expected at least %lld)", what, (long long)count, (long long)n);
    if (count < n) return;
    int64_t bad = 0;
    for (int64_t i = 0; i < n; i++)
        if ((double)got[i] != p3r_f64(want[i])) bad++;
    CHECK(bad == 0, "%s: %lld of %lld values differ from the fixture's", what, (long long)bad, (long long)n);
}

/* a dst of n float32 values within atol + rtol * |want| of the fixture's float64 bit patterns */
static void p3r_expect_close(const float *got, const int64_t *want, int64_t n, double atol, double rtol,
                             const char *what) {
    int64_t bad = 0;
    for (int64_t i = 0; i < n; i++) {
        double w = p3r_f64(want[i]);
        if (!(fabs((double)got[i] - w) <= atol + rtol * fabs(w))) bad++;
    }
    CHECK(bad == 0, "%s: %lld of %lld values outside the fixture's tolerance", what, (long long)bad, (long long)n);
}

/* ---- checks/oracle_fixtures/randstreams/RandomStream.oracle "seed0" (37 draws of RandomStream(0, 0).random) */
static const int64_t p3r_seed0[37] = {
    4600860201170501632LL, 4606106240118947840LL, 4604801931028725760LL, 4603628914793775104LL, 4606932389426364416LL,
    4600194472649687040LL, 4604425593109348352LL, 4585506637980106752LL, 4581263132982247424LL, 4599426242586869760LL,
    4594246155545608192LL, 4598566977470988288LL, 4605267197856579584LL, 4601149523052462080LL, 4603621248277151744LL,
    4601359746669215744LL, 4606592772940496896LL, 4604423186317049856LL, 4606661167610331136LL, 4606434611843563520LL,
    4601783974547685376LL, 4583655446945988608LL, 4604212545014726656LL, 4600075133762142208LL, 4604602867347619840LL,
    4605447464613314560LL, 4605647893020278784LL, 4585137889267941376LL, 4604110811198128128LL, 4586292488146255872LL,
    4604661085092446208LL, 4601825033361293312LL, 4598143696632807424LL, 4603824237021495296LL, 4606648474371358720LL,
    4605774851716677632LL, 4603484899171631104LL};
/* "seeded" (SEED 20261204, stream id 3): the first 16 of its 64 draws */
static const int64_t p3r_seeded[16] = {
    4593855502500233216LL, 4603723688615870464LL, 4607069809589354496LL, 4602752202446995456LL, 4600979240484077568LL,
    4600401636102242304LL, 4604415163855011840LL, 4604720692796063744LL, 4599069152563429376LL, 4603115858938560512LL,
    4606315118874066944LL, 4599831069024321536LL, 4600083301716197376LL, 4599286806473605120LL, 4603392485434064896LL,
    4602135241669214208LL};
/* Sobol.oracle "d2" (Sobol(2, scramble=False).random(64)): its first 16 points (32 values, row-major) */
static const int64_t p3r_sobol_d2[32] = {
    0LL, 0LL, 4602678819172646912LL, 4602678819172646912LL, 4604930618986332160LL, 4598175219545276416LL,
    4598175219545276416LL, 4604930618986332160LL, 4600427019358961664LL, 4600427019358961664LL, 4606056518893174784LL,
    4606056518893174784LL, 4603804719079489536LL, 4593671619917905920LL, 4593671619917905920LL, 4603804719079489536LL,
    4595923419731591168LL, 4599301119452119040LL, 4604367669032910848LL, 4605493568939753472LL, 4606619468846596096LL,
    4589168020290535424LL, 4601552919265804288LL, 4603241769126068224LL, 4599301119452119040LL, 4595923419731591168LL,
    4605493568939753472LL, 4604367669032910848LL, 4603241769126068224LL, 4601552919265804288LL, 4589168020290535424LL,
    4606619468846596096LL};
/* Sobol.oracle "window" (d 6, FIRST 1000): its first 2 points (12 values) */
static const int64_t p3r_sobol_window[12] = {
    4597084504010522624LL, 4591630926336753664LL, 4602845944940068864LL, 4604270912009666560LL, 4598720577312653312LL,
    4606346789962907648LL, 4604657940102643712LL, 4603549632381845504LL, 4581005245965926400LL, 4595536391638614016LL,
    4605203297870020608LL, 4601007561498427392LL};
/* Halton.oracle "d3" (Halton(3, scramble=False).random(40)): its first 4 points (12 values) */
static const int64_t p3r_halton_d3[12] = {
    0LL, 0LL, 0LL, 4602678819172646912LL, 4599676419063152640LL, 4596373779264831488LL, 4598175219545276416LL,
    4604180018690523136LL, 4600877378892201984LL, 4604930618986332160LL, 4592670819523493888LL,
    4603579538775998464LL};

/* ---- checks/oracle_fixtures/mcrisk/GaussianCopula.oracle "logpdf_d2" (corr 0.6): its first 5 points */
static const int32_t p3r_gauss_u[10] = {1031521219, 1047842127, 1061475740, 1040132667, 1040998725,
                                        1046127299, 1062839496, 1060096679, 1058952787, 1045255563};
static const int64_t p3r_gauss_logpdf[5] = {4601565140065333397LL, -4615754782153986273LL, 4602892062619910547LL,
                                            4599563448817283736LL, -4625622825725932248LL};
/* "fit_ties" (40 x 2): the fit's matrix word 1, Python's float (rtol 1e-12) */
static const int32_t p3r_gauss_ties[80] = {
    (int32_t)3212836864u, (int32_t)3221225472u, 1056964608, 1056964608, (int32_t)3204448256u, (int32_t)3221225472u,
    (int32_t)3204448256u, (int32_t)3221225472u, 1056964608, 1056964608, 0, (int32_t)3217031168u,
    (int32_t)3217031168u, (int32_t)3212836864u, (int32_t)3204448256u, 0, 0, (int32_t)3221225472u,
    (int32_t)3204448256u, (int32_t)3217031168u, (int32_t)3204448256u, 1056964608, 1065353216, 1065353216,
    (int32_t)3212836864u, (int32_t)3223322624u, (int32_t)2147483648u, (int32_t)3212836864u, (int32_t)3212836864u,
    (int32_t)3204448256u, (int32_t)2147483648u, (int32_t)3212836864u, (int32_t)2147483648u, 1056964608, 1069547520,
    1069547520, (int32_t)3217031168u, 0, (int32_t)2147483648u, (int32_t)3212836864u, (int32_t)3221225472u,
    (int32_t)3227516928u, (int32_t)3212836864u, 0, 1065353216, 1065353216, (int32_t)3204448256u,
    (int32_t)3223322624u, (int32_t)2147483648u, (int32_t)3223322624u, (int32_t)3204448256u, (int32_t)3221225472u,
    (int32_t)3221225472u, (int32_t)3217031168u, 1065353216, 1069547520, 1056964608, 1056964608,
    (int32_t)3204448256u, (int32_t)3212836864u, 1069547520, 1077936128, 0, 1056964608, 1077936128, 1073741824,
    (int32_t)3204448256u, (int32_t)3217031168u, 0, 1065353216, 1065353216, 1065353216, 1065353216,
    (int32_t)3204448256u, 0, 1069547520, (int32_t)3204448256u, (int32_t)3212836864u, 0, 1056964608};
static const int64_t p3r_gauss_ties_corr = 4605084959230125811LL;
/* ClaytonCopula.oracle "cdf_d2_theta0p5": its first 4 points */
static const int32_t p3r_clayton_u[8] = {1057295194, 1061251598, 1054516374, 1062487638,
                                         1038986615, 1054755544, 1062799622, 1059743004};
static const int64_t p3r_clayton_cdf[4] = {4601291077785277625LL, 4600464845735529104LL, 4590707621267257067LL,
                                           4603409601653294349LL};

/* the RandomStream query codes (randstreams/stream_member.mojo RS_Q_*) and Sobol / Halton's (QMC_Q_*) */
enum {
    P3R_RANDOM = 0, P3R_UNIFORM = 1, P3R_NORMAL = 2, P3R_GAMMA = 6, P3R_INTEGERS = 8, P3R_PERMUTATION = 9,
    P3R_STATE = 10, P3R_LOAD = 11, P3R_QMC_RANDOM = 0, P3R_QMC_BASE2 = 1, P3R_QMC_RESET = 2, P3R_QMC_FORWARD = 3
};

/* one int keyword `key` = v; the RESULT handle or -1 */
static int64_t p3r_int_kw(int64_t family, int64_t state, int64_t query, const char *key, int64_t v) {
    const char *keys[1] = {key};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {(double)v};
    int64_t integers[1] = {v};
    int64_t result = 0;
    int64_t rc = p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, query, NULL, 0, 0, 1, keys, kinds, numbers, integers,
                          NULL, NULL, NULL, &result);
    return rc ? -1 : result;
}

static void p3r_streams(void) {
    int64_t family = -1, state = 0, result = 0;
    int64_t ints[P3R_CAP];

    /* RandomStream.oracle "seed0": the first call of RandomStream(0, 0) draws stream id 0 */
    OK(p3r_new("RandomStream", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_RANDSTREAM, "RandomStream family %lld", (long long)family);
    result = p3r_int_kw(family, state, P3R_RANDOM, "size", 37);
    CHECK(result > 0, "RandomStream.random(37) refused: %s", last_error());
    if (result > 0) {
        p3r_expect_exact(result, "values", p3r_seed0, 37, "RandomStream(0).random(37) vs RandomStream.oracle seed0");
        CHECK(p3r_values_rank(result, ints) == 1 && ints[0] == 37, "random(37) shape");
        OK(mojolearn_result_free(result));
    }
    /* state_dict after one call: seed 0, stream 0, counter 1 (bindings/randstreams_door.mojo:384-394) */
    OK(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_STATE, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL,
                NULL, &result));
    if (result > 0) {
        CHECK(p3r_field(result, "counter", ints, 8, MOJOLEARN_DTYPE_I64) == 1 && ints[0] == 1, "state_dict counter");
        CHECK(p3r_field(result, "seed", ints, 8, MOJOLEARN_DTYPE_I64) == 1 && ints[0] == 0, "state_dict seed");
        OK(mojolearn_result_free(result));
    }
    /* gamma() with no keyword: Python's missing-argument words (randstreams.py:116, shape has no default) */
    REFUSED(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_GAMMA, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                     NULL, NULL, &result), "RandomStream.gamma() without shape");
    EXPECT_TEXT("TypeError: RandomStream.gamma() missing 1 required positional argument: 'shape'");
    /* uniform(low=inf): bindings/randstreams_door.mojo:83-89 `_f32` */
    {
        const char *keys[1] = {"low"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
        double numbers[1] = {INFINITY};
        int64_t integers[1] = {0};
        REFUSED(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_UNIFORM, NULL, 0, 0, 1, keys, kinds, numbers,
                         integers, NULL, NULL, NULL, &result), "RandomStream.uniform(low=inf)");
        EXPECT_TEXT("ValueError: RandomStream.uniform: low must be finite in float32");
    }
    /* integers(5, 5): bindings/randstreams_door.mojo:317-318 */
    {
        const char *keys[2] = {"low", "high"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double numbers[2] = {5.0, 5.0};
        int64_t integers[2] = {5, 5};
        REFUSED(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_INTEGERS, NULL, 0, 0, 2, keys, kinds, numbers,
                         integers, NULL, NULL, NULL, &result), "RandomStream.integers(5, 5)");
        EXPECT_TEXT("ValueError: RandomStream.integers: low >= high");
    }
    OK(mojolearn_member_free(family, state));

    /* RandomStream.oracle "seeded" (stream id 3): RandomStream(20261204) at its fourth call, by load_state_dict */
    {
        const char *keys[1] = {"seed"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {20261204.0};
        int64_t integers[1] = {20261204};
        OK(p3r_new("RandomStream", 1, keys, kinds, numbers, integers, NULL, NULL, &family, &state));
    }
    {
        const char *keys[1] = {"state"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_DICT};
        double numbers[1] = {0.0};
        int64_t integers[1] = {3};
        const char *texts[1] = {"seed\x1fstream\x1f" "counter"};
        double entries[3] = {20261204.0, 0.0, 3.0};
        const double *tuples[1] = {entries};
        OK(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_LOAD, NULL, 0, 0, 1, keys, kinds, numbers, integers,
                    texts, tuples, NULL, &result));
        if (result > 0) {
            CHECK(p3r_field(result, "counter", ints, 8, MOJOLEARN_DTYPE_I64) == 1 && ints[0] == 3,
                  "load_state_dict counter");
            OK(mojolearn_result_free(result));
        }
    }
    result = p3r_int_kw(family, state, P3R_RANDOM, "size", 64);
    CHECK(result > 0, "RandomStream.random(64) refused: %s", last_error());
    if (result > 0) {
        p3r_expect_exact(result, "values", p3r_seeded, 16, "RandomStream(20261204) call 3 vs RandomStream.oracle seeded");
        OK(mojolearn_result_free(result));
    }
    /* load_state_dict without 'counter': bindings/randstreams_door.mojo:407-408 */
    {
        const char *keys[1] = {"state"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_DICT};
        double numbers[1] = {0.0};
        int64_t integers[1] = {2};
        const char *texts[1] = {"seed\x1fstream"};
        double entries[2] = {1.0, 0.0};
        const double *tuples[1] = {entries};
        REFUSED(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_LOAD, NULL, 0, 0, 1, keys, kinds, numbers,
                         integers, texts, tuples, NULL, &result), "load_state_dict without counter");
        EXPECT_TEXT("ValueError: RandomStream.load_state_dict: state must hold 'seed', 'stream' and 'counter'");
    }
    OK(mojolearn_member_free(family, state));

    /* properties: the same seed the same bits; integers in range; a permutation of range(10) */
    {
        int64_t f2 = -1, s2 = 0, r1 = 0, r2 = 0;
        const char *keys[1] = {"seed"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {42.0};
        int64_t integers[1] = {42};
        OK(p3r_new("RandomStream", 1, keys, kinds, numbers, integers, NULL, NULL, &family, &state));
        OK(p3r_new("RandomStream", 1, keys, kinds, numbers, integers, NULL, NULL, &f2, &s2));
        const char *sk[1] = {"size"};
        int64_t skinds[1] = {MOJOLEARN_VALUE_NUMBERS};
        double snum[1] = {0.0};
        int64_t sint[1] = {2};
        double dims[2] = {3.0, 4.0};
        const double *stup[1] = {dims};
        OK(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_NORMAL, NULL, 0, 0, 1, sk, skinds, snum, sint, NULL,
                    stup, NULL, &r1));
        OK(p3r_call(f2, s2, MOJOLEARN_OP_TRANSFORM, P3R_NORMAL, NULL, 0, 0, 1, sk, skinds, snum, sint, NULL, stup,
                    NULL, &r2));
        float a[P3R_CAP], b[P3R_CAP];
        int64_t na = r1 > 0 ? p3r_field(r1, "values", a, 4, MOJOLEARN_DTYPE_F32) : -1;
        int64_t nb = r2 > 0 ? p3r_field(r2, "values", b, 4, MOJOLEARN_DTYPE_F32) : -1;
        CHECK(na == 12 && nb == 12 && memcmp(a, b, 12 * sizeof(float)) == 0,
              "RandomStream(42).normal(size=(3, 4)) twice: %lld / %lld values, not the same bits", (long long)na,
              (long long)nb);
        CHECK(r1 > 0 && p3r_values_rank(r1, ints) == 2 && ints[0] == 3 && ints[1] == 4,
              "normal(size=(3, 4)) shape");
        if (r1 > 0) OK(mojolearn_result_free(r1));
        if (r2 > 0) OK(mojolearn_result_free(r2));
        const char *ik[3] = {"low", "high", "size"};
        int64_t ikinds[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double inum[3] = {1.0, 7.0, 50.0};
        int64_t iint[3] = {1, 7, 50};
        OK(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_INTEGERS, NULL, 0, 0, 3, ik, ikinds, inum, iint, NULL,
                    NULL, NULL, &r1));
        int64_t ni = r1 > 0 ? p3r_field(r1, "values", ints, 8, MOJOLEARN_DTYPE_I64) : -1;
        int64_t out_of_range = 0;
        for (int64_t i = 0; i < ni; i++)
            if (ints[i] < 1 || ints[i] >= 7) out_of_range++;
        CHECK(ni == 50 && out_of_range == 0, "integers(1, 7, size=50): %lld values, %lld outside [1, 7)", (long long)ni,
              (long long)out_of_range);
        if (r1 > 0) OK(mojolearn_result_free(r1));
        r1 = p3r_int_kw(family, state, P3R_PERMUTATION, "x", 10);
        int64_t np = r1 > 0 ? p3r_field(r1, "values", ints, 8, MOJOLEARN_DTYPE_I64) : -1;
        int seen[10] = {0};
        int perm_ok = np == 10;
        for (int64_t i = 0; perm_ok && i < 10; i++) {
            perm_ok = ints[i] >= 0 && ints[i] < 10 && !seen[ints[i]];
            if (perm_ok) seen[ints[i]] = 1;
        }
        CHECK(perm_ok, "permutation(10) is not a permutation of range(10)");
        if (r1 > 0) OK(mojolearn_result_free(r1));
        OK(mojolearn_member_free(family, state));
        OK(mojolearn_member_free(f2, s2));
    }

    /* RandomStream(stream=2**32): bindings/randstreams_door.mojo:202-204 */
    {
        const char *keys[1] = {"stream"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {4294967296.0};
        int64_t integers[1] = {4294967296LL};
        REFUSED(p3r_new("RandomStream", 1, keys, kinds, numbers, integers, NULL, NULL, &family, &state),
                "RandomStream(stream=2**32)");
        EXPECT_TEXT("ValueError: RandomStream: stream must be in [0, 2**32)");
    }
}

static void p3r_qmc(void) {
    int64_t family = -1, state = 0, result = 0;
    const char *dk[2] = {"d", "scramble"};
    int64_t dkinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL};

    /* Sobol.oracle "d2": Sobol(2, scramble=False).random(16), and num_generated 16 */
    {
        double dnum[2] = {2.0, 0.0};
        int64_t dint[2] = {2, 0};
        OK(p3r_new("Sobol", 2, dk, dkinds, dnum, dint, NULL, NULL, &family, &state));
    }
    result = p3r_int_kw(family, state, P3R_QMC_RANDOM, "n", 16);
    CHECK(result > 0, "Sobol.random(16) refused: %s", last_error());
    if (result > 0) {
        p3r_expect_exact(result, "points", p3r_sobol_d2, 32, "Sobol(2).random(16) vs Sobol.oracle d2");
        OK(mojolearn_result_free(result));
    }
    {
        int64_t generated = -1, rows = 0, cols = 0, dtype = -1;
        OK(mojolearn_estimator_attribute("Sobol", state, "num_generated", &generated, 8, MOJOLEARN_DTYPE_I64, &rows,
                                         &cols, &dtype));
        CHECK(generated == 16, "Sobol.num_generated %lld (expected 16)", (long long)generated);
    }
    /* random_base2(2) after 16 points is 20: scipy's balance words (bindings/randstreams_door.mojo:521-525) */
    REFUSED(p3r_int_kw(family, state, P3R_QMC_BASE2, "m", 2) < 0 ? 1 : 0, "Sobol.random_base2(2) after 16 points");
    EXPECT_TEXT("ValueError: The balance properties of Sobol' points require n to be a power of 2. 16 points have been "
                "previously generated, then: n=16+2**2=20. If you still want to do this, the function "
                "'Sobol.random()' can be used.");
    /* reset, then the first point again */
    OK(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_QMC_RESET, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                NULL, NULL, &result));
    if (result > 0) OK(mojolearn_result_free(result));
    result = p3r_int_kw(family, state, P3R_QMC_RANDOM, "n", 1);
    if (result > 0) {
        p3r_expect_exact(result, "points", p3r_sobol_d2, 2, "Sobol(2) after reset: the first point");
        OK(mojolearn_result_free(result));
    }
    OK(mojolearn_member_free(family, state));

    /* Sobol.oracle "window": Sobol(6, scramble=False).fast_forward(1000).random(2) */
    {
        double dnum[2] = {6.0, 0.0};
        int64_t dint[2] = {6, 0};
        OK(p3r_new("Sobol", 2, dk, dkinds, dnum, dint, NULL, NULL, &family, &state));
    }
    result = p3r_int_kw(family, state, P3R_QMC_FORWARD, "n", 1000);
    CHECK(result > 0, "Sobol.fast_forward(1000) refused: %s", last_error());
    if (result > 0) OK(mojolearn_result_free(result));
    result = p3r_int_kw(family, state, P3R_QMC_RANDOM, "n", 2);
    if (result > 0) {
        p3r_expect_exact(result, "points", p3r_sobol_window, 12, "Sobol(6) points 1000-1001 vs Sobol.oracle window");
        OK(mojolearn_result_free(result));
    }
    OK(mojolearn_member_free(family, state));

    /* Sobol.oracle "d_38": randstreams/qmc.mojo:161-162, at NEW (Python's __init__) */
    {
        double dnum[2] = {38.0, 0.0};
        int64_t dint[2] = {38, 0};
        REFUSED(p3r_new("Sobol", 2, dk, dkinds, dnum, dint, NULL, NULL, &family, &state), "Sobol(38)");
        EXPECT_TEXT("ValueError: randstreams: Sobol needs 1 <= d <= 37, got 38");
    }
    /* Sobol(2, optimization='lloyd'): bindings/randstreams_door.mojo:445-446 */
    {
        const char *ok[2] = {"d", "optimization"};
        int64_t okinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
        double onum[2] = {2.0, 0.0};
        int64_t oint[2] = {2, 0};
        const char *otexts[2] = {NULL, "lloyd"};
        REFUSED(p3r_new("Sobol", 2, ok, okinds, onum, oint, otexts, NULL, &family, &state), "Sobol(optimization)");
        EXPECT_TEXT("ValueError: Sobol: optimization must be None; 'random-cd' and 'lloyd' are not offered");
    }

    /* Halton.oracle "d3": Halton(3, scramble=False).random(4) */
    {
        double dnum[2] = {3.0, 0.0};
        int64_t dint[2] = {3, 0};
        OK(p3r_new("Halton", 2, dk, dkinds, dnum, dint, NULL, NULL, &family, &state));
    }
    result = p3r_int_kw(family, state, P3R_QMC_RANDOM, "n", 4);
    CHECK(result > 0, "Halton.random(4) refused: %s", last_error());
    if (result > 0) {
        p3r_expect_exact(result, "points", p3r_halton_d3, 12, "Halton(3).random(4) vs Halton.oracle d3");
        OK(mojolearn_result_free(result));
    }
    OK(mojolearn_member_free(family, state));
}

static void p3r_copulas(void) {
    int64_t family = -1, state = 0, result = 0;
    float u[P3R_CAP] = {0}, dst[P3R_CAP] = {0};

    /* GaussianCopula.oracle "logpdf_d2" (corr 0.6): 3e-4 absolute plus 1e-4 relative */
    {
        const char *keys[1] = {"corr"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
        double numbers[1] = {0.6};
        int64_t integers[1] = {0};
        OK(p3r_new("GaussianCopula", 1, keys, kinds, numbers, integers, NULL, NULL, &family, &state));
        CHECK(family == MOJOLEARN_FAMILY_COPULA, "GaussianCopula family %lld", (long long)family);
    }
    for (int i = 0; i < 10; i++) u[i] = p3r_f32(p3r_gauss_u[i]);
    OK(p3r_call(family, state, MOJOLEARN_OP_SCORE_SAMPLES, -1, u, 5, 2, 0, NULL, NULL, NULL, NULL, NULL, NULL, dst,
                &result));
    p3r_expect_close(dst, p3r_gauss_logpdf, 5, 3e-4, 1e-4, "GaussianCopula(0.6).logpdf vs logpdf_d2");
    /* fit_corr_param on "fit_ties": the one correlation (Python's float), rtol 1e-12 */
    for (int i = 0; i < 80; i++) u[i] = p3r_f32(p3r_gauss_ties[i]);
    OK(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, 0, u, 40, 2, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                &result));
    if (result > 0) {
        double param[4] = {0};
        int64_t np = p3r_field(result, "param", param, 8, MOJOLEARN_DTYPE_F64);
        double want = p3r_f64(p3r_gauss_ties_corr);
        CHECK(np == 1 && fabs(param[0] - want) <= 1e-12 * fabs(want),
              "fit_corr_param on fit_ties: %lld values, %.17g (expected %.17g)", (long long)np, param[0], want);
        OK(mojolearn_result_free(result));
    }
    /* rvs: nobs x k_dim in [0, 1]; random_state 3 twice the same bits, 4 other bits */
    {
        float a[P3R_CAP], b[P3R_CAP], c[P3R_CAP];
        int64_t r[3] = {0, 0, 0};
        int64_t seeds[3] = {3, 3, 4};
        for (int k = 0; k < 3; k++) {
            const char *keys[2] = {"nobs", "random_state"};
            int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
            double numbers[2] = {50.0, (double)seeds[k]};
            int64_t integers[2] = {50, seeds[k]};
            OK(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, -1, NULL, 0, 0, 2, keys, kinds, numbers, integers,
                        NULL, NULL, NULL, &r[k]));
        }
        int64_t na = r[0] > 0 ? p3r_field(r[0], "samples", a, 4, MOJOLEARN_DTYPE_F32) : -1;
        int64_t nb = r[1] > 0 ? p3r_field(r[1], "samples", b, 4, MOJOLEARN_DTYPE_F32) : -1;
        int64_t nc = r[2] > 0 ? p3r_field(r[2], "samples", c, 4, MOJOLEARN_DTYPE_F32) : -1;
        int64_t outside = 0;
        for (int64_t i = 0; i < na; i++)
            if (!(a[i] >= 0.0f && a[i] <= 1.0f)) outside++;
        CHECK(na == 100 && nb == 100 && nc == 100 && outside == 0, "rvs(50): %lld values, %lld outside [0, 1]",
              (long long)na, (long long)outside);
        CHECK(na == 100 && memcmp(a, b, 100 * sizeof(float)) == 0, "rvs(random_state=3) twice: not the same bits");
        CHECK(na == 100 && memcmp(a, c, 100 * sizeof(float)) != 0, "rvs(random_state=3) and (4): the same bits");
        for (int k = 0; k < 3; k++)
            if (r[k] > 0) OK(mojolearn_result_free(r[k]));
    }
    OK(mojolearn_member_free(family, state));

    /* a scalar corr with k_dim 3: mcrisk/mcrisk_run.mojo:391-393, at the call (the door's stage) */
    {
        const char *keys[2] = {"corr", "k_dim"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT};
        double numbers[2] = {0.5, 3.0};
        int64_t integers[2] = {0, 3};
        OK(p3r_new("GaussianCopula", 2, keys, kinds, numbers, integers, NULL, NULL, &family, &state));
        float one[3] = {0.5f, 0.5f, 0.5f};
        REFUSED(p3r_call(family, state, MOJOLEARN_OP_SCORE_SAMPLES, -1, one, 1, 3, 0, NULL, NULL, NULL, NULL, NULL,
                         NULL, dst, &result), "GaussianCopula(corr=0.5, k_dim=3).logpdf");
        EXPECT_TEXT("ValueError: GaussianCopula.logpdf: a scalar corr needs k_dim=2");
        OK(mojolearn_member_free(family, state));
    }
    /* GaussianCopula.oracle "not_positive_definite": a 3 x 3 corr array (mcrisk/mcrisk_run.mojo:328-331) */
    {
        const char *keys[2] = {"corr", "k_dim"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_INT};
        double numbers[2] = {3.0, 3.0};
        int64_t integers[2] = {9, 3};
        double corr[9] = {1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0};
        const double *tuples[2] = {corr, NULL};
        OK(p3r_new("GaussianCopula", 2, keys, kinds, numbers, integers, NULL, tuples, &family, &state));
        float one[3] = {0.5f, 0.5f, 0.5f};
        REFUSED(p3r_call(family, state, MOJOLEARN_OP_SCORE_SAMPLES, -1, one, 1, 3, 0, NULL, NULL, NULL, NULL, NULL,
                         NULL, dst, &result), "GaussianCopula(corr not positive definite).logpdf");
        EXPECT_TEXT("ValueError: GaussianCopula.logpdf: corr is not positive definite");
        OK(mojolearn_member_free(family, state));
    }
    /* StudentTCopula() without df: bindings/mcrisk_native_door.mojo:637-639 */
    OK(p3r_new("StudentTCopula", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    REFUSED(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, -1, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                     &result), "StudentTCopula().rvs()");
    EXPECT_TEXT("ValueError: StudentTCopula.rvs: df is required");
    OK(mojolearn_member_free(family, state));

    /* ClaytonCopula.oracle "cdf_d2_theta0p5": 2e-4 relative plus 5e-5 absolute */
    {
        const char *keys[1] = {"theta"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
        double numbers[1] = {0.5};
        int64_t integers[1] = {0};
        OK(p3r_new("ClaytonCopula", 1, keys, kinds, numbers, integers, NULL, NULL, &family, &state));
    }
    for (int i = 0; i < 8; i++) u[i] = p3r_f32(p3r_clayton_u[i]);
    OK(p3r_call(family, state, MOJOLEARN_OP_DECISION, -1, u, 4, 2, 0, NULL, NULL, NULL, NULL, NULL, NULL, dst,
                &result));
    p3r_expect_close(dst, p3r_clayton_cdf, 4, 5e-5, 2e-4, "ClaytonCopula(0.5).cdf vs cdf_d2_theta0p5");
    /* args=(-1.0,) in place of theta: mcrisk/copula.mojo:93-94 */
    {
        const char *keys[1] = {"args"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_NUMBERS};
        double numbers[1] = {0.0};
        int64_t integers[1] = {1};
        double args[1] = {-1.0};
        const double *tuples[1] = {args};
        REFUSED(p3r_call(family, state, MOJOLEARN_OP_SCORE_SAMPLES, -1, u, 4, 2, 1, keys, kinds, numbers, integers,
                         NULL, tuples, dst, &result), "ClaytonCopula.logpdf(args=(-1.0,))");
        EXPECT_TEXT("ValueError: ClaytonCopula.logpdf: theta must be positive");
    }
    OK(mojolearn_member_free(family, state));
    /* a Gaussian copula has no cdf (Python's _ArchimedeanCopula holds it) */
    OK(p3r_new("GaussianCopula", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    REFUSED(p3r_call(family, state, MOJOLEARN_OP_DECISION, -1, u, 4, 2, 0, NULL, NULL, NULL, NULL, NULL, NULL, dst,
                     &result), "GaussianCopula.cdf");
    OK(mojolearn_member_free(family, state));
}

/* ---- lane AUDIT-P3-N-RAND: what the lane refused or accepted where Python does the other */
static void p3r_audit(void) {
    int64_t family = -1, state = 0, result = 0;
    int64_t ints[P3R_CAP];

    /* size=True / size=2.0: bindings/randstreams_door.mojo:92-101 `_shape` (tuple(True) / tuple(2.0)) */
    OK(p3r_new("RandomStream", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    {
        const char *keys[1] = {"size"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL};
        double numbers[1] = {1.0};
        int64_t integers[1] = {1};
        REFUSED(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_RANDOM, NULL, 0, 0, 1, keys, kinds, numbers,
                         integers, NULL, NULL, NULL, &result), "RandomStream.random(size=True)");
        EXPECT_TEXT("TypeError: 'bool' object is not iterable");
        kinds[0] = MOJOLEARN_VALUE_FLOAT;
        numbers[0] = 2.0;
        integers[0] = 0;
        REFUSED(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_RANDOM, NULL, 0, 0, 1, keys, kinds, numbers,
                         integers, NULL, NULL, NULL, &result), "RandomStream.random(size=2.0)");
        EXPECT_TEXT("TypeError: 'float' object is not iterable");
    }
    OK(mojolearn_member_free(family, state));

    /* a seed as its decimal text: "42" draws what 42 draws; 2**64 - 1 is served (its 64 bits, -1 as int64, in
       state_dict); a str that is not decimal digits and 2**64 are refused in the door's words (`_u64` :68-80) */
    {
        int64_t f1 = -1, s1 = 0, f2 = -1, s2 = 0, r1 = 0, r2 = 0;
        const char *keys[1] = {"seed"};
        int64_t ik[1] = {MOJOLEARN_VALUE_INT};
        double inum[1] = {42.0};
        int64_t iint[1] = {42};
        int64_t tk[1] = {MOJOLEARN_VALUE_TEXT};
        double tnum[1] = {0.0};
        int64_t tint[1] = {0};
        const char *t42[1] = {"42"};
        OK(p3r_new("RandomStream", 1, keys, ik, inum, iint, NULL, NULL, &f1, &s1));
        OK(p3r_new("RandomStream", 1, keys, tk, tnum, tint, t42, NULL, &f2, &s2));
        r1 = p3r_int_kw(f1, s1, P3R_RANDOM, "size", 8);
        r2 = p3r_int_kw(f2, s2, P3R_RANDOM, "size", 8);
        float a[P3R_CAP], b[P3R_CAP];
        int64_t na = r1 > 0 ? p3r_field(r1, "values", a, 4, MOJOLEARN_DTYPE_F32) : -1;
        int64_t nb = r2 > 0 ? p3r_field(r2, "values", b, 4, MOJOLEARN_DTYPE_F32) : -1;
        CHECK(na == 8 && nb == 8 && memcmp(a, b, 8 * sizeof(float)) == 0, "RandomStream(seed='42') differs from 42");
        if (r1 > 0) OK(mojolearn_result_free(r1));
        if (r2 > 0) OK(mojolearn_result_free(r2));
        OK(mojolearn_member_free(f1, s1));
        OK(mojolearn_member_free(f2, s2));
        const char *tmax[1] = {"18446744073709551615"};
        OK(p3r_new("RandomStream", 1, keys, tk, tnum, tint, tmax, NULL, &family, &state));
        OK(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_STATE, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                    NULL, NULL, &result));
        if (result > 0) {
            CHECK(p3r_field(result, "seed", ints, 8, MOJOLEARN_DTYPE_I64) == 1 && ints[0] == -1,
                  "RandomStream(seed=2**64 - 1).state_dict seed (its 64 bits as int64: -1)");
            OK(mojolearn_result_free(result));
        }
#ifdef MOJOLEARN_VALUE_INTEGERS
        /* load_state_dict of state_dict's three int64 words (exact past 2**53): the seed's 64 bits, stream 0,
           counter 3, then the same draws as RandomStream(seed=2**64 - 1) at its fourth call */
        {
            const char *lk[1] = {"state"};
            int64_t lkinds[1] = {MOJOLEARN_VALUE_INTEGERS};
            double lnum[1] = {0.0};
            int64_t lint[1] = {3};
            int64_t words[3] = {-1, 0, 3};
            const double *ltup[1] = {(const double *)words};
            OK(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_LOAD, NULL, 0, 0, 1, lk, lkinds, lnum, lint, NULL,
                        ltup, NULL, &result));
            if (result > 0) OK(mojolearn_result_free(result));
            OK(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, P3R_STATE, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                        NULL, NULL, &result));
            if (result > 0) {
                CHECK(p3r_field(result, "seed", ints, 8, MOJOLEARN_DTYPE_I64) == 1 && ints[0] == -1,
                      "load_state_dict([-1, 0, 3]) seed");
                CHECK(p3r_field(result, "counter", ints, 8, MOJOLEARN_DTYPE_I64) == 1 && ints[0] == 3,
                      "load_state_dict([-1, 0, 3]) counter");
                OK(mojolearn_result_free(result));
            }
        }
#endif
        OK(mojolearn_member_free(family, state));
        const char *tbad[1] = {"0x10"};
        REFUSED(p3r_new("RandomStream", 1, keys, tk, tnum, tint, tbad, NULL, &family, &state),
                "RandomStream(seed='0x10')");
        EXPECT_TEXT("TypeError: RandomStream: seed must be an integer");
        const char *tover[1] = {"18446744073709551616"};
        REFUSED(p3r_new("RandomStream", 1, keys, tk, tnum, tint, tover, NULL, &family, &state),
                "RandomStream(seed=2**64)");
        EXPECT_TEXT("ValueError: RandomStream: seed must be in [0, 2**64)");
    }

    /* a copula's parameters are converted at each CALL (bindings/mcrisk_native_door.mojo:619 int(k_dim)): k_dim='x'
       constructs, and every call refuses it in int()'s words */
    {
        const char *keys[1] = {"k_dim"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        double numbers[1] = {0.0};
        int64_t integers[1] = {0};
        const char *texts[1] = {"x"};
        OK(p3r_new("GaussianCopula", 1, keys, kinds, numbers, integers, texts, NULL, &family, &state));
        REFUSED(p3r_call(family, state, MOJOLEARN_OP_TRANSFORM, -1, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL,
                         NULL, &result), "GaussianCopula(k_dim='x').rvs()");
        EXPECT_TEXT("ValueError: invalid literal for int() with base 10: 'x'");
        float one[2] = {0.5f, 0.5f};
        float dst[1] = {0.0f};
        REFUSED(p3r_call(family, state, MOJOLEARN_OP_PREDICT, -1, one, 1, 2, 0, NULL, NULL, NULL, NULL, NULL, NULL, dst,
                         &result), "GaussianCopula(k_dim='x').pdf(u)");
        EXPECT_TEXT("ValueError: invalid literal for int() with base 10: 'x'");
        OK(mojolearn_member_free(family, state));
    }

    /* a point outside the open unit cube (NaN included) is data, not refused: its density is NaN (mcrisk.py:886) */
    {
        const char *keys[1] = {"theta"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
        double numbers[1] = {2.0};
        int64_t integers[1] = {0};
        OK(p3r_new("ClaytonCopula", 1, keys, kinds, numbers, integers, NULL, NULL, &family, &state));
        float u[4] = {NAN, 0.5f, 0.25f, 0.75f};
        float dst[2] = {0.0f, 0.0f};
        OK(p3r_call(family, state, MOJOLEARN_OP_SCORE_SAMPLES, -1, u, 2, 2, 0, NULL, NULL, NULL, NULL, NULL, NULL, dst,
                    &result));
        CHECK(isnan(dst[0]) && isfinite(dst[1]), "ClaytonCopula(2).logpdf of a NaN row: %g, %g", (double)dst[0],
              (double)dst[1]);
#ifdef MOJOLEARN_DTYPE_NONE
        /* ClaytonCopula.corr is None (mcrisk.py:844, an Archimedean copula has no corr) */
        int64_t rows = -1, cols = -1, dtype = -1;
        OK(mojolearn_estimator_attribute("ClaytonCopula", state, "corr", NULL, 0, -1, &rows, &cols, &dtype));
        CHECK(dtype == MOJOLEARN_DTYPE_NONE && rows == 0 && cols == 0, "ClaytonCopula.corr: dtype %lld %lld x %lld",
              (long long)dtype, (long long)rows, (long long)cols);
#endif
        OK(mojolearn_member_free(family, state));
    }
}

static void smoke_p3rand(void) {
    p3r_streams();
    p3r_qmc();
    p3r_copulas();
    p3r_audit();
}

#endif /* MOJOLEARN_SMOKE_P3RAND_H */

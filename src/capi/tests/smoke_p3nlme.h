/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3nlme.h: NonlinearMixedEffects (family NLME, 50) and pharmacometrics.read_nmtran through the C
 * library (lane N-NLME, pass 3, 2026-12-06; audit p3-n-nlme), included by capi_smoke.c after its helpers (OK / CHECK
 * / REFUSED / EXPECT_TEXT / last_error). Part "p3nlme".
 *
 * THE DECIDING TEST (C_LIBRARY_PASS3_SPEC.md 7.1 row N-NLME: "smoke_p3nlme against checks/oracle_fixtures/
 * pharmacometrics"): that directory holds no NLME or NM-TRAN fixture (expm.oracle, expm_multiply.oracle only), so
 * every expectation below comes from the Python behaviour's source, file:line beside each: the boundary tests
 * bindings/mojolearn/tests/test_nlme_boundary.py, test_nlme_gaps2_boundary.py and test_nmtran_boundary.py (their
 * design: 5 subjects, records at 0, 1, 2, 4, 8 h, 100 mg at 0 h, theta [2, 20], omega [0.09, 0.04], sigma [0.01],
 * max_iter 5), the door's refusal texts, the docstrings of bindings/mojolearn/_pmx_estimator.py, and for read_nmtran
 * the parser's rules (nlme/nmtran.mojo, file:line beside each derived value). Properties, never invented numbers:
 * shapes, NaN where Python writes NaN, the log-likelihood / AIC / BIC identities, a fixed THETA held exactly, the same
 * bits for the records in reverse order, seeds.
 *
 * THE C FORM (core/schema/nlme.json "source"; audit p3-n-nlme): Python's call. X = ID and TIME (float32 rows x 2),
 * y = DV; AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV are optional keyword ARRAYS of those names (here AMT, and RATE
 * for a record refusal). predict is op PREDICT (keywords kind, AMT ...); simulate op PREDICT with flags query 0 + 1
 * (keywords seed, n_replicates, AMT ...), its dst r x n. Needs lane P3-M-XDEC's G1 (array keywords on methods).
 *
 * Lane conv-b (2026-12-09): most estimator checks are member cases conv_b.p3nlme_* (see smoke_p3nlme_estimator's
 * note). read_nmtran stays: its specification comes back as a U8 "value" field and the member case runner's contains
 * reads TEXT fields only (FORM NEEDED: contains over a U8 output).
 */
#ifndef MOJOLEARN_SMOKE_P3NLME_H
#define MOJOLEARN_SMOKE_P3NLME_H

#include <math.h>
#include <string.h>
#include <stdlib.h>

enum { P3N_SUBJECTS = 5, P3N_TIMES = 5, P3N_N = 25, P3N_COLS = 2 };

static const char *P3N_EST = "NonlinearMixedEffects";
static float p3n_x[P3N_N * P3N_COLS];
static float p3n_rev[P3N_N * P3N_COLS];
static double p3n_amt[P3N_N];
static double p3n_amt_rev[P3N_N];

/* test_nlme_boundary.py:16-20 `_design`: ids 1..5 repeated, times 0 1 2 4 8; AMT 100 at time 0 (a keyword array) */
static void p3n_design(void) {
    static const float times[P3N_TIMES] = {0.0f, 1.0f, 2.0f, 4.0f, 8.0f};
    for (int s = 0; s < P3N_SUBJECTS; s++)
        for (int t = 0; t < P3N_TIMES; t++) {
            int r = s * P3N_TIMES + t;
            p3n_x[r * P3N_COLS] = (float)(s + 1);
            p3n_x[r * P3N_COLS + 1] = times[t];
            p3n_amt[r] = t == 0 ? 100.0 : 0.0;
        }
    for (int r = 0; r < P3N_N; r++) {
        memcpy(p3n_rev + r * P3N_COLS, p3n_x + (P3N_N - 1 - r) * P3N_COLS, sizeof(float) * P3N_COLS);
        p3n_amt_rev[r] = p3n_amt[P3N_N - 1 - r];
    }
}

/* test_nlme_boundary.py:23-26 `_model`: theta [2, 20], omega [0.09, 0.04], sigma [0.01], max_iter 5, plus one more
   named value (key2: TEXT, INT or BOOL; or NUMBERS of `n2` values at tuple2) */
static int64_t p3n_new_with(const char *key2, int64_t kind2, const char *text2, int64_t int2, const double *tuple2,
                            int64_t *state) {
    static const double theta[2] = {2.0, 20.0};
    static const double omega[2] = {0.09, 0.04};
    static const double sigma[1] = {0.01};
    const char *keys[5] = {"theta", "omega", "sigma", "max_iter", key2};
    int64_t kinds[5] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT,
                        kind2};
    double numbers[5] = {0, 0, 0, 5, (double)int2};
    int64_t integers[5] = {2, 2, 1, 5, int2};
    const char *texts[5] = {NULL, NULL, NULL, NULL, text2};
    const double *tuples[5] = {theta, omega, sigma, NULL, tuple2};
    int64_t family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(P3N_EST, key2 ? 5 : 4, keys, kinds, numbers, integers, texts, tuples, &family,
                                         state);
}

static int64_t p3n_new(const char *key2, int64_t kind2, const char *text2, int64_t int2, int64_t *state) {
    return p3n_new_with(key2, kind2, text2, int2, NULL, state);
}

/* fit(ID, TIME, DV, AMT=amt[, key2=values2]) (values2: P3N_N doubles) */
static int64_t p3n_fit_kw(int64_t state, const float *x, const float *dv, const double *amt, const char *key2,
                          const double *values2) {
    const char *keys[2] = {"AMT", key2};
    int64_t kinds[2] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_NUMBERS};
    double numbers[2] = {0.0, 0.0};
    int64_t integers[2] = {P3N_N, P3N_N};
    const double *tuples[2] = {amt, values2};
    return mojolearn_member_fit(MOJOLEARN_FAMILY_NLME, state, x, P3N_N, P3N_COLS, MOJOLEARN_DTYPE_F32, dv, P3N_N, 1,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0,
                                MOJOLEARN_DTYPE_F32, key2 ? 2 : 1, keys, kinds, numbers, integers, NULL, tuples);
}

static int64_t p3n_fit(int64_t state, const float *x, const float *dv, const double *amt) {
    return p3n_fit_kw(state, x, dv, amt, NULL, NULL);
}

/* simulate(ID, TIME, AMT=amt, seed=seed) into dst (P3N_N float32, one replicate) */
static int64_t p3n_simulate(int64_t state, const float *x, const double *amt, int64_t seed, float *dst) {
    const char *keys[2] = {"seed", "AMT"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_NUMBERS};
    double numbers[2] = {(double)seed, 0.0};
    int64_t integers[2] = {seed, P3N_N};
    const double *tuples[2] = {NULL, amt};
    void *dsts[1] = {dst};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {1, P3N_N};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    return mojolearn_member_call_named(MOJOLEARN_FAMILY_NLME, state, MOJOLEARN_OP_PREDICT, x, P3N_N, P3N_COLS,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                       MOJOLEARN_DTYPE_F32, 2, keys, kinds, numbers, integers, NULL, tuples, NULL, 0,
                                       NULL, NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes, dtypes, 0 + 1, NULL, NULL);
}

/* attribute `name` of the fitted state as float64 (cap values); its element count (-1 refused); *rows / *cols */
static int64_t p3n_attr(int64_t state, const char *name, double *dst, int64_t cap, int64_t *rows, int64_t *cols) {
    int64_t dtype = -1;
    *rows = -1;
    *cols = -1;
    if (mojolearn_estimator_attribute(P3N_EST, state, name, NULL, 0, -1, rows, cols, &dtype) != 0) return -1;
    int64_t n = *rows * *cols;
    if (n < 0 || n > cap) return -1;
    if (n > 0 && mojolearn_estimator_attribute(P3N_EST, state, name, dst, n * 8, MOJOLEARN_DTYPE_F64, rows, cols,
                                               &dtype) != 0)
        return -1;
    return n;
}

/* lane conv-b (2026-12-09): the simulate / fit / attribute / formula / digest / seed / predict / refusal checks, the
   fixed-THETA and covariance=False properties, the constructor values' refusals and the RATE record refusal are member
   cases conv_b.p3nlme_estimator and conv_b.p3nlme_fit_properties_and_refusals of capi/tests/member_cases_conv_b.json
   (recoverable at 5962180d95). What stays: the records in reverse order (y is the simulate output REVERSED, an
   output's elements permuted as an input: FORM NEEDED), and to_nmtran through the plain ABI 8 member_call (the C
   interface itself). */
static void smoke_p3nlme_estimator(void) {
    p3n_design();
    int64_t m = 0;
    OK(p3n_new(NULL, 0, NULL, 0, &m));
    float dv[P3N_N];
    OK(p3n_simulate(m, p3n_x, p3n_amt, 1, dv));
    OK(p3n_fit(m, p3n_x, dv, p3n_amt));
    int64_t rows = 0, cols = 0;
    /* the records in reverse order: the same estimates, bit for bit; per-record outputs in the caller's order
       (test_nlme_boundary.py:65-74) */
    double theta_a[2], theta_b[2];
    int64_t r2 = 0;
    OK(p3n_new(NULL, 0, NULL, 0, &r2));
    float dv_rev[P3N_N];
    for (int r = 0; r < P3N_N; r++) dv_rev[r] = dv[P3N_N - 1 - r];
    OK(p3n_fit(r2, p3n_rev, dv_rev, p3n_amt_rev));
    p3n_attr(m, "theta_", theta_a, 2, &rows, &cols);
    p3n_attr(r2, "theta_", theta_b, 2, &rows, &cols);
    CHECK(memcmp(theta_a, theta_b, sizeof theta_a) == 0, "theta_ of the reversed records differs (:72)");
    double unused = 0.0;
    REFUSED(mojolearn_member_call(MOJOLEARN_FAMILY_NLME, m, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32,
                                  NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, &unused, 1, 1,
                                  MOJOLEARN_DTYPE_F64, 1 + 1, NULL),
            "to_nmtran (c_pending)");
    CHECK(strstr(last_error(), "to_nmtran writes the control stream") != NULL, "to_nmtran's c_pending words: %s",
          last_error());
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, m));
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, r2));
}

/* read_nmtran's specification text for `text` (NULL when refused); the caller frees it */
static char *p3n_read_nmtran(int64_t function, const char *text) {
    const char *keys[1] = {"control_stream"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
    double numbers[1] = {0.0};
    int64_t integers[1] = {0};
    const char *tx[1] = {text};
    int64_t result = 0;
    if (mojolearn_function_call(function, 1, keys, kinds, numbers, integers, tx, NULL, NULL, 0, NULL, NULL, NULL,
                                NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, &result) != 0)
        return NULL;
    int64_t rows = -1, cols = -1, dtype = -1;
    char *spec = NULL;
    if (mojolearn_result_get(result, "value", NULL, 0, -1, &rows, &cols, &dtype) == 0) {
        /* lane fix-hand: the core answers the "json" U8 output as ONE TEXT value (lane thin2-core row 32,
           core/function_call.mojo text_form): *cols its byte count, the NUL included */
        int64_t n = cols > 0 ? cols : 0;
        CHECK(dtype == MOJOLEARN_DTYPE_TEXT && n > 0, "read_nmtran spec: dtype %lld, %lld bytes (expected TEXT)",
              (long long)dtype, (long long)n);
        spec = (char *)calloc((size_t)(n > 0 ? n : 0) + 1, 1);
        if (spec && n > 0 && mojolearn_result_get(result, "value", spec, n, -1, &rows, &cols, &dtype) != 0) {
            free(spec);
            spec = NULL;
        }
    }
    mojolearn_result_free(result);
    return spec;
}

/* pharmacometrics.read_nmtran (the function): substrings of json.dumps of Python's dict (the C output's contract,
   json.dumps defaults: ", " and ": ", insertion order, repr(float), true / false / null, -Infinity / Infinity).
   The values come from (1) the docstring examples of bindings/mojolearn/_pmx_estimator.py (:650-668 read_nmtran,
   :536-553 from_nmtran), (2) test_nmtran_boundary.py's STREAM and its assertions (:13-31, :47-58, :86-91), and
   (3) derivations by the parser's rules, each cited: the combined error's sigma order (additive, proportional:
   nlme/nmtran.mojo:3060-3063, so Y = F + F*EPS(1) + EPS(2) with $SIGMA 0.01 0.1 gives [0.1, 0.01]); a THETA without
   bounds is (-inf, inf) in theta_lower / theta_upper (bindings/nlme_nmtran_door.mojo:230-231); every non-dropped
   $INPUT column has its 0-based position (:196-199); a natural lower bound 0 is no estimator bound and an unset flag
   list is None (test_nmtran_boundary.py:90); ETAs all present map to 0, 1, ... (nlme/nmtran.mojo:2996). */
static void smoke_p3nlme_nmtran(void) {
    static const char *oral = "$PROBLEM oral\n$INPUT ID TIME AMT DV WT\n$DATA theo.csv\n$SUBROUTINES ADVAN2 TRANS2\n"
                              "$PK\n  TVCL = THETA(2)*(WT/70)**THETA(4)\n  KA = THETA(1)*EXP(ETA(1))\n"
                              "  CL = TVCL*EXP(ETA(2))\n  V = THETA(3)*EXP(ETA(3))\n  S2 = V\n$ERROR\n"
                              "  Y = F + F*EPS(1) + EPS(2)\n$THETA (0, 1.5) (0, 0.04) (0, 0.5) 0.75\n"
                              "$OMEGA 0.5 0.1 0.1\n$SIGMA 0.01 0.1\n$ESTIMATION METHOD=1 INTER\n";
    static const char *one = "$PROBLEM one compartment\n$INPUT ID TIME AMT DV\n$DATA data.csv IGNORE=@\n"
                             "$SUBROUTINES ADVAN1 TRANS2\n$PK\n  CL = THETA(1)*EXP(ETA(1))\n  V = THETA(2)*EXP(ETA(2))\n"
                             "  S1 = V\n$ERROR\n  Y = F*(1+EPS(1))\n$THETA (0, 2) (0, 20)\n$OMEGA 0.09 0.04\n"
                             "$SIGMA 0.01\n$ESTIMATION METHOD=1 INTERACTION\n";
    static const char *stream = "$PROBLEM boundary\n$INPUT ID TIME AMT EVID DV WT\n$DATA data.csv IGNORE=@\n"
                                "$SUBROUTINES ADVAN1 TRANS2\n$PK\n  TVCL = THETA(1)*(WT/70)**THETA(3)\n"
                                "  CL = TVCL*EXP(ETA(1))\n  V = THETA(2)*EXP(ETA(2))\n  S1 = V\n$ERROR\n"
                                "  Y = F*(1+EPS(1))\n$THETA (0, 2) (0, 20) 0.75\n$OMEGA 0.09 0.04\n$SIGMA 0.01\n"
                                "$ESTIMATION METHOD=1 INTERACTION MAXEVAL=3\n$COVARIANCE\n";
    static const char *fixed = "$PROBLEM boundary\n$INPUT ID TIME AMT EVID DV WT\n$DATA data.csv IGNORE=@\n"
                               "$SUBROUTINES ADVAN1 TRANS2\n$PK\n  TVCL = THETA(1)*(WT/70)**THETA(3)\n"
                               "  CL = TVCL*EXP(ETA(1))\n  V = THETA(2)*EXP(ETA(2))\n  S1 = V\n$ERROR\n"
                               "  Y = F*(1+EPS(1))\n$THETA (0, 2) (1, 20, 50) 0.75 FIX\n$OMEGA 0.09 0.04\n$SIGMA 0.01\n"
                               "$ESTIMATION METHOD=1 INTERACTION MAXEVAL=3\n$COVARIANCE\n";
    enum { P3N_STREAMS = 4, P3N_WANT = 7 };
    const char *texts[P3N_STREAMS] = {oral, one, stream, fixed};
    const char *want[P3N_STREAMS][P3N_WANT] = {
        {"\"covariates\": [[\"CL\", 0, \"power\", 70.0, 0.75]]",
         "\"advan\": 2, \"trans\": 2, \"model\": \"one_compartment_oral\"",
         "\"estimator\": {\"model\": \"one_compartment_oral\", \"parameterization\": \"clearance\", "
         "\"method\": \"focei\", \"theta\": [1.5, 0.04, 0.5], \"omega\": [0.5, 0.1, 0.1], \"sigma\": [0.1, 0.01], "
         "\"eta\": [\"KA\", \"CL\", \"V\"], \"eta_model\": [\"exponential\", \"exponential\", \"exponential\"], "
         "\"error\": \"combined\"",
         "\"columns\": {\"ID\": 0, \"TIME\": 1, \"AMT\": 2, \"DV\": 3, \"WT\": 4}",
         "\"theta_lower\": [0.0, 0.0, 0.0, -Infinity], \"theta_upper\": [Infinity, Infinity, Infinity, Infinity], "
         "\"theta_fix\": [false, false, false, false]",
         "\"eta_index\": [0, 1, 2]", NULL},
        {"\"method\": \"focei\"", "\"theta\": [2.0, 20.0]",
         "\"covariates\": null, \"theta_bounds\": null, \"theta_fixed\": null", NULL, NULL, NULL, NULL},
        {"\"estimator\": {\"model\": \"one_compartment\", \"parameterization\": \"clearance\", \"method\": \"focei\", "
         "\"theta\": [2.0, 20.0], \"omega\": [0.09, 0.04], \"sigma\": [0.01], \"eta\": [\"CL\", \"V\"], "
         "\"eta_model\": [\"exponential\", \"exponential\"], \"error\": \"proportional\", "
         "\"covariates\": [[\"CL\", 0, \"power\", 70.0, 0.75]], \"theta_bounds\": null, \"theta_fixed\": null",
         "\"covariance\": true, \"covariance_matrix\": \"sandwich\", \"max_iter\": 3}",
         "\"columns\": {\"ID\": 0, \"TIME\": 1, \"AMT\": 2, \"EVID\": 3, \"DV\": 4, \"WT\": 5}",
         "\"cov_columns\": [[\"WT\", \"WT\", null]]",
         "\"data\": {\"file\": \"data.csv\", ",
         "\"ignore\": \"@\"",
         "\"theta_lower\": [0.0, 0.0, -Infinity], \"theta_upper\": [Infinity, Infinity, Infinity]"},
        {"\"theta_bounds\": [null, [1.0, 50.0]]", "\"covariate_fixed\": [true]", NULL, NULL, NULL, NULL, NULL},
    };
    int64_t function = -1;
    OK(mojolearn_function_find("pharmacometrics.read_nmtran", &function));
    for (int k = 0; k < P3N_STREAMS; k++) {
        char *spec = p3n_read_nmtran(function, texts[k]);
        CHECK(spec != NULL, "read_nmtran of stream %d refused: %s", k, last_error());
        for (int w = 0; spec && w < P3N_WANT && want[k][w]; w++)
            CHECK(strstr(spec, want[k][w]) != NULL, "read_nmtran stream %d: %s not in the specification", k,
                  want[k][w]);
        free(spec);
    }
}

static void smoke_p3nlme(void) {
    smoke_p3nlme_estimator();
    smoke_p3nlme_nmtran();
}

#endif /* MOJOLEARN_SMOKE_P3NLME_H */

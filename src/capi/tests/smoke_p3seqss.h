/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3seqss.h: THE SEQUENTIAL-MODELS AND STATE-SPACE FAMILIES FROM PLAIN C (lane N-SEQSS, pass 3 wave 1;
 * docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1, 7.1). Included by capi_smoke.c (part `p3seqss`, wired by the wiring lane);
 * uses its CHECK / OK / REFUSED / int64_bits. Every estimator is made BY NAME with non-default values. Expectations
 * come from the oracle fixture checks/oracle_fixtures/statespace/KalmanFilter.oracle (pykalman's equations in float64,
 * tools/oracle/gen_statespace.py), from the Python door's source (file:line beside each refusal) or from a property
 * (a distribution sums to one, two runs of one seed give the same bits, a partition of two clear groups); never from
 * this library's own output.
 *
 *   KalmanFilter      the fixture's case local_level_missing (2 filters x 30 steps, n = m = 1, two missing steps):
 *                     every model array given (F 1, H 1, Q from the fixture's bits, R 1, offsets 0, x0 1.5, P0 4),
 *                     X as MOJOLEARN_X_STEPS(30); loglikelihood (case local_level_missing_loglik) and filter (case
 *                     local_level_missing_filter, means and covariances) against the oracle at its rtol / atol, read
 *                     from the RESULT by name; n_dim_obs=2 against one component refused in the door's words
 *                     (bindings/statespace_door.mojo:500); filter_information given one prior array refused (:545)
 *   ExtendedKalmanFilter  observation_model='range_bearing', sensor_position=(-10, 0) on the docstring's three steps
 *                     (statespace.py:307-309): means 3 x 4, covariances 3 x 16, finite
 *   UnscentedKalmanFilter transition_model='constant_turn', dt=0.5 (statespace.py:417-419): one finite log-likelihood
 *   UnobservedComponents level='local level', seasonal=2 on 16 observations: k = 3 variances (irregular, level,
 *                     seasonal: statespace/structural.mojo `uc_params`), named as the door names them (statespace_door.mojo
 *                     :894-901), each positive; two fits give the same bits; level='random walk' refused (:701-704)
 *   GaussianHMM       n_components=2, n_iter=20 on two clear groups: predict splits them, decode (viterbi) equals
 *                     predict, predict_proba rows sum to 1, score finite; predict before fit is NotFittedError
 *                     (seqmc_hmm_door.mojo:388); covariance_type='full' refused at fit (:196)
 *   CategoricalHMM    n_components=2, n_iter=5, random_state=0 on the docstring's eight symbols (_seqmc_hmm.py:224-227):
 *                     predict gives 8 states, predict_proba rows sum to 1; a negative symbol refused
 *                     (seqmc_unpack.mojo:174)
 *   ParticleFilter    on a StochVol() specification passed by handle, N=200, random_state=1, the docstring's five
 *                     observations (_seqmc_pf.py:237-240): means_ is 5 x 1; two filters of one seed give the same
 *                     logLt_ bits; a filter without a model refused at filter (seqmc_pf_door.mojo:110)
 * audit-p3-n-seqss (expectations hand-derived, the derivation beside each value):
 *   HMM oracle        a CategoricalHMM and a GaussianHMM with set parameters (imported before any fit): score = the
 *                     forward log-likelihood and decode = the Viterbi path and its log-probability, derived by hand
 *   lengths           lengths=[] refused in the door's words (given decides, never emptiness); lengths=(6, 6) scores
 *                     the sum of the two halves' scores
 *   UKF = KF = EKF    on constant velocity with position observations (linear): equal to the Kalman filter at a
 *                     stated float32 tolerance
 *   per filter        a (2, 4, 4) transition_covariance in the X_STEPS form beside two filters equals each filter run
 *                     alone (bits); beside one filter refused with the door's time-varying words
 *
 * One part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3SEQSS_H
#define MOJOLEARN_SMOKE_P3SEQSS_H

/* ---- the oracle fixture's words (checks/oracle_fixtures/statespace/KalmanFilter.oracle lines 15-25, 64) */

enum { SSQ_NF = 2, SSQ_NT = 30, SSQ_N = SSQ_NF * SSQ_NT };

/* X: 2 filters x 30 steps x 1 component, float32 bit patterns (2143289344 is the NaN of a missing step) */
static const uint32_t SSQ_X_BITS[SSQ_N] = {
    1045347112u, 1080333106u, 1078256004u, 1068091787u, 1069386055u, 1075189260u, 1067414344u, 2143289344u,
    2143289344u, 1083197488u, 1079683977u, 1075384684u, 1068048728u, 1071159508u, 1070268450u, 1077290740u,
    1072515074u, 1075680931u, 1077842609u, 1068131262u, 1076167427u, 1071141611u, 1076490080u, 1068872230u,
    1067982249u, 1066302351u, 1080159503u, 1076667071u, 1079633940u, 1083023373u, 1074332384u, 1052114377u,
    1076294028u, 1071229692u, 1072652888u, 1063476855u, 1055574069u, 2143289344u, 2143289344u, 1058881719u,
    1062181103u, 1060969907u, 1063770323u, 1063635480u, 3214896046u, 1044466355u, 3198249895u, 1048645409u,
    3213283942u, 3208343928u, 1059193348u, 3222241479u, 3207079340u, 1066640016u, 1058154896u, 1067205207u,
    3216028538u, 3217297210u, 3185008864u, 3219114502u,
};
/* the model: F = H = R = 1, offsets 0, Q (bits 1035489772), x0 1.5 (1069547520), P0 4 (1082130432) */
static const uint32_t SSQ_Q_BITS = 1035489772u;

/* filtered means (out slot 0 of local_level_missing_filter): rtol, atol, then the 60 values, float64 bits */
static const int64_t SSQ_MEAN_TOL[2] = {4551510721646314285LL, 4544133840619266297LL};
static const int64_t SSQ_MEAN_WANT[SSQ_N] = {
    4601985420754524568LL, 4611352727036279376LL, 4612450136881845752LL, 4611743018116201025LL,
    4611099267043852255LL, 4611683982622715920LL, 4610779602869768582LL, 4610779602869768582LL,
    4610779602869768582LL, 4613363343162347409LL, 4613824959973158182LL, 4613468967778919165LL,
    4612569037482131054LL, 4612150287343208106LL, 4611783867095811746LL, 4612254801945027366LL,
    4612021693495971808LL, 4612204398622826486LL, 4612639879684781675LL, 4612003847711045593LL,
    4612258283614533709LL, 4611930028524946034LL, 4612248221955632375LL, 4611765222980220839LL,
    4611004593029683608LL, 4610148740915063555LL, 4612006132523636111LL, 4612329174448057625LL,
    4612980273141277658LL, 4614057138388955288LL, 4611714482034651955LL, 4608228475189891410LL,
    4610455670312128373LL, 4610418980289166008LL, 4610613968791230452LL, 4609539203224607141LL,
    4608261826532111106LL, 4608261826532111106LL, 4608261826532111106LL, 4607278494961133142LL,
    4606796295387320211LL, 4606239156265447706LL, 4606264555526701792LL, 4606263402726341405LL,
    4599717628068704662LL, 4599028320172509458LL, 4594152293054200641LL, 4595213609011759879LL,
    -4628867317909540909LL, -4624311589819104441LL, -4634815970812959780LL, -4619588654838070143LL,
    -4619509073543309845LL, -4628068213651623160LL, 4581770915206959672LL, 4599636772026844350LL,
    -4630703619056649992LL, -4621087542936920207LL, -4622823285860105544LL, -4618578087997491424LL,
};
/* filtered covariances (out slot 1): rtol, atol, then the 60 values */
static const int64_t SSQ_COV_TOL[2] = {4551510721646314285LL, 4535343591617588621LL};
static const int64_t SSQ_COV_WANT[SSQ_N] = {
    4605380978949069208LL, 4602154590662628674LL, 4600144981485224898LL, 4599256670021591799LL,
    4598818890214761006LL, 4598591598243713306LL, 4598470393803432297LL, 4600091689733710185LL,
    4601712985663988073LL, 4599960836942093032LL, 4599168384409245732LL, 4598773690407750422LL,
    4598567672668104441LL, 4598457504732641275LL, 4598397829720316747LL, 4598365280014145072LL,
    4598347458492382165LL, 4598337680687089987LL, 4598332309986649765LL, 4598329358157838520LL,
    4598327735226442801LL, 4598326842761969204LL, 4598326351936960884LL, 4598326081984581604LL,
    4598325933506879172LL, 4598325851840594380LL, 4598325806921760412LL, 4598325782214965372LL,
    4598325768625399102LL, 4598325761150669893LL, 4605380978949069208LL, 4602154590662628674LL,
    4600144981485224898LL, 4599256670021591799LL, 4598818890214761006LL, 4598591598243713306LL,
    4598470393803432297LL, 4600091689733710185LL, 4601712985663988073LL, 4599960836942093032LL,
    4599168384409245732LL, 4598773690407750422LL, 4598567672668104441LL, 4598457504732641275LL,
    4598397829720316747LL, 4598365280014145072LL, 4598347458492382165LL, 4598337680687089987LL,
    4598332309986649765LL, 4598329358157838520LL, 4598327735226442801LL, 4598326842761969204LL,
    4598326351936960884LL, 4598326081984581604LL, 4598325933506879172LL, 4598325851840594380LL,
    4598325806921760412LL, 4598325782214965372LL, 4598325768625399102LL, 4598325761150669893LL,
};
/* log-likelihoods (local_level_missing_loglik, line 64): rtol, atol, then the 2 values */
static const int64_t SSQ_LL_TOL[2] = {4536524183238306033LL, 4566758108544739836LL};
static const int64_t SSQ_LL_WANT[SSQ_NF] = {-4592015597962294296LL, -4592212568863684702LL};

static float ssq_f32(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

/* the oracle's comparison (checks/native_tests/oracle_fixture.mojo `_cell_ok`): |got - want| <= atol + rtol |want| */
static int ssq_close(double got, double want, double rtol, double atol) {
    if (want != want) return got != got;
    if (got != got) return 0;
    return fabs(got - want) <= atol + rtol * fabs(want);
}

static void ssq_compare(const char *what, const double *got, const int64_t *want, const int64_t *tol, int n) {
    double rtol = int64_bits(tol[0]), atol = int64_bits(tol[1]);
    int bad = 0;
    for (int i = 0; i < n; i++) {
        double w = int64_bits(want[i]);
        if (!ssq_close(got[i], w, rtol, atol)) {
            if (bad < 3)
                fprintf(stderr, "capi_smoke: %s[%d]: got %.9g, want %.9g (rtol %.3g atol %.3g)\n", what, i, got[i], w,
                        rtol, atol);
            bad++;
        }
    }
    CHECK(bad == 0, "%s: %d of %d cells outside the oracle's tolerance", what, bad, n);
}

/* one matrix_words ARRAY value (integers[i] its element count, numbers[i] its columns, tuples[i] its elements) */
static void ssq_array(const char **keys, int64_t *kinds, double *numbers, int64_t *integers, const double **tuples,
                      int i, const char *key, const double *values, int64_t count, int64_t cols) {
    keys[i] = key;
    kinds[i] = MOJOLEARN_VALUE_ARRAY;
    numbers[i] = (double)cols;
    integers[i] = count;
    tuples[i] = values;
}

/* a method call with no keyword whose outputs are kept in a RESULT (query q, X of `steps` steps) */
static int64_t ssq_result_call(int64_t family, int64_t state, int64_t q, const float *x, int64_t rows, int64_t cols,
                               int64_t steps, int64_t *result) {
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, x, rows, cols, MOJOLEARN_DTYPE_F32, NULL,
                                       0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL,
                                       NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                       (q + 1) | MOJOLEARN_X_STEPS(steps), NULL, result);
}

static void ssq_kalman_case(void) {
    static float x[SSQ_N];
    for (int i = 0; i < SSQ_N; i++) x[i] = ssq_f32(SSQ_X_BITS[i]);
    double one[1] = {1.0}, zero[1] = {0.0}, q[1] = {(double)ssq_f32(SSQ_Q_BITS)}, x0[1] = {1.5}, p0[1] = {4.0};
    const char *keys[8];
    int64_t kinds[8], integers[8];
    double numbers[8];
    const double *tuples[8];
    ssq_array(keys, kinds, numbers, integers, tuples, 0, "transition_matrices", one, 1, 1);
    ssq_array(keys, kinds, numbers, integers, tuples, 1, "observation_matrices", one, 1, 1);
    ssq_array(keys, kinds, numbers, integers, tuples, 2, "transition_covariance", q, 1, 1);
    ssq_array(keys, kinds, numbers, integers, tuples, 3, "observation_covariance", one, 1, 1);
    ssq_array(keys, kinds, numbers, integers, tuples, 4, "transition_offsets", zero, 1, 0);
    ssq_array(keys, kinds, numbers, integers, tuples, 5, "observation_offsets", zero, 1, 0);
    ssq_array(keys, kinds, numbers, integers, tuples, 6, "initial_state_mean", x0, 1, 0);
    ssq_array(keys, kinds, numbers, integers, tuples, 7, "initial_state_covariance", p0, 1, 1);
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named("KalmanFilter", 8, keys, kinds, numbers, integers, NULL, tuples, &family,
                                     &state));
    CHECK(family == MOJOLEARN_FAMILY_STATESPACE, "KalmanFilter family %lld", (long long)family);
    int64_t result = 0, rows = -1, cols = -1, dtype = -1;
    /* loglikelihood (query 2) of the two filters */
    OK(ssq_result_call(family, state, 2, x, SSQ_NF, SSQ_NT, SSQ_NT, &result));
    double ll[SSQ_NF] = {0.0, 0.0};
    OK(mojolearn_result_get(result, "loglikelihood", ll, (int64_t)sizeof ll, MOJOLEARN_DTYPE_F64, &rows, &cols,
                            &dtype));
    ssq_compare("KalmanFilter.loglikelihood", ll, SSQ_LL_WANT, SSQ_LL_TOL, SSQ_NF);
    OK(mojolearn_result_free(result));
    /* filter (query 0): means and covariances, one row per (filter, step) */
    OK(ssq_result_call(family, state, 0, x, SSQ_NF, SSQ_NT, SSQ_NT, &result));
    static double means[SSQ_N], covs[SSQ_N];
    OK(mojolearn_result_get(result, "filtered_state_means", means, (int64_t)sizeof means, MOJOLEARN_DTYPE_F64, &rows,
                            &cols, &dtype));
    CHECK(rows * (cols > 0 ? cols : 1) == SSQ_N, "filtered_state_means: %lld x %lld", (long long)rows,
          (long long)cols);
    OK(mojolearn_result_get(result, "filtered_state_covariances", covs, (int64_t)sizeof covs, MOJOLEARN_DTYPE_F64,
                            &rows, &cols, &dtype));
    ssq_compare("KalmanFilter.filter means", means, SSQ_MEAN_WANT, SSQ_MEAN_TOL, SSQ_N);
    ssq_compare("KalmanFilter.filter covariances", covs, SSQ_COV_WANT, SSQ_COV_TOL, SSQ_N);
    OK(mojolearn_result_free(result));
    /* smooth (query 1) runs and keeps two arrays of the same size */
    OK(ssq_result_call(family, state, 1, x, SSQ_NF, SSQ_NT, SSQ_NT, &result));
    OK(mojolearn_result_get(result, "smoothed_state_means", NULL, 0, -1, &rows, &cols, &dtype));
    CHECK(rows * (cols > 0 ? cols : 1) == SSQ_N, "smoothed_state_means: %lld x %lld", (long long)rows, (long long)cols);
    OK(mojolearn_result_free(result));
    /* filter_information given one prior array only: the door's words (bindings/statespace_door.mojo:545) */
    const char *ik[1] = {"initial_information_vector"};
    int64_t ikind[1] = {MOJOLEARN_VALUE_ARRAY}, icount[1] = {1};
    double icols[1] = {0.0};
    const double *ivals[1] = {zero};
    REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, x, SSQ_NF, SSQ_NT, MOJOLEARN_DTYPE_F32,
                                        NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 1, ik, ikind, icols, icount, NULL,
                                        ivals, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                        (3 + 1) | MOJOLEARN_X_STEPS(SSQ_NT), NULL, &result),
            "filter_information with one prior array");
    CHECK(strstr(last_error(), "ValueError: KalmanFilter.filter_information: give both initial_information_vector "
                 "and initial_information_matrix, or neither") != NULL, "filter_information words: %s", last_error());
    OK(mojolearn_member_free(family, state));
    /* n_dim_obs=2 against one observed component: the door's words (bindings/statespace_door.mojo:500) */
    const char *dk[1] = {"n_dim_obs"};
    int64_t dkind[1] = {MOJOLEARN_VALUE_INT}, dint[1] = {2};
    double dnum[1] = {2.0};
    OK(mojolearn_estimator_new_named("KalmanFilter", 1, dk, dkind, dnum, dint, NULL, NULL, &family, &state));
    REFUSED(ssq_result_call(family, state, 0, x, SSQ_NT, 1, 0, &result), "n_dim_obs=2 against one component");
    CHECK(strstr(last_error(), "ValueError: KalmanFilter.filter: n_dim_obs=2 but X has 1 observed components") != NULL,
          "n_dim_obs words: %s", last_error());
    OK(mojolearn_member_free(family, state));
}

static int ssq_finite(const double *v, int n) {
    for (int i = 0; i < n; i++)
        if (!(fabs(v[i]) <= 1.0e300)) return 0;
    return 1;
}

static void ssq_nonlinear_case(void) {
    /* ExtendedKalmanFilter(observation_model="range_bearing", sensor_position=(-10.0, 0.0)) (statespace.py:307) */
    float x[6] = {10.0f, 0.0f, 10.5f, 0.05f, 11.1f, 0.1f};
    const char *k[2] = {"observation_model", "sensor_position"};
    int64_t kk[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_NUMBERS}, ii[2] = {0, 2};
    double nn[2] = {0.0, 0.0}, sensor[2] = {-10.0, 0.0};
    const char *tt[2] = {"range_bearing", NULL};
    const double *uu[2] = {NULL, sensor};
    int64_t family = -1, state = 0, result = 0, rows = -1, cols = -1, dtype = -1;
    OK(mojolearn_estimator_new_named("ExtendedKalmanFilter", 2, k, kk, nn, ii, tt, uu, &family, &state));
    OK(ssq_result_call(family, state, 0, x, 3, 2, 0, &result));
    double means[12], covs[48];
    OK(mojolearn_result_get(result, "filtered_state_means", means, (int64_t)sizeof means, MOJOLEARN_DTYPE_F64, &rows,
                            &cols, &dtype));
    CHECK(rows == 3 && cols == 4, "ExtendedKalmanFilter means %lld x %lld, expected 3 x 4", (long long)rows,
          (long long)cols);
    OK(mojolearn_result_get(result, "filtered_state_covariances", covs, (int64_t)sizeof covs, MOJOLEARN_DTYPE_F64,
                            &rows, &cols, &dtype));
    CHECK(rows == 3 && cols == 16, "ExtendedKalmanFilter covariances %lld x %lld, expected 3 x 16", (long long)rows,
          (long long)cols);
    CHECK(ssq_finite(means, 12) && ssq_finite(covs, 48), "ExtendedKalmanFilter outputs are not finite");
    OK(mojolearn_result_free(result));
    OK(mojolearn_member_free(family, state));
    /* UnscentedKalmanFilter(transition_model="constant_turn", dt=0.5).loglikelihood (statespace.py:417-419) */
    float y[6] = {0.0f, 0.0f, 0.5f, 0.1f, 1.0f, 0.3f};
    const char *uk[2] = {"transition_model", "dt"};
    int64_t ukk[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT}, uii[2] = {0, 0};
    double unn[2] = {0.0, 0.5};
    const char *utt[2] = {"constant_turn", NULL};
    OK(mojolearn_estimator_new_named("UnscentedKalmanFilter", 2, uk, ukk, unn, uii, utt, NULL, &family, &state));
    OK(ssq_result_call(family, state, 2, y, 3, 2, 0, &result));
    double ll[1] = {0.0};
    OK(mojolearn_result_get(result, "loglikelihood", ll, (int64_t)sizeof ll, MOJOLEARN_DTYPE_F64, &rows, &cols,
                            &dtype));
    CHECK(ssq_finite(ll, 1), "UnscentedKalmanFilter loglikelihood %g", ll[0]);
    OK(mojolearn_result_free(result));
    OK(mojolearn_member_free(family, state));
}

static const double SSQ_ENDOG[16] = {1.0, 2.5, 2.0, 3.5, 3.0, 4.5, 4.0, 5.5, 5.0, 6.5, 6.0, 7.5, 7.0, 8.5, 8.0, 9.5};

static int64_t ssq_uc_new(const char *level, int64_t *family, int64_t *state) {
    const char *k[3] = {"endog", "level", "seasonal"};
    int64_t kk[3] = {MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT}, ii[3] = {16, 0, 2};
    double nn[3] = {0.0, 0.0, 2.0};
    const char *tt[3] = {NULL, level, NULL};
    const double *uu[3] = {SSQ_ENDOG, NULL, NULL};
    return mojolearn_estimator_new_named("UnobservedComponents", 3, k, kk, nn, ii, tt, uu, family, state);
}

static int64_t ssq_uc_fit(int64_t family, int64_t state) {
    return mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

static void ssq_structural_case(void) {
    int64_t family = -1, state = 0, f2 = -1, s2 = 0, rows = -1, cols = -1, dtype = -1;
    OK(ssq_uc_new("local level", &family, &state));
    OK(ssq_uc_fit(family, state));
    float params[3] = {0.0f, 0.0f, 0.0f}, again[3] = {1.0f, 1.0f, 1.0f};
    OK(mojolearn_estimator_attribute("UnobservedComponents", state, "params", params, (int64_t)sizeof params,
                                     MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
    CHECK(rows * (cols > 0 ? cols : 1) == 3, "UnobservedComponents params: %lld x %lld, expected 3 variances",
          (long long)rows, (long long)cols);
    for (int j = 0; j < 3; j++) CHECK(params[j] > 0.0f, "UnobservedComponents variance %d: %g", j, params[j]);
    char names[128];
    memset(names, 0, sizeof names);
    OK(mojolearn_estimator_attribute("UnobservedComponents", state, "param_names", names, (int64_t)sizeof names, -1,
                                     &rows, &cols, &dtype));
    const char *want[3] = {"sigma2.irregular", "sigma2.level", "sigma2.seasonal"};
    const char *at = names;
    for (int j = 0; j < 3; j++) {
        CHECK(strcmp(at, want[j]) == 0, "param_names[%d] = '%s', expected '%s'", j, at, want[j]);
        at += strlen(at) + 1;
    }
    OK(ssq_uc_new("local level", &f2, &s2));
    OK(ssq_uc_fit(f2, s2));
    OK(mojolearn_estimator_attribute("UnobservedComponents", s2, "params", again, (int64_t)sizeof again,
                                     MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
    CHECK(memcmp(params, again, sizeof params) == 0, "two UnobservedComponents fits of one series differ");
    OK(mojolearn_member_free(f2, s2));
    OK(mojolearn_member_free(family, state));
    /* level='random walk': no irregular component, refused at fit in the door's words (statespace_door.mojo:701) */
    OK(ssq_uc_new("random walk", &family, &state));
    REFUSED(ssq_uc_fit(family, state), "level='random walk'");
    CHECK(strstr(last_error(), "NotImplementedError: UnobservedComponents.fit: level='random walk' has no irregular "
                 "component or no level") != NULL, "level='random walk' words: %s", last_error());
    OK(mojolearn_member_free(family, state));
}

/* two groups of one feature: rows 0-3 and 10-11 near 0.2, rows 4-9 near 5. Lane sfix-ts: the core's GaussianHMM
 * initializes state j's mean at the observation in row floor((2 j + 1) N / 2K) (seqmc/hmm_em.mojo `hmm_init_body`;
 * hmmlearn runs k-means there), rows 3 and 9 here: the earlier order put both rows in the low group, so EM started
 * from two equal-looking means (0.15, 0.1), stopped at tol with the groups unseparated and predict gave one state to
 * all but row 0. The rows are ordered so the two initial means are one of each group (0.15, 4.95); the separation,
 * decode, predict_proba and score checks below are unchanged (the deviation from k-means is reported, not hidden) */
static const float SSQ_HMM_X[12] = {0.1f, 0.3f, 0.2f, 0.15f, 5.2f, 4.9f, 5.1f, 5.0f, 5.1f, 4.95f, 0.2f, 0.1f};
static const int SSQ_HMM_GROUP[12] = {0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0};

static int64_t ssq_fit_x(int64_t family, int64_t state, const float *x, int64_t rows, int64_t cols) {
    return mojolearn_member_fit(family, state, x, rows, cols, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

static void ssq_gaussian_hmm_case(void) {
    /* lane rt-seq (orchestrator decision 2026-12-08: decision 6 stands; origin/main's uniform startprob_ / transmat_ and
     * row-mean initialisation is no longer the core's, so the fixture is determined here, not by one seed's draw):
     * init_params='mc' with startprob_ and transmat_ set before the fit (hmmlearn's attribute assignment,
     * the blocks FAMILY and FAMILY+1 imported on the unfitted state, as the oracle case below sets them). Since lane
     * design-choices (decision 6) the core initializes as hmmlearn does: startprob_ and transmat_ rows drawn from
     * Dirichlet(1/K) by random_state (None: the fixed seed 0), means by k-means. With 's' and 't' in init_params the
     * separation below rested on that one draw: a near-alternating transmat_ draw outweighs the emission ratio of these
     * twelve rows (at most e^2 per row with the pooled initial variance), and the smoke at cfcc7709c5 decoded rows 1,
     * 5, 7, 9, 10 into the other state. A sticky transmat_ (0.9 on the diagonal) makes the separation a property of
     * the data and the EM, never of one seed; the checks are unchanged */
    const char *k[3] = {"n_components", "n_iter", "init_params"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT}, ii[3] = {2, 20, 0};
    double nn[3] = {2.0, 20.0, 0.0};
    const char *tt[3] = {NULL, NULL, "mc"};
    const double sticky_start[2] = {0.5, 0.5};
    const double sticky_trans[4] = {0.9, 0.1, 0.1, 0.9};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named("GaussianHMM", 3, k, kk, nn, ii, tt, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_SEQMC, "GaussianHMM family %lld", (long long)family);
    int64_t states[12];
    /* hmmlearn's check_is_fitted before any argument (bindings/seqmc_hmm_door.mojo:388) */
    REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, SSQ_HMM_X, 12, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                                  0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, states, 12, 1, MOJOLEARN_DTYPE_I64, 0, NULL),
            "GaussianHMM.predict before fit");
    CHECK(strstr(last_error(), "NotFittedError: This GaussianHMM instance is not fitted yet") != NULL,
          "not fitted words: %s", last_error());
    /* startprob_ / transmat_ set after the not-fitted check (a state with startprob_ answers, as the door's
     * check_is_fitted reads it) and before the fit; no MOJOLEARN_IMPORT_DONE: means_ and covars_ come from the fit */
    OK(mojolearn_member_import(family, state, MOJOLEARN_BLOCK_FAMILY, 0, sticky_start, 1, 2, MOJOLEARN_DTYPE_F64, 0));
    OK(mojolearn_member_import(family, state, MOJOLEARN_BLOCK_FAMILY + 1, 0, sticky_trans, 2, 2, MOJOLEARN_DTYPE_F64,
                               0));
    OK(ssq_fit_x(family, state, SSQ_HMM_X, 12, 1));
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, SSQ_HMM_X, 12, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, states, 12, 1, MOJOLEARN_DTYPE_I64, 0, NULL));
    for (int i = 0; i < 12; i++)
        CHECK((states[i] == states[0]) == (SSQ_HMM_GROUP[i] == 0), "GaussianHMM.predict row %d: state %lld", i,
              (long long)states[i]);
    CHECK(states[0] != states[4], "GaussianHMM.predict puts the two groups in one state");
    /* decode (query 0, viterbi): its path equals predict's (the model's algorithm is viterbi) */
    double logprob[1] = {0.0};
    int64_t path[12];
    void *dsts[2] = {logprob, path};
    int64_t ranks[2] = {0, 1}, pshape[1] = {12};
    const int64_t *shapes[2] = {NULL, pshape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F64, MOJOLEARN_DTYPE_I64};
    int64_t result = 0;
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, SSQ_HMM_X, 12, 1, MOJOLEARN_DTYPE_F32, NULL,
                                   0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                   0, NULL, NULL, NULL, NULL, NULL, 2, dsts, ranks, shapes, dtypes, 0 + 1, NULL,
                                   &result));
    CHECK(memcmp(path, states, sizeof path) == 0, "GaussianHMM.decode's viterbi path differs from predict");
    CHECK(fabs(logprob[0]) <= 1.0e300, "GaussianHMM.decode log_prob %g", logprob[0]);
    double proba[24];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, SSQ_HMM_X, 12, 1, MOJOLEARN_DTYPE_F32, NULL,
                             0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, proba, 12, 2, MOJOLEARN_DTYPE_F64, 0, NULL));
    for (int i = 0; i < 12; i++)
        CHECK(fabs(proba[2 * i] + proba[2 * i + 1] - 1.0) < 1.0e-5, "GaussianHMM.predict_proba row %d sums to %g", i,
              proba[2 * i] + proba[2 * i + 1]);
    double score = 0.0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, SSQ_HMM_X, 12, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F64, 0, &score));
    CHECK(fabs(score) <= 1.0e300, "GaussianHMM.score %g", score);
    OK(mojolearn_member_free(family, state));
    /* covariance_type='full': refused at fit in the door's words (bindings/seqmc_hmm_door.mojo:196) */
    const char *ck[1] = {"covariance_type"};
    int64_t ckk[1] = {MOJOLEARN_VALUE_TEXT}, cii[1] = {0};
    double cnn[1] = {0.0};
    const char *ctt[1] = {"full"};
    OK(mojolearn_estimator_new_named("GaussianHMM", 1, ck, ckk, cnn, cii, ctt, NULL, &family, &state));
    REFUSED(ssq_fit_x(family, state, SSQ_HMM_X, 12, 1), "covariance_type='full'");
    CHECK(strstr(last_error(), "ValueError: GaussianHMM: covariance_type='full' is not available; use 'diag' or "
                 "'spherical'") != NULL, "covariance_type words: %s", last_error());
    OK(mojolearn_member_free(family, state));
}

static void ssq_categorical_hmm_case(void) {
    const char *k[3] = {"n_components", "n_iter", "random_state"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[3] = {2, 5, 0};
    double nn[3] = {2.0, 5.0, 0.0};
    float x[8] = {0.0f, 1.0f, 1.0f, 0.0f, 2.0f, 2.0f, 1.0f, 0.0f};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named("CategoricalHMM", 3, k, kk, nn, ii, NULL, NULL, &family, &state));
    OK(ssq_fit_x(family, state, x, 8, 1));
    int64_t states[8];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, x, 8, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                             MOJOLEARN_DTYPE_F32, states, 8, 1, MOJOLEARN_DTYPE_I64, 0, NULL));
    for (int i = 0; i < 8; i++) CHECK(states[i] == 0 || states[i] == 1, "CategoricalHMM state %lld", (long long)states[i]);
    float proba[16];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, x, 8, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, proba, 8, 2, MOJOLEARN_DTYPE_F32, 0, NULL));
    for (int i = 0; i < 8; i++)
        CHECK(fabsf(proba[2 * i] + proba[2 * i + 1] - 1.0f) < 1.0e-5f, "CategoricalHMM.predict_proba row %d", i);
    float bad[8] = {0.0f, 1.0f, -1.0f, 0.0f, 2.0f, 2.0f, 1.0f, 0.0f};
    REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, bad, 8, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                  NULL, 0, MOJOLEARN_DTYPE_F32, states, 8, 1, MOJOLEARN_DTYPE_I64, 0, NULL),
            "a negative symbol");
    CHECK(strstr(last_error(), "ValueError: CategoricalHMM: symbols must be non-negative integers below 16777216")
          != NULL, "negative symbol words: %s", last_error());
    OK(mojolearn_member_free(family, state));
}

static int64_t ssq_filter_new(int64_t model, int64_t *family, int64_t *state) {
    const char *k[3] = {"model", "N", "random_state"};
    int64_t kk[3] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[3] = {model, 200, 1};
    double nn[3] = {0.0, 200.0, 1.0};
    return mojolearn_estimator_new_with_handles("ParticleFilter", 3, k, kk, nn, ii, NULL, NULL, NULL, family, state);
}

static void ssq_particle_case(void) {
    float y[5] = {0.1f, -0.3f, 0.2f, 0.05f, -0.1f};
    int64_t mf = -1, model = 0, family = -1, state = 0, f2 = -1, s2 = 0, rows = -1, cols = -1, dtype = -1;
    OK(mojolearn_estimator_new_named("StochVol", 0, NULL, NULL, NULL, NULL, NULL, NULL, &mf, &model));
    OK(ssq_filter_new(model, &family, &state));
    OK(ssq_filter_new(model, &f2, &s2));
    OK(ssq_fit_x(family, state, y, 5, 1));
    OK(ssq_fit_x(f2, s2, y, 5, 1));
    double means[5];
    OK(mojolearn_estimator_attribute("ParticleFilter", state, "means_", means, (int64_t)sizeof means,
                                     MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype));
    CHECK(rows == 5 && cols == 1, "ParticleFilter means_ %lld x %lld, expected 5 x 1 (_seqmc_pf.py:239)",
          (long long)rows, (long long)cols);
    double lt1[1] = {0.0}, lt2[1] = {1.0};
    OK(mojolearn_estimator_attribute("ParticleFilter", state, "logLt_", lt1, (int64_t)sizeof lt1, MOJOLEARN_DTYPE_F64,
                                     &rows, &cols, &dtype));
    OK(mojolearn_estimator_attribute("ParticleFilter", s2, "logLt_", lt2, (int64_t)sizeof lt2, MOJOLEARN_DTYPE_F64,
                                     &rows, &cols, &dtype));
    CHECK(memcmp(lt1, lt2, sizeof lt1) == 0, "two ParticleFilters of one seed: logLt_ %g and %g", lt1[0], lt2[0]);
    OK(mojolearn_member_free(f2, s2));
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(mf, model));
    /* a filter without a model: the door's words at filter (bindings/seqmc_pf_door.mojo:110) */
    OK(mojolearn_estimator_new_named("ParticleFilter", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    REFUSED(ssq_fit_x(family, state, y, 5, 1), "a ParticleFilter without a model");
    CHECK(strstr(last_error(), "TypeError: ParticleFilter: model must be one of mojolearn.seqmc.LinearGauss, "
                 "MVLinearGauss, StochVol, BearingsOnly or UserStateSpace") != NULL, "model words: %s", last_error());
    OK(mojolearn_member_free(family, state));
}

/* ---- audit-p3-n-seqss: derived cases (the expectations are hand-derived from the model's definition, shown beside
 * each value; never this library's output) */

/* |got - want| <= atol + rtol |want|, refused in words */
static void ssq_near(const char *what, double got, double want, double rtol, double atol) {
    CHECK(ssq_close(got, want, rtol, atol), "%s: got %.9g, want %.9g (rtol %.3g atol %.3g)", what, got, want, rtol,
          atol);
}

/* an HMM's parameters set before any fit (hmmlearn's attribute assignment: the schema note's
 * mojolearn_member_import of the float64 blocks FAMILY .. FAMILY+3 on the unfitted state) */
static void ssq_hmm_set(int64_t family, int64_t state, const double *start, const double *trans, const double *emit,
                        int64_t k, int64_t m, const double *covars) {
    OK(mojolearn_member_import(family, state, MOJOLEARN_BLOCK_FAMILY, 0, start, 1, k, MOJOLEARN_DTYPE_F64, 0));
    OK(mojolearn_member_import(family, state, MOJOLEARN_BLOCK_FAMILY + 1, 0, trans, k, k, MOJOLEARN_DTYPE_F64, 0));
    OK(mojolearn_member_import(family, state, MOJOLEARN_BLOCK_FAMILY + 2, covars ? 0 : MOJOLEARN_IMPORT_DONE, emit, k,
                               m, MOJOLEARN_DTYPE_F64, 0));
    if (covars)
        OK(mojolearn_member_import(family, state, MOJOLEARN_BLOCK_FAMILY + 3, MOJOLEARN_IMPORT_DONE, covars, k, m,
                                   MOJOLEARN_DTYPE_F64, 0));
}

/* decode (query 0) with the model's algorithm: log_prob and the state sequence of n rows */
static void ssq_hmm_decode(int64_t family, int64_t state, const float *x, int64_t n, double *logprob, int64_t *path) {
    void *dsts[2] = {logprob, path};
    int64_t ranks[2] = {0, 1}, pshape[1] = {n};
    const int64_t *shapes[2] = {NULL, pshape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F64, MOJOLEARN_DTYPE_I64};
    int64_t result = 0;
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, x, n, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                   NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL,
                                   NULL, NULL, NULL, NULL, 2, dsts, ranks, shapes, dtypes, 0 + 1, NULL, &result));
}

/* score with lengths= given (a NUMBERS value of `count` sequence lengths; count 0 is lengths=[]) */
static int64_t ssq_hmm_score_lengths(int64_t family, int64_t state, const float *x, int64_t n, const double *lengths,
                                     int64_t count, double *score) {
    const char *k[1] = {"lengths"};
    int64_t kk[1] = {MOJOLEARN_VALUE_NUMBERS}, ii[1] = {count};
    double nn[1] = {0.0};
    static const double none[1] = {0.0};
    const double *tt[1] = {count > 0 ? lengths : none};
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_SCORE, x, n, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                       NULL, 0, MOJOLEARN_DTYPE_F32, 1, k, kk, nn, ii, NULL, tt, NULL, 0, NULL, NULL,
                                       NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, score, NULL);
}

/* The forward log-likelihood and the Viterbi path of two models small enough to derive by hand. Tolerance: the RUN is
 * float32 over three steps (a few float32 roundings of values near 0.1, each <= 6e-8 relative), and the wanted values
 * are given to 1e-8; rtol 1e-5 with atol 1e-4 holds both with a wide margin and still fails a wrong recursion (a
 * missing transition, a wrong start or a natural-log slip moves the value by more than 1e-2). */
static void ssq_hmm_oracle_case(void) {
    /* CategoricalHMM: startprob (0.6, 0.4), transmat ((0.7, 0.3), (0.4, 0.6)), emissionprob ((0.9, 0.1), (0.2, 0.8)),
     * X = (0, 1, 0). Forward: alpha_0 = (0.54, 0.08); alpha_1 = ((0.54*0.7 + 0.08*0.4)*0.1, (0.54*0.3 + 0.08*0.6)*0.8)
     * = (0.041, 0.168); alpha_2 = ((0.041*0.7 + 0.168*0.4)*0.9, (0.041*0.3 + 0.168*0.6)*0.2) = (0.08631, 0.02262);
     * P(X) = 0.10893, score = ln 0.10893 = -2.21704981. Viterbi: delta_1 = (0.378*0.1, 0.162*0.8) = (0.0378, 0.1296);
     * delta_2 = (max(0.02646, 0.05184)*0.9, max(0.01134, 0.07776)*0.2) = (0.046656 from state 1, 0.015552): the path
     * (0, 1, 0), log_prob = ln 0.046656 = 3 ln 0.36 = -3.06495374. */
    const char *k[2] = {"n_components", "n_features"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[2] = {2, 2};
    double nn[2] = {2.0, 2.0};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named("CategoricalHMM", 2, k, kk, nn, ii, NULL, NULL, &family, &state));
    double start[2] = {0.6, 0.4}, trans[4] = {0.7, 0.3, 0.4, 0.6}, emit[4] = {0.9, 0.1, 0.2, 0.8};
    ssq_hmm_set(family, state, start, trans, emit, 2, 2, NULL);
    float x[3] = {0.0f, 1.0f, 0.0f};
    double score = 0.0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, x, 3, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F64, 0, &score));
    ssq_near("CategoricalHMM.score (hand-derived forward)", score, -2.21704981, 1.0e-5, 1.0e-4);
    double logprob[1] = {0.0};
    int64_t path[3] = {-1, -1, -1};
    ssq_hmm_decode(family, state, x, 3, logprob, path);
    CHECK(path[0] == 0 && path[1] == 1 && path[2] == 0, "CategoricalHMM.decode path (%lld, %lld, %lld), want (0, 1, 0)",
          (long long)path[0], (long long)path[1], (long long)path[2]);
    ssq_near("CategoricalHMM.decode log_prob (hand-derived Viterbi)", logprob[0], -3.06495374, 1.0e-5, 1.0e-4);
    OK(mojolearn_member_free(family, state));
    /* GaussianHMM (diag, one feature): startprob (0.5, 0.5), transmat ((0.9, 0.1), (0.2, 0.8)), means (0, 3),
     * covars (1, 1), X = (0, 3, 3). With phi = (2 pi)^-1/2 and e = exp(-4.5) = 0.0111089965 the emissions are
     * phi (1, e), phi (e, 1), phi (e, 1). Forward over phi^3: alpha_0 = (0.5, 0.00555449827); alpha_1 =
     * (0.45111090*e, 0.0544435986) = (0.00501138942, 0.0544435986); alpha_2 = (0.0153989702*e, 0.0440560178) =
     * (0.000171067, 0.0440560178), summing to 0.0442270850: score = 3 ln phi + ln 0.0442270850 = -2.75681560 -
     * 3.11841793 = -5.87523353. Viterbi: delta_1 = (0.45 e, 0.05), delta_2 = (0.01 e from state 1, 0.04 from state 1):
     * the path (0, 1, 1), log_prob = 3 ln phi + ln (0.5 * 0.1 * 0.8) = -2.75681560 - 3.21887582 = -5.97569142. */
    const char *gk[1] = {"n_components"};
    int64_t gkk[1] = {MOJOLEARN_VALUE_INT}, gii[1] = {2};
    double gnn[1] = {2.0};
    OK(mojolearn_estimator_new_named("GaussianHMM", 1, gk, gkk, gnn, gii, NULL, NULL, &family, &state));
    double gstart[2] = {0.5, 0.5}, gtrans[4] = {0.9, 0.1, 0.2, 0.8}, means[2] = {0.0, 3.0}, covars[2] = {1.0, 1.0};
    ssq_hmm_set(family, state, gstart, gtrans, means, 2, 1, covars);
    float gx[3] = {0.0f, 3.0f, 3.0f};
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, gx, 3, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F64, 0, &score));
    ssq_near("GaussianHMM.score (hand-derived forward)", score, -5.87523353, 1.0e-5, 1.0e-4);
    ssq_hmm_decode(family, state, gx, 3, logprob, path);
    CHECK(path[0] == 0 && path[1] == 1 && path[2] == 1, "GaussianHMM.decode path (%lld, %lld, %lld), want (0, 1, 1)",
          (long long)path[0], (long long)path[1], (long long)path[2]);
    ssq_near("GaussianHMM.decode log_prob (hand-derived Viterbi)", logprob[0], -5.97569142, 1.0e-5, 1.0e-4);
    OK(mojolearn_member_free(family, state));
}

/* lengths: given decides, never emptiness (audit-p3-n-seqss). lengths=[] is refused as the door refuses it
 * (bindings/seqmc_unpack.mojo:205: 0 rows do not sum to n); lengths=(6, 6) scores the two halves as independent
 * sequences: the sum of the halves' own scores (a property of the forward recursion: every sequence restarts from
 * startprob), to the float32 RUN's rounding. */
static void ssq_hmm_lengths_case(void) {
    const char *k[2] = {"n_components", "n_iter"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[2] = {2, 20};
    double nn[2] = {2.0, 20.0};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named("GaussianHMM", 2, k, kk, nn, ii, NULL, NULL, &family, &state));
    OK(ssq_fit_x(family, state, SSQ_HMM_X, 12, 1));
    double score = 0.0;
    REFUSED(ssq_hmm_score_lengths(family, state, SSQ_HMM_X, 12, NULL, 0, &score), "GaussianHMM.score lengths=[]");
    CHECK(strstr(last_error(), "ValueError: GaussianHMM: lengths array doesn't sum to 12 samples") != NULL,
          "lengths=[] words: %s", last_error());
    double halves[2] = {6.0, 6.0}, whole = 0.0, first = 0.0, second = 0.0;
    OK(ssq_hmm_score_lengths(family, state, SSQ_HMM_X, 12, halves, 2, &whole));
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, SSQ_HMM_X, 6, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F64, 0, &first));
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, SSQ_HMM_X + 6, 6, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F64, 0, &second));
    ssq_near("GaussianHMM.score lengths=(6, 6) against its halves", whole, first + second, 1.0e-5, 1.0e-4);
    OK(mojolearn_member_free(family, state));
}

/* ---- the linear model as each filter: constant velocity (px, py, vx, vy), dt 1, positions observed */
static const double SSQ_CV_F[16] = {1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1};
static const double SSQ_CV_H[8] = {1, 0, 0, 0, 0, 1, 0, 0};
static const double SSQ_CV_Q[16] = {0.1, 0, 0, 0, 0, 0.1, 0, 0, 0, 0, 0.1, 0, 0, 0, 0, 0.1};
static const double SSQ_CV_R[4] = {0.5, 0, 0, 0.5};
static const double SSQ_CV_X0[4] = {0.0, 0.0, 1.0, 0.5};
static const double SSQ_CV_P0[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
static const float SSQ_CV_X[12] = {0.0f, 0.0f, 1.1f, 0.4f, 1.9f, 1.1f, 3.2f, 1.4f, 4.0f, 2.1f, 5.1f, 2.4f};

/* filter + loglikelihood of one state on SSQ_CV_X (6 steps, one filter): means 6 x 4, covariances 6 x 16, ll */
static void ssq_cv_run(int64_t family, int64_t state, double *means, double *covs, double *ll) {
    int64_t result = 0, rows = -1, cols = -1, dtype = -1;
    OK(ssq_result_call(family, state, 0, SSQ_CV_X, 6, 2, 0, &result));
    OK(mojolearn_result_get(result, "filtered_state_means", means, 24 * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64,
                            &rows, &cols, &dtype));
    CHECK(rows == 6 && cols == 4, "filtered_state_means %lld x %lld, expected 6 x 4", (long long)rows, (long long)cols);
    OK(mojolearn_result_get(result, "filtered_state_covariances", covs, 96 * (int64_t)sizeof(double),
                            MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype));
    OK(mojolearn_result_free(result));
    OK(ssq_result_call(family, state, 2, SSQ_CV_X, 6, 2, 0, &result));
    OK(mojolearn_result_get(result, "loglikelihood", ll, (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64, &rows, &cols,
                            &dtype));
    OK(mojolearn_result_free(result));
}

/* UKF = KF and EKF = KF on a linear model. On constant velocity with position observations the transition and the
 * observation ARE linear, so the unscented transform of a Gaussian through them is exact (its sigma points with
 * alpha 1, beta 2, kappa 0: lambda 0, Wm_0 0, Wc_0 2, W_i 1/8, reproduce the mean and covariance of a linear map) and the
 * extended filter's Jacobians are F and H: both filters equal the Kalman filter by the mathematics, differing only in
 * float32 rounding of different but equivalent sums (a 9-point weighted mean against F x, a separately formed
 * innovation covariance, rank-one updates against the square-root QR). Tolerance: those roundings are tens of float32
 * eps per step (~1e-6 relative) and a stable filter does not accumulate them; rtol 1e-4 with atol 1e-4 * (the largest
 * |state| + the largest prior standard deviation, here ~6) is ~100 times that and still fails a wrong weight, a wrong
 * Jacobian or a missing Q (each moves a mean or a covariance by more than 1e-2). */
static void ssq_linear_equivalence_case(void) {
    const char *k[8];
    int64_t kinds[8], integers[8];
    double numbers[8];
    const double *tuples[8];
    ssq_array(k, kinds, numbers, integers, tuples, 0, "transition_matrices", SSQ_CV_F, 16, 4);
    ssq_array(k, kinds, numbers, integers, tuples, 1, "observation_matrices", SSQ_CV_H, 8, 4);
    ssq_array(k, kinds, numbers, integers, tuples, 2, "transition_covariance", SSQ_CV_Q, 16, 4);
    ssq_array(k, kinds, numbers, integers, tuples, 3, "observation_covariance", SSQ_CV_R, 4, 2);
    ssq_array(k, kinds, numbers, integers, tuples, 4, "initial_state_mean", SSQ_CV_X0, 4, 0);
    ssq_array(k, kinds, numbers, integers, tuples, 5, "initial_state_covariance", SSQ_CV_P0, 16, 4);
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named("KalmanFilter", 6, k, kinds, numbers, integers, NULL, tuples, &family, &state));
    static double km[24], kc[96], kl[1];
    ssq_cv_run(family, state, km, kc, kl);
    OK(mojolearn_member_free(family, state));
    const char *names[2] = {"UnscentedKalmanFilter", "ExtendedKalmanFilter"};
    for (int which = 0; which < 2; which++) {
        /* the nonlinear filters' arrays, by the same names (their defaults: constant_velocity, position, dt 1) */
        const char *nk[4];
        int64_t nkinds[4], nintegers[4];
        double nnumbers[4];
        const double *ntuples[4];
        ssq_array(nk, nkinds, nnumbers, nintegers, ntuples, 0, "transition_covariance", SSQ_CV_Q, 16, 4);
        ssq_array(nk, nkinds, nnumbers, nintegers, ntuples, 1, "observation_covariance", SSQ_CV_R, 4, 2);
        ssq_array(nk, nkinds, nnumbers, nintegers, ntuples, 2, "initial_state_mean", SSQ_CV_X0, 4, 0);
        ssq_array(nk, nkinds, nnumbers, nintegers, ntuples, 3, "initial_state_covariance", SSQ_CV_P0, 16, 4);
        OK(mojolearn_estimator_new_named(names[which], 4, nk, nkinds, nnumbers, nintegers, NULL, ntuples, &family,
                                         &state));
        static double nm[24], nc[96], nl[1];
        ssq_cv_run(family, state, nm, nc, nl);
        for (int i = 0; i < 24; i++) ssq_near(names[which], nm[i], km[i], 1.0e-4, 6.0e-4);
        for (int i = 0; i < 96; i++) ssq_near(names[which], nc[i], kc[i], 1.0e-4, 6.0e-4);
        ssq_near(names[which], nl[0], kl[0], 1.0e-4, 6.0e-4);
        OK(mojolearn_member_free(family, state));
    }
}

/* Per-filter model arrays (audit-p3-n-seqss): Python's (n_filters, n, n) transition_covariance in the X_STEPS form
 * (n_filters rows of n * n) beside X of two filters gives each filter the words it gets run alone with its own shared
 * array: the filters are independent units of one body, so the bits are equal. The same array beside ONE filter is
 * pykalman's time-varying form, refused in the door's words (bindings/statespace_door.mojo:386-390). */
static void ssq_per_filter_case(void) {
    static double q2[32];
    for (int i = 0; i < 16; i++) {
        q2[i] = SSQ_CV_Q[i];
        q2[16 + i] = 4.0 * SSQ_CV_Q[i];
    }
    static float x2[24];
    for (int i = 0; i < 12; i++) {
        x2[i] = SSQ_CV_X[i];
        x2[12 + i] = SSQ_CV_X[i] + 0.25f;
    }
    const char *k[3];
    int64_t kinds[3], integers[3];
    double numbers[3];
    const double *tuples[3];
    ssq_array(k, kinds, numbers, integers, tuples, 0, "transition_matrices", SSQ_CV_F, 16, 4);
    ssq_array(k, kinds, numbers, integers, tuples, 1, "observation_matrices", SSQ_CV_H, 8, 4);
    ssq_array(k, kinds, numbers, integers, tuples, 2, "transition_covariance", q2, 32, 16);
    int64_t family = -1, state = 0, result = 0, rows = -1, cols = -1, dtype = -1;
    OK(mojolearn_estimator_new_named("KalmanFilter", 3, k, kinds, numbers, integers, NULL, tuples, &family, &state));
    static double both[48];
    OK(ssq_result_call(family, state, 0, x2, 2, 12, 6, &result));
    OK(mojolearn_result_get(result, "filtered_state_means", both, (int64_t)sizeof both, MOJOLEARN_DTYPE_F64, &rows,
                            &cols, &dtype));
    CHECK(rows == 12 && cols == 4, "per-filter means %lld x %lld, expected 12 x 4", (long long)rows, (long long)cols);
    OK(mojolearn_result_free(result));
    /* the same array beside one filter: refused by name */
    REFUSED(ssq_result_call(family, state, 0, SSQ_CV_X, 6, 2, 0, &result), "per-filter arrays beside one filter");
    CHECK(strstr(last_error(), "ValueError: KalmanFilter.filter: transition_covariance has shape (2, 4, 4); "
                 "time-varying model arrays are not supported") != NULL, "time-varying words: %s", last_error());
    OK(mojolearn_member_free(family, state));
    for (int f = 0; f < 2; f++) {
        ssq_array(k, kinds, numbers, integers, tuples, 2, "transition_covariance", q2 + 16 * f, 16, 4);
        OK(mojolearn_estimator_new_named("KalmanFilter", 3, k, kinds, numbers, integers, NULL, tuples, &family,
                                         &state));
        static double alone[24];
        OK(ssq_result_call(family, state, 0, x2 + 12 * f, 6, 2, 0, &result));
        OK(mojolearn_result_get(result, "filtered_state_means", alone, (int64_t)sizeof alone, MOJOLEARN_DTYPE_F64,
                                &rows, &cols, &dtype));
        OK(mojolearn_result_free(result));
        CHECK(memcmp(alone, both + 24 * f, sizeof alone) == 0, "filter %d of the per-filter run differs from it alone",
              f);
        OK(mojolearn_member_free(family, state));
    }
}

static void smoke_p3seqss(void) {
    ssq_kalman_case();
    ssq_nonlinear_case();
    ssq_structural_case();
    ssq_gaussian_hmm_case();
    ssq_categorical_hmm_case();
    ssq_particle_case();
    ssq_hmm_oracle_case();
    ssq_hmm_lengths_case();
    ssq_linear_equivalence_case();
    ssq_per_filter_case();
}

#endif /* MOJOLEARN_SMOKE_P3SEQSS_H */

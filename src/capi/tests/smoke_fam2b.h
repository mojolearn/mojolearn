/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_fam2b.h: THE KERNEL AND PROBABILISTIC FAMILIES FROM PLAIN C (lane fam2-b, family wave pass 2, 2026-12-06).
 * Included by capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and the
 * generated conformance.h (the fixtures), and run from main() as smoke_fam2b(). Every member is made BY NAME with
 * non-default parameters on MOJOLEARN_DEVICE_DEFAULT (so a GPU library runs every case on its GPU), fitted on the
 * conformance fixture its schema names ("shared": MOJOLEARN_CONFORMANCE_X; "counts": MOJOLEARN_CONFORMANCE_COUNTS_X).
 *
 * Lane csmoke2-a (2026-12-09): every check the member case form expresses moved to member_cases_csmoke_a.json
 * (fam2b_*: the predicted codes, scores of 1, probability rows, means_ / theta_ / priors_ / class_count_ / X_fit_ /
 * info_ / n_classes_ / n_features_in_ / random_offset_, finite outputs, predict_std >= 0, every refusal in its words,
 * the fast library's digest refusal and two equal fits one digest; C recoverable at 830ccb6d3b). What stays here:
 *   - C interface entries: each class's family code (the new entry's out-parameter), mojolearn_member_outputs' width
 *     and dtype for SVC(probability=True).predict_proba (the dst sizing entry), RBFSampler.fit_transform's fit_output
 *     word in the method table (a schema description entry);
 *   - checks waiting on a member case form (csmoke2-a RESULT, FORM NEEDED): a SCORE equal to the metric of the state's
 *     own PREDICT (accuracy where the codes are not all right; R^2 in float32 residuals), predict_log_proba's rows
 *     whose exp sums to 1, SVC's decision sign equal to its code row by row, coef_[0] > 0 (one element's sign).
 */

enum { F2B_R = MOJOLEARN_CONFORMANCE_ROWS, F2B_C = MOJOLEARN_CONFORMANCE_COLS, F2B_K = MOJOLEARN_CONFORMANCE_CLASSES };

/* NEW by name with one parameter (kind MOJOLEARN_VALUE_*; text for a TEXT value) or none (key NULL) */
static void f2b_new1(const char *est, const char *key, int64_t kind, double number, const char *text,
                     int64_t *family, int64_t *state) {
    const char *k[1] = {key};
    int64_t kk[1] = {kind};
    double nn[1] = {number};
    const char *tt[1] = {text};
    OK(mojolearn_estimator_new_named(est, key ? 1 : 0, key ? k : NULL, key ? kk : NULL, key ? nn : NULL, NULL,
                                     key ? tt : NULL, NULL, family, state));
}

/* FIT on the fixture x: y the class codes (codes 1) or the float targets (codes 0) */
static int64_t f2b_fit_rc(int64_t family, int64_t state, const float *x, int codes) {
    if (codes)
        return mojolearn_member_fit(family, state, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y_CODES,
                                    F2B_R, 1, MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, F2B_K, 0, 0, NULL, 0, 0,
                                    0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
    return mojolearn_member_fit(family, state, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y, F2B_R, 1,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                                NULL, NULL, NULL, NULL);
}

/* attribute `name` as float64 words into dst (cap words); *rows / *cols its shape */
static void f2b_attr(const char *est, int64_t state, const char *name, double *dst, int64_t cap, int64_t *rows,
                     int64_t *cols) {
    int64_t t = -1;
    *rows = 0;
    *cols = 0;
    OK(mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, rows, cols, &t));
    CHECK(*rows * *cols <= cap, "%s.%s: %lld x %lld words, more than %lld", est, name, (long long)*rows,
          (long long)*cols, (long long)cap);
    if (*rows * *cols <= cap)
        OK(mojolearn_estimator_attribute(est, state, name, dst, cap * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64,
                                         rows, cols, &t));
}

/* PREDICT class codes; returns how many equal the fixture's codes */
static int f2b_predict_codes(int64_t family, int64_t state, const float *x, int32_t *codes) {
    for (int i = 0; i < F2B_R; i++) codes[i] = -1;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, 0, codes, F2B_R, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
    int hits = 0;
    for (int i = 0; i < F2B_R; i++) hits += codes[i] == MOJOLEARN_CONFORMANCE_Y_CODES[i];
    return hits;
}

/* WAITING (FORM NEEDED, an output equal to a metric of another): SCORE of a classifier equals the accuracy of its own
   PREDICT (Python: _Classifier.score -> the predicted codes) */
static void f2b_score_is_accuracy(const char *est, int64_t family, int64_t state, const float *x, int hits) {
    double value = -1;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32,
                             MOJOLEARN_CONFORMANCE_Y_CODES, F2B_R, 1, MOJOLEARN_DTYPE_I32, NULL, 0, 0, NULL, 0, 0, 0, 0, &value));
    CHECK(fabs(value - (double)hits / F2B_R) <= 1e-12, "%s.score %g, its own predict's accuracy %g", est, value,
          (double)hits / F2B_R);
}

/* WAITING (FORM NEEDED, as above): SCORE of a regressor is R^2 of its own PREDICT (computed here in float64 from the
   float32 predictions) */
static void f2b_score_is_r2(const char *est, int64_t family, int64_t state, const float *x) {
    float pred[F2B_R];
    double value = -2, mean = 0, ss_res = 0, ss_tot = 0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, 0, pred, F2B_R, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32,
                             MOJOLEARN_CONFORMANCE_Y, F2B_R, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL, 0, 0, 0, 0, &value));
    for (int i = 0; i < F2B_R; i++) mean += MOJOLEARN_CONFORMANCE_Y[i];
    mean /= F2B_R;
    for (int i = 0; i < F2B_R; i++) {
        /* the residual and its square in float32, as scikit-learn's r2_score computes on float32 y and predictions
           (its dtype is the inputs' matching floating dtype) and as the product's R^2 program does
           (core/member_score.mojo member_score_r2 -> core/gp_native_score.mojo gpr_score_program, the program
           Python's SVR / GPR score runs); lane cfix-b: the float64 residuals here differed from it by 7e-9 */
        float r32 = MOJOLEARN_CONFORMANCE_Y[i] - pred[i], t32 = (float)((double)MOJOLEARN_CONFORMANCE_Y[i] - mean);
        ss_res += (double)(r32 * r32);
        ss_tot += (double)(t32 * t32);
    }
    double r2 = 1.0 - ss_res / ss_tot;
    /* float32 residuals and a float32 mean: the member's program and this serial sum agree to the rounding of
       twelve float32 terms per sum (16 float32 epsilons, relative), not to float64's last bits */
    CHECK(fabs(value - r2) <= 16.0 * 1.1920929e-07 * (1.0 + fabs(r2)), "%s.score %.17g, R^2 of its own predict %.17g",
          est, value, r2);
}

/* KEPT (C interface): the family code the new entry answers for each class, made as its member case makes it */
static void f2b_family_is(const char *est, int n, const char *const *k, const int64_t *kk, const double *nn,
                          const char *const *tt, int64_t want) {
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(est, n, k, kk, nn, NULL, tt, NULL, &family, &state));
    CHECK(family == want, "%s family %lld, expected %lld", est, (long long)family, (long long)want);
    if (state != 0) OK(mojolearn_member_free(family, state));
}

static void f2b_families(void) {
    const char *lk[2] = {"solver", "shrinkage"};
    int64_t lkk[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
    double lnn[2] = {0, 0};
    const char *ltt[2] = {"lsqr", "auto"};
    f2b_family_is(MOJOLEARN_EST_LINEARDISCRIMINANTANALYSIS, 2, lk, lkk, lnn, ltt, MOJOLEARN_FAMILY_DISCRIMINANT);
    const char *bk[1] = {"binarize"}, *ak[1] = {"alpha"}, *nk[1] = {"norm"};
    int64_t fk[1] = {MOJOLEARN_VALUE_FLOAT}, bok[1] = {MOJOLEARN_VALUE_BOOL};
    double half[1] = {0.5}, b25[1] = {2.5}, one[1] = {1};
    const char *none1[1] = {NULL};
    f2b_family_is(MOJOLEARN_EST_MULTINOMIALNB, 1, ak, fk, half, none1, MOJOLEARN_FAMILY_NAIVE_BAYES);
    f2b_family_is(MOJOLEARN_EST_BERNOULLINB, 1, bk, fk, b25, none1, MOJOLEARN_FAMILY_NAIVE_BAYES);
    f2b_family_is(MOJOLEARN_EST_COMPLEMENTNB, 1, nk, bok, one, none1, MOJOLEARN_FAMILY_NAIVE_BAYES);
    f2b_family_is(MOJOLEARN_EST_CATEGORICALNB, 1, ak, fk, half, none1, MOJOLEARN_FAMILY_NAIVE_BAYES);
    const char *sk[2] = {"kernel", "C"};
    int64_t skk[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT};
    double snn[2] = {0, 10.0};
    const char *stt[2] = {"linear", NULL};
    f2b_family_is(MOJOLEARN_EST_SVC, 2, sk, skk, snn, stt, MOJOLEARN_FAMILY_KERNEL_SVM);
    const char *kk2[2] = {"alpha", "kernel"};
    int64_t kkk[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_TEXT};
    double knn[2] = {0.5, 0};
    const char *ktt[2] = {NULL, "rbf"};
    f2b_family_is(MOJOLEARN_EST_KERNELRIDGE, 2, kk2, kkk, knn, ktt, MOJOLEARN_FAMILY_KERNEL_RIDGE);
    const char *rk[3] = {"gamma", "n_components", "random_state"};
    int64_t rkk[3] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double rnn[3] = {0.5, 8, 1};
    const char *rtt[3] = {NULL, NULL, NULL};
    f2b_family_is(MOJOLEARN_EST_RBFSAMPLER, 3, rk, rkk, rnn, rtt, MOJOLEARN_FAMILY_KERNEL_APPROX);
    const char *gk[1] = {"alpha"};
    double pinned[1] = {9.5367431640625e-07};
    f2b_family_is(MOJOLEARN_EST_GAUSSIANPROCESSREGRESSOR, 1, gk, fk, pinned, none1, MOJOLEARN_FAMILY_GP);
    /* KEPT (schema description entry): RBFSampler.fit_transform's fit_output word in the method table */
    int64_t fit_output = -1;
    OK(mojolearn_estimator_method(MOJOLEARN_EST_RBFSAMPLER, "fit_transform", 0, NULL, 0, NULL, NULL, &fit_output, NULL,
                                  NULL, NULL, NULL, NULL));
    CHECK(fit_output == MOJOLEARN_OP_TRANSFORM, "RBFSampler.fit_transform fit_output %lld", (long long)fit_output);
}

/* WAITING: MultinomialNB(alpha=0.5) / ComplementNB(norm=True) on the counts fixture (not separated by construction):
   score = the accuracy of their own predict */
static void f2b_discrete_score(const char *est, const char *key, int64_t kind, double number) {
    const float *cx = MOJOLEARN_CONFORMANCE_COUNTS_X;
    int64_t family = -1, state = 0;
    int32_t codes[F2B_R];
    f2b_new1(est, key, kind, number, NULL, &family, &state);
    OK(f2b_fit_rc(family, state, cx, 1));
    int hits = f2b_predict_codes(family, state, cx, codes);
    f2b_score_is_accuracy(est, family, state, cx, hits);
    OK(mojolearn_member_free(family, state));
}

/* WAITING: GaussianNB(var_smoothing=1e-6).predict_log_proba rows whose exp sums to 1 (1e-4) */
static void f2b_gaussian_log_proba(void) {
    const char *gnb = MOJOLEARN_EST_GAUSSIANNB;
    const float *x = MOJOLEARN_CONFORMANCE_X;
    int64_t family = -1, state = 0, op = -1, query = -1;
    double logp[F2B_R * F2B_K];
    f2b_new1(gnb, "var_smoothing", MOJOLEARN_VALUE_FLOAT, 1e-6, NULL, &family, &state);
    OK(f2b_fit_rc(family, state, x, 1));
    /* predict_log_proba: PREDICT with its query word (ABI 8: flags = query + 1) */
    OK(mojolearn_estimator_method(gnb, "predict_log_proba", 0, NULL, 0, NULL, &op, NULL, NULL, NULL, NULL, NULL,
                                  &query));
    CHECK(op == MOJOLEARN_OP_PREDICT && query >= 0, "GaussianNB.predict_log_proba op %lld query %lld", (long long)op,
          (long long)query);
    if (query >= 0) {
        OK(mojolearn_member_call(family, state, op, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, logp, F2B_R,
                                 F2B_K, MOJOLEARN_DTYPE_F64, query + 1, NULL));
        for (int i = 0; i < F2B_R; i++)
            CHECK(fabs(exp(logp[i * F2B_K]) + exp(logp[i * F2B_K + 1]) - 1.0) <= 1e-4,
                  "GaussianNB predict_log_proba row %d: %g %g", i, logp[i * F2B_K], logp[i * F2B_K + 1]);
    }
    OK(mojolearn_member_free(family, state));
}

/* WAITING: SVC(kernel='linear', C=10) decision sign = its code row by row; coef_[0] > 0 (class 1 is +10 in every
   feature). KEPT (dst sizing entry): SVC(probability=True)'s predict_proba width and dtype */
static void f2b_kernel_svm(void) {
    const char *svc = MOJOLEARN_EST_SVC;
    const float *x = MOJOLEARN_CONFORMANCE_X;
    int64_t family = -1, state = 0, rows = 0, cols = 0;
    int32_t codes[F2B_R];
    double words[64], decision[F2B_R];
    const char *k[2] = {"kernel", "C"};
    int64_t kk[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT};
    double nn[2] = {0, 10.0};
    const char *tt[2] = {"linear", NULL};
    OK(mojolearn_estimator_new_named(svc, 2, k, kk, nn, NULL, tt, NULL, &family, &state));
    OK(f2b_fit_rc(family, state, x, 1));
    (void)f2b_predict_codes(family, state, x, codes);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_DECISION, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             0, NULL, 0, 0, decision, F2B_R, 1, MOJOLEARN_DTYPE_F64, 0, NULL));
    for (int i = 0; i < F2B_R; i++)
        CHECK((decision[i] > 0) == (codes[i] == 1), "SVC decision_function row %d %g against code %d", i, decision[i],
              codes[i]);
    f2b_attr(svc, state, "coef_", words, 64, &rows, &cols);
    CHECK(rows == 1 && cols == F2B_C && words[0] > 0, "SVC coef_ %lld x %lld, [0] %g (class 1 is +10 in every feature)",
          (long long)rows, (long long)cols, words[0]);
    OK(mojolearn_member_free(family, state));
    {
        const char *pk[4] = {"kernel", "C", "probability", "random_state"};
        int64_t pkk[4] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT};
        double pnn[4] = {0, 10.0, 1, 0};
        int64_t pii[4] = {0, 0, 1, 0};
        const char *ptt[4] = {"linear", NULL, NULL, NULL};
        int64_t oc = -1, od = -1;
        OK(mojolearn_estimator_new_named(svc, 4, pk, pkk, pnn, pii, ptt, NULL, &family, &state));
        OK(f2b_fit_rc(family, state, x, 1));
        OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_PREDICT_PROBA, 0, 0, F2B_C, 0, NULL, &oc, &od));
        CHECK(oc == F2B_K && od == MOJOLEARN_DTYPE_F64, "SVC(probability=True) predict_proba outputs %lld, dtype %lld",
              (long long)oc, (long long)od);
        OK(mojolearn_member_free(family, state));
    }
}

/* WAITING: the regressors' score is R^2 of their own predict (SVR(kernel='linear', epsilon=0.01), KernelRidge(alpha=0.5,
   kernel='rbf'), GaussianProcessRegressor(alpha=2**-20) and (normalize_y=True)) */
static void f2b_regressor_scores(void) {
    const float *x = MOJOLEARN_CONFORMANCE_X;
    int64_t family = -1, state = 0;
    const char *rk[2] = {"kernel", "epsilon"};
    int64_t rkk[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT};
    double rnn[2] = {0, 0.01};
    const char *rtt[2] = {"linear", NULL};
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_SVR, 2, rk, rkk, rnn, NULL, rtt, NULL, &family, &state));
    OK(f2b_fit_rc(family, state, x, 0));
    f2b_score_is_r2(MOJOLEARN_EST_SVR, family, state, x);   /* composed: R^2 of PREDICT (the member publishes no score) */
    OK(mojolearn_member_free(family, state));
    const char *k[2] = {"alpha", "kernel"};
    int64_t kk[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_TEXT};
    double nn[2] = {0.5, 0};
    const char *tt[2] = {NULL, "rbf"};
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KERNELRIDGE, 2, k, kk, nn, NULL, tt, NULL, &family, &state));
    OK(f2b_fit_rc(family, state, x, 0));
    f2b_score_is_r2(MOJOLEARN_EST_KERNELRIDGE, family, state, x);   /* one target, no weights: r2_weighted is R^2 */
    OK(mojolearn_member_free(family, state));
    /* alpha given explicitly as the pinned 2**-20 (core/schema/gp.json's default): NUMERIC_IDENTICAL refuses every
     * other nonzero ridge (DEVIATION 1751) */
    f2b_new1(MOJOLEARN_EST_GAUSSIANPROCESSREGRESSOR, "alpha", MOJOLEARN_VALUE_FLOAT, 9.5367431640625e-07, NULL, &family,
             &state);
    OK(f2b_fit_rc(family, state, x, 0));
    f2b_score_is_r2(MOJOLEARN_EST_GAUSSIANPROCESSREGRESSOR, family, state, x);
    OK(mojolearn_member_free(family, state));
    f2b_new1(MOJOLEARN_EST_GAUSSIANPROCESSREGRESSOR, "normalize_y", MOJOLEARN_VALUE_BOOL, 1, NULL, &family, &state);
    OK(f2b_fit_rc(family, state, x, 0));
    f2b_score_is_r2("GaussianProcessRegressor(normalize_y=True)", family, state, x);
    OK(mojolearn_member_free(family, state));
}

static void smoke_fam2b(void) {
    int64_t device = -1, vendor = -1, mode = -1;
    OK(mojolearn_core_column(&device, &vendor, &mode));
    f2b_families();
    f2b_discrete_score(MOJOLEARN_EST_MULTINOMIALNB, "alpha", MOJOLEARN_VALUE_FLOAT, 0.5);
    f2b_discrete_score(MOJOLEARN_EST_COMPLEMENTNB, "norm", MOJOLEARN_VALUE_BOOL, 1);
    f2b_gaussian_log_proba();
    f2b_kernel_svm();
    f2b_regressor_scores();
    printf("capi_smoke: fam2b cases done (column device %lld vendor %lld mode %lld)\n", (long long)device,
           (long long)vendor, (long long)mode);
}

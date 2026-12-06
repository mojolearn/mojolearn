/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_fam2b.h: THE KERNEL AND PROBABILISTIC FAMILIES FROM PLAIN C (lane fam2-b, family wave pass 2, 2026-12-06).
 * Included by capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and the
 * generated conformance.h (the fixtures), and run from main() as smoke_fam2b(). Every member is made BY NAME with
 * non-default parameters on MOJOLEARN_DEVICE_DEFAULT (so a GPU library runs every case on its GPU), fitted on the
 * conformance fixture its schema names ("shared": MOJOLEARN_CONFORMANCE_X; "counts": MOJOLEARN_CONFORMANCE_COUNTS_X,
 * core/schema/*.json "fixture"), then each served method is called, attributes are read, one refusal per class is
 * checked against the Python door's exact words (the schema's text, audited byte for byte in afam1-b-RESULT.md
 * "ROUTE FACTS AND C SMOKE TEXT"), and the fitted digest is printed ("capi_smoke: fam2b digest <class> <hex>", for a
 * cross-column comparison: identical mode gives the same digest on every column) with a second equal fit giving the
 * same digest. Expectations are properties of the fixture computed here (group means, class counts, the separated
 * groups' codes, determinism, a SCORE equal to the metric of the state's own PREDICT), never stored numbers.
 *
 *   KernelSvm     SVC(kernel='linear', C=10) predict / decision_function / score / coef_; SVC(kernel='bogus') and
 *                 the C-only kernel='tanimoto'; SVR(kernel='linear', epsilon=0.01) predict / score; SVR(C=0.0)
 *   KernelRidge   KernelRidge(alpha=0.5, kernel='rbf') predict / score / X_fit_; kernel='bogus'
 *   KernelApprox  RBFSampler(gamma=0.5, n_components=8, random_state=1) fit_transform / random_offset_;
 *                 n_components=0; Nystroem(n_components=4) transform; kernel='precomputed'
 *   NaiveBayes    GaussianNB(var_smoothing=1e-6) predict / predict_log_proba / score / theta_; var_smoothing=-1.0;
 *                 MultinomialNB(alpha=0.5), BernoulliNB(binarize=2.5), ComplementNB(norm=True),
 *                 CategoricalNB(alpha=0.5) on the counts fixture: class_count_, predict, alpha refusals
 *   Discriminant  LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto') predict / predict_proba / score / means_;
 *                 solver='bogus'; QuadraticDiscriminantAnalysis(reg_param=0.1) on the counts fixture, priors_;
 *                 shrinkage=0.5 with 'svd'
 *   Gp            GaussianProcessRegressor(alpha=0.01) predict / predict_std / score / info_; optimizer='bogus';
 *                 GaussianProcessRegressor(normalize_y=True) score / predict_std (the scaler route slots);
 *                 GaussianProcessClassifier(max_iter_predict=50) predict / predict_proba / n_classes_;
 *                 multi_class='one_vs_one'
 */

enum { F2B_R = MOJOLEARN_CONFORMANCE_ROWS, F2B_C = MOJOLEARN_CONFORMANCE_COLS, F2B_K = MOJOLEARN_CONFORMANCE_CLASSES };

static int64_t f2b_mode = -1;

/* (lane CAPI-STATE: `f2b_hex64` is gone: capi_smoke.c `digest_or_refused` checks a served digest's 64 hex digits) */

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

/* one parameter refused at FIT (every refusal below is a fit-stage check: core/schema/*.json "stage") */
static void f2b_refused_at_fit(const char *est, const float *x, int codes, const char *key, int64_t kind,
                               double number, const char *text, const char *want) {
    int64_t family = -1, state = 0;
    f2b_new1(est, key, kind, number, text, &family, &state);
    char what[160];
    snprintf(what, sizeof what, "%s(%s=...).fit", est, key);
    REFUSED(f2b_fit_rc(family, state, x, codes), what);
    EXPECT_TEXT(want);
    OK(mojolearn_member_free(family, state));
}

/* the digest of a fitted state: printed (identical library), refused in digest_'s words (fast library) */
static void f2b_digest(const char *est, int64_t family, int64_t state, char *text) {
    int64_t length = 0;
    text[0] = '\0';
    if (f2b_mode == MOJOLEARN_MODE_FAST) {
        REFUSED(mojolearn_member_digest(family, state, text, 65, &length), "a fast library's digest");
        return;
    }
    /* lane CAPI-STATE: served (Python's digest_) or refused in words, as the estimator's conformance case says */
    int served = digest_or_refused(est, family, state, text);
    printf("capi_smoke: fam2b digest %s %s\n", est, served ? text : "refused");
}

/* a second state with the same parameters, fitted on the same data, has the same digest (identical library) */
static void f2b_same_digest(const char *est, const char *key, int64_t kind, double number, const char *text,
                            const float *x, int codes, const char *first) {
    if (f2b_mode == MOJOLEARN_MODE_FAST) return;
    int64_t family = -1, state = 0;
    char again[65] = {0};
    f2b_new1(est, key, kind, number, text, &family, &state);
    OK(f2b_fit_rc(family, state, x, codes));
    (void)digest_or_refused(est, family, state, again);  /* both empty when the estimator's digest is refused */
    CHECK(strcmp(first, again) == 0, "%s: two equal fits give two digests\n  %s\n  %s", est, first, again);
    OK(mojolearn_member_free(family, state));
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

/* SCORE of a classifier equals the accuracy of its own PREDICT (Python: _Classifier.score -> the predicted codes) */
static void f2b_score_is_accuracy(const char *est, int64_t family, int64_t state, const float *x, int hits) {
    double value = -1;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32,
                             MOJOLEARN_CONFORMANCE_Y_CODES, F2B_R, 1, MOJOLEARN_DTYPE_I32, NULL, 0, 0, NULL, 0, 0, 0, 0, &value));
    CHECK(fabs(value - (double)hits / F2B_R) <= 1e-12, "%s.score %g, its own predict's accuracy %g", est, value,
          (double)hits / F2B_R);
}

/* SCORE of a regressor is R^2 of its own PREDICT (computed here in float64 from the float32 predictions) */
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
        CHECK(isfinite(pred[i]), "%s predict row %d is %g", est, i, pred[i]);
    }
    double r2 = 1.0 - ss_res / ss_tot;
    /* float32 residuals and a float32 mean: the member's program and this serial sum agree to the rounding of
       twelve float32 terms per sum (16 float32 epsilons, relative), not to float64's last bits */
    CHECK(fabs(value - r2) <= 16.0 * 1.1920929e-07 * (1.0 + fabs(r2)), "%s.score %.17g, R^2 of its own predict %.17g",
          est, value, r2);
}

/* the mean of fixture rows [lo, hi) of column j */
static double f2b_mean(const float *x, int lo, int hi, int j) {
    double s = 0;
    for (int i = lo; i < hi; i++) s += x[i * F2B_C + j];
    return s / (hi - lo);
}

/* ---- Discriminant */

static void f2b_discriminant(void) {
    const char *lda = MOJOLEARN_EST_LINEARDISCRIMINANTANALYSIS, *qda = MOJOLEARN_EST_QUADRATICDISCRIMINANTANALYSIS;
    const float *x = MOJOLEARN_CONFORMANCE_X, *cx = MOJOLEARN_CONFORMANCE_COUNTS_X;
    int64_t family = -1, state = 0, rows = 0, cols = 0;
    int32_t codes[F2B_R];
    double words[64], proba[F2B_R * F2B_K];
    char digest[65];
    {
        const char *k[2] = {"solver", "shrinkage"};
        int64_t kk[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
        double nn[2] = {0, 0};
        const char *tt[2] = {"lsqr", "auto"};
        OK(mojolearn_estimator_new_named(lda, 2, k, kk, nn, NULL, tt, NULL, &family, &state));
        CHECK(family == MOJOLEARN_FAMILY_DISCRIMINANT, "LDA family %lld", (long long)family);
        OK(f2b_fit_rc(family, state, x, 1));
        int hits = f2b_predict_codes(family, state, x, codes);
        CHECK(hits == F2B_R, "LDA(lsqr, auto) predicts %d of %d fixture codes (two groups 10 apart)", hits, F2B_R);
        f2b_score_is_accuracy(lda, family, state, x, hits);
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL,
                                 0, 0, 0, NULL, 0, 0, proba, F2B_R, F2B_K, MOJOLEARN_DTYPE_F64, 0, NULL));
        for (int i = 0; i < F2B_R; i++)
            CHECK(fabs(proba[i * F2B_K] + proba[i * F2B_K + 1] - 1.0) <= 1e-5, "LDA predict_proba row %d sums to %g", i,
                  proba[i * F2B_K] + proba[i * F2B_K + 1]);
        f2b_attr(lda, state, "means_", words, 64, &rows, &cols);
        CHECK(rows == F2B_K && cols == F2B_C, "LDA means_ %lld x %lld", (long long)rows, (long long)cols);
        for (int j = 0; j < F2B_C && rows == F2B_K; j++)
            CHECK(fabs(words[j] - f2b_mean(x, 0, F2B_R / 2, j)) <= 1e-5, "LDA means_[0][%d] %g, group mean %g", j,
                  words[j], f2b_mean(x, 0, F2B_R / 2, j));
        f2b_digest(lda, family, state, digest);
        OK(mojolearn_member_free(family, state));
        if (f2b_mode != MOJOLEARN_MODE_FAST) {
            int64_t f2 = -1, s2 = 0;
            char again[65] = {0};
            OK(mojolearn_estimator_new_named(lda, 2, k, kk, nn, NULL, tt, NULL, &f2, &s2));
            OK(f2b_fit_rc(f2, s2, x, 1));
            (void)digest_or_refused(lda, f2, s2, again);  /* lane CAPI-STATE: served or refused, as its case says */
            CHECK(strcmp(digest, again) == 0, "LDA: two equal fits give two digests");
            OK(mojolearn_member_free(f2, s2));
        }
    }
    f2b_refused_at_fit(lda, x, 1, "solver", MOJOLEARN_VALUE_TEXT, 0, "bogus", "mojolearn: invalid solver 'bogus'");

    f2b_new1(qda, "reg_param", MOJOLEARN_VALUE_FLOAT, 0.1, NULL, &family, &state);
    OK(f2b_fit_rc(family, state, cx, 1));
    int qhits = f2b_predict_codes(family, state, cx, codes);
    CHECK(qhits == F2B_R, "QDA(reg_param=0.1) predicts %d of %d counts-fixture codes (class 1 = class 0 + 3)", qhits,
          F2B_R);
    f2b_score_is_accuracy(qda, family, state, cx, qhits);
    f2b_attr(qda, state, "priors_", words, 64, &rows, &cols);
    CHECK(rows * cols == F2B_K && fabs(words[0] - 0.5) <= 1e-6 && fabs(words[1] - 0.5) <= 1e-6,
          "QDA priors_ (%lld words) %g %g, expected 0.5 0.5", (long long)(rows * cols), words[0], words[1]);
    f2b_digest(qda, family, state, digest);
    OK(mojolearn_member_free(family, state));
    f2b_same_digest(qda, "reg_param", MOJOLEARN_VALUE_FLOAT, 0.1, NULL, cx, 1, digest);
    f2b_refused_at_fit(qda, cx, 1, "shrinkage", MOJOLEARN_VALUE_FLOAT, 0.5, NULL,
                       "NotImplementedError: mojolearn: shrinkage not supported with 'svd' solver.");
}

/* ---- NaiveBayes */

static void f2b_class_count(const char *est, int64_t state) {
    double words[8];
    int64_t rows = 0, cols = 0;
    f2b_attr(est, state, "class_count_", words, 8, &rows, &cols);
    CHECK(rows * cols == F2B_K && words[0] == F2B_R / 2 && words[1] == F2B_R / 2, "%s class_count_ %g %g, expected 6 6",
          est, words[0], words[1]);
}

/* a discrete kind on the counts fixture: fit, predict (every code in range; `separated`: every code right),
 * score, class_count_, digest, and the alpha refusal */
static void f2b_discrete(const char *est, const char *key, int64_t kind, double number, int separated,
                         double bad_alpha, const char *bad_text) {
    const float *cx = MOJOLEARN_CONFORMANCE_COUNTS_X;
    int64_t family = -1, state = 0;
    int32_t codes[F2B_R];
    char digest[65];
    f2b_new1(est, key, kind, number, NULL, &family, &state);
    CHECK(family == MOJOLEARN_FAMILY_NAIVE_BAYES, "%s family %lld", est, (long long)family);
    OK(f2b_fit_rc(family, state, cx, 1));
    int hits = f2b_predict_codes(family, state, cx, codes);
    for (int i = 0; i < F2B_R; i++) CHECK(codes[i] == 0 || codes[i] == 1, "%s predicts code %d", est, codes[i]);
    if (separated) CHECK(hits == F2B_R, "%s predicts %d of %d counts-fixture codes", est, hits, F2B_R);
    f2b_score_is_accuracy(est, family, state, cx, hits);
    f2b_class_count(est, state);
    f2b_digest(est, family, state, digest);
    OK(mojolearn_member_free(family, state));
    f2b_same_digest(est, key, kind, number, NULL, cx, 1, digest);
    f2b_refused_at_fit(est, cx, 1, "alpha", MOJOLEARN_VALUE_FLOAT, bad_alpha, NULL, bad_text);
}

static void f2b_naive_bayes(void) {
    const char *gnb = MOJOLEARN_EST_GAUSSIANNB;
    const float *x = MOJOLEARN_CONFORMANCE_X;
    int64_t family = -1, state = 0, rows = 0, cols = 0, op = -1, query = -1;
    int32_t codes[F2B_R];
    double words[64], logp[F2B_R * F2B_K];
    char digest[65];
    f2b_new1(gnb, "var_smoothing", MOJOLEARN_VALUE_FLOAT, 1e-6, NULL, &family, &state);
    OK(f2b_fit_rc(family, state, x, 1));
    int hits = f2b_predict_codes(family, state, x, codes);
    CHECK(hits == F2B_R, "GaussianNB(var_smoothing=1e-6) predicts %d of %d fixture codes", hits, F2B_R);
    f2b_score_is_accuracy(gnb, family, state, x, hits);
    /* predict_log_proba: PREDICT with its query word (ABI 8: flags = query + 1) */
    OK(mojolearn_estimator_method(gnb, "predict_log_proba", 0, NULL, 0, NULL, &op, NULL, NULL, NULL, NULL, NULL,
                                  &query));
    CHECK(op == MOJOLEARN_OP_PREDICT && query >= 0, "GaussianNB.predict_log_proba op %lld query %lld", (long long)op,
          (long long)query);
    if (query >= 0) {
        OK(mojolearn_member_call(family, state, op, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, logp, F2B_R,
                                 F2B_K, MOJOLEARN_DTYPE_F64, query + 1, NULL));
        for (int i = 0; i < F2B_R; i++)
            CHECK(logp[i * F2B_K] <= 0 && logp[i * F2B_K + 1] <= 0
                      && fabs(exp(logp[i * F2B_K]) + exp(logp[i * F2B_K + 1]) - 1.0) <= 1e-4,
                  "GaussianNB predict_log_proba row %d: %g %g", i, logp[i * F2B_K], logp[i * F2B_K + 1]);
    }
    f2b_attr(gnb, state, "theta_", words, 64, &rows, &cols);
    CHECK(rows == F2B_K && cols == F2B_C, "GaussianNB theta_ %lld x %lld", (long long)rows, (long long)cols);
    for (int j = 0; j < F2B_C && rows == F2B_K; j++)
        CHECK(fabs(words[F2B_C + j] - f2b_mean(x, F2B_R / 2, F2B_R, j)) <= 1e-5, "GaussianNB theta_[1][%d] %g, mean %g",
              j, words[F2B_C + j], f2b_mean(x, F2B_R / 2, F2B_R, j));
    f2b_class_count(gnb, state);
    f2b_digest(gnb, family, state, digest);
    OK(mojolearn_member_free(family, state));
    f2b_same_digest(gnb, "var_smoothing", MOJOLEARN_VALUE_FLOAT, 1e-6, NULL, x, 1, digest);
    f2b_refused_at_fit(gnb, x, 1, "var_smoothing", MOJOLEARN_VALUE_FLOAT, -1.0, NULL,
                       "The 'var_smoothing' parameter of GaussianNB must be a float in the range [0.0, inf). Got -1.0 instead.");

    /* MultinomialNB / ComplementNB see proportions (not separated by construction); BernoulliNB at 2.5 and
     * CategoricalNB's categories split the classes exactly (class 0 words 0..2, class 1 words 3..5) */
    f2b_discrete(MOJOLEARN_EST_MULTINOMIALNB, "alpha", MOJOLEARN_VALUE_FLOAT, 0.5, 0, 0.0,
                 "NotImplementedError: mojolearn: MultinomialNB needs alpha > 0 (alpha = 0 makes log(0) terms)");
    f2b_discrete(MOJOLEARN_EST_BERNOULLINB, "binarize", MOJOLEARN_VALUE_FLOAT, 2.5, 1, 0.0,
                 "NotImplementedError: mojolearn: BernoulliNB needs alpha > 0 (alpha = 0 makes log(0) terms)");
    f2b_discrete(MOJOLEARN_EST_COMPLEMENTNB, "norm", MOJOLEARN_VALUE_BOOL, 1, 0, 0.0,
                 "NotImplementedError: mojolearn: ComplementNB needs alpha > 0 (alpha = 0 makes log(0) terms)");
    f2b_discrete(MOJOLEARN_EST_CATEGORICALNB, "alpha", MOJOLEARN_VALUE_FLOAT, 0.5, 1, 0.0,
                 "NotImplementedError: mojolearn: CategoricalNB needs alpha > 0 (alpha = 0 makes log(0) terms)");
}

/* ---- KernelSvm */

static void f2b_kernel_svm(void) {
    const char *svc = MOJOLEARN_EST_SVC, *svr = MOJOLEARN_EST_SVR;
    const float *x = MOJOLEARN_CONFORMANCE_X;
    int64_t family = -1, state = 0, rows = 0, cols = 0;
    int32_t codes[F2B_R];
    double words[64], decision[F2B_R];
    char digest[65];
    const char *k[2] = {"kernel", "C"};
    int64_t kk[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT};
    double nn[2] = {0, 10.0};
    const char *tt[2] = {"linear", NULL};
    OK(mojolearn_estimator_new_named(svc, 2, k, kk, nn, NULL, tt, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_KERNEL_SVM, "SVC family %lld", (long long)family);
    OK(f2b_fit_rc(family, state, x, 1));
    int hits = f2b_predict_codes(family, state, x, codes);
    CHECK(hits == F2B_R, "SVC(kernel='linear', C=10) predicts %d of %d fixture codes", hits, F2B_R);
    f2b_score_is_accuracy(svc, family, state, x, hits);   /* the member's own SCORE: unweighted accuracy */
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_DECISION, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             0, NULL, 0, 0, decision, F2B_R, 1, MOJOLEARN_DTYPE_F64, 0, NULL));
    for (int i = 0; i < F2B_R; i++)
        CHECK((decision[i] > 0) == (codes[i] == 1), "SVC decision_function row %d %g against code %d", i, decision[i],
              codes[i]);
    f2b_attr(svc, state, "coef_", words, 64, &rows, &cols);
    CHECK(rows == 1 && cols == F2B_C && words[0] > 0, "SVC coef_ %lld x %lld, [0] %g (class 1 is +10 in every feature)",
          (long long)rows, (long long)cols, words[0]);
    f2b_digest(svc, family, state, digest);
    OK(mojolearn_member_free(family, state));
    if (f2b_mode != MOJOLEARN_MODE_FAST) {
        int64_t f2 = -1, s2 = 0;
        char again[65] = {0};
        OK(mojolearn_estimator_new_named(svc, 2, k, kk, nn, NULL, tt, NULL, &f2, &s2));
        OK(f2b_fit_rc(f2, s2, x, 1));
        (void)digest_or_refused(svc, f2, s2, again);  /* lane CAPI-STATE: SVC's digest is refused (its case says) */
        CHECK(strcmp(digest, again) == 0, "SVC: two equal fits give two digests");
        OK(mojolearn_member_free(f2, s2));
    }
    {
        /* SVC(probability=True).predict_proba into a float64 dst: the member writes float64 (its OUTPUTS says so) and
         * the door hands the caller's dst through (lanes cfix-b SHARED FIX 1 / cfix-shared item 1; cfix-b's doubt: no
         * case reached it). Each row: K finite probabilities in [0, 1] summing to 1 */
        const char *pk[4] = {"kernel", "C", "probability", "random_state"};
        int64_t pkk[4] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT};
        double pnn[4] = {0, 10.0, 1, 0};
        int64_t pii[4] = {0, 0, 1, 0};
        const char *ptt[4] = {"linear", NULL, NULL, NULL};
        double sp[F2B_R * F2B_K];
        int64_t oc = -1, od = -1;
        OK(mojolearn_estimator_new_named(svc, 4, pk, pkk, pnn, pii, ptt, NULL, &family, &state));
        OK(f2b_fit_rc(family, state, x, 1));
        OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_PREDICT_PROBA, 0, 0, F2B_C, 0, NULL, &oc, &od));
        CHECK(oc == F2B_K && od == MOJOLEARN_DTYPE_F64, "SVC(probability=True) predict_proba outputs %lld, dtype %lld",
              (long long)oc, (long long)od);
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL,
                                 0, 0, 0, NULL, 0, 0, sp, F2B_R, F2B_K, MOJOLEARN_DTYPE_F64, 0, NULL));
        for (int i = 0; i < F2B_R; i++) {
            double sum = 0.0;
            for (int j = 0; j < F2B_K; j++) {
                double p = sp[i * F2B_K + j];
                CHECK(isfinite(p) && p >= 0.0 && p <= 1.0, "SVC predict_proba [%d][%d] %g", i, j, p);
                sum += p;
            }
            CHECK(fabs(sum - 1.0) <= 1e-9, "SVC predict_proba row %d sums to %.17g", i, sum);
        }
        OK(mojolearn_member_free(family, state));
    }
    f2b_refused_at_fit(svc, x, 1, "kernel", MOJOLEARN_VALUE_TEXT, 0, "bogus",
                       "mojolearn SVC: kernel='bogus' is not a kernel name; this implementation carries ['linear', "
                       "'minmax', 'poly', 'precomputed', 'rbf', 'sigmoid', 'tanimoto'] and refuses the others by name "
                       "(['polynomial', 'tanh'])");
    /* the C-only refusal (core/schema/kernel_svm.json c_refused: the fingerprint Gram matrix is not built on C) */
    f2b_refused_at_fit(svc, x, 1, "kernel", MOJOLEARN_VALUE_TEXT, 0, "tanimoto",
                       "NotImplementedError: mojolearn core C API: kernel='tanimoto' (fingerprint rows and their Gram "
                       "matrix) is not supported yet");

    const char *rk[2] = {"kernel", "epsilon"};
    int64_t rkk[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT};
    double rnn[2] = {0, 0.01};
    OK(mojolearn_estimator_new_named(svr, 2, rk, rkk, rnn, NULL, tt, NULL, &family, &state));
    OK(f2b_fit_rc(family, state, x, 0));
    f2b_score_is_r2(svr, family, state, x);   /* composed: R^2 of PREDICT (the member publishes no score) */
    f2b_attr(svr, state, "n_features_in_", words, 64, &rows, &cols);
    CHECK(rows * cols == 1 && words[0] == F2B_C, "SVR n_features_in_ %g", words[0]);
    f2b_digest(svr, family, state, digest);
    OK(mojolearn_member_free(family, state));
    f2b_refused_at_fit(svr, x, 0, "C", MOJOLEARN_VALUE_FLOAT, 0.0, NULL, "mojolearn SVR: C must be positive, got 0.0");
}

/* ---- KernelRidge, KernelApprox */

static void f2b_kernel_methods(void) {
    const char *krr = MOJOLEARN_EST_KERNELRIDGE, *rbf = MOJOLEARN_EST_RBFSAMPLER, *nys = MOJOLEARN_EST_NYSTROEM;
    const float *x = MOJOLEARN_CONFORMANCE_X;
    int64_t family = -1, state = 0, rows = 0, cols = 0, fit_output = -1;
    double words[64];
    char digest[65];
    {
        const char *k[2] = {"alpha", "kernel"};
        int64_t kk[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_TEXT};
        double nn[2] = {0.5, 0};
        const char *tt[2] = {NULL, "rbf"};
        OK(mojolearn_estimator_new_named(krr, 2, k, kk, nn, NULL, tt, NULL, &family, &state));
        CHECK(family == MOJOLEARN_FAMILY_KERNEL_RIDGE, "KernelRidge family %lld", (long long)family);
        OK(f2b_fit_rc(family, state, x, 0));
        f2b_score_is_r2(krr, family, state, x);   /* one target, no weights: r2_weighted is R^2 */
        f2b_attr(krr, state, "X_fit_", words, 64, &rows, &cols);
        CHECK(rows == F2B_R && cols == F2B_C, "KernelRidge X_fit_ %lld x %lld", (long long)rows, (long long)cols);
        for (int i = 0; i < F2B_R * F2B_C && rows == F2B_R; i++)
            CHECK(words[i] == (double)x[i], "KernelRidge X_fit_ word %d %g, X %g", i, words[i], (double)x[i]);
        f2b_digest(krr, family, state, digest);
        OK(mojolearn_member_free(family, state));
    }
    /* kernel is checked after X and y (fit_xy), so the fit is given valid data */
    f2b_refused_at_fit(krr, x, 0, "kernel", MOJOLEARN_VALUE_TEXT, 0, "bogus",
                       "mojolearn KernelRidge: kernel must be a supported kernel name, got bogus");

    {
        const char *k[3] = {"gamma", "n_components", "random_state"};
        int64_t kk[3] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double nn[3] = {0.5, 8, 1};
        float z[F2B_R * 8];
        OK(mojolearn_estimator_new_named(rbf, 3, k, kk, nn, NULL, NULL, NULL, &family, &state));
        CHECK(family == MOJOLEARN_FAMILY_KERNEL_APPROX, "RBFSampler family %lld", (long long)family);
        OK(mojolearn_estimator_method(rbf, "fit_transform", 0, NULL, 0, NULL, NULL, &fit_output, NULL, NULL, NULL, NULL,
                                      NULL));
        CHECK(fit_output == MOJOLEARN_OP_TRANSFORM, "RBFSampler.fit_transform fit_output %lld", (long long)fit_output);
        OK(mojolearn_member_fit(family, state, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_TRANSFORM, z, F2B_R, 8, MOJOLEARN_DTYPE_F32, 0,
                                NULL, NULL, NULL, NULL, NULL, NULL));
        for (int i = 0; i < F2B_R * 8; i++) CHECK(isfinite(z[i]), "RBFSampler fit_transform word %d %g", i, z[i]);
        f2b_attr(rbf, state, "random_offset_", words, 64, &rows, &cols);
        CHECK(rows * cols == 8, "RBFSampler random_offset_ %lld words", (long long)(rows * cols));
        for (int i = 0; i < 8 && rows * cols == 8; i++)
            CHECK(words[i] >= 0 && words[i] < 2.0 * 3.14159265358979323846 + 1e-6, "random_offset_[%d] %g", i,
                  words[i]);
        f2b_digest(rbf, family, state, digest);
        OK(mojolearn_member_free(family, state));
    }
    {
        int64_t family2 = -1, state2 = 0;
        f2b_new1(rbf, "n_components", MOJOLEARN_VALUE_INT, 0, NULL, &family2, &state2);
        REFUSED(mojolearn_member_fit(family2, state2, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                     MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
                "RBFSampler(n_components=0).fit");
        EXPECT_TEXT("mojolearn RBFSampler: n_components must be positive, got 0");
        OK(mojolearn_member_free(family2, state2));
    }
    {
        float z[F2B_R * 4];
        f2b_new1(nys, "n_components", MOJOLEARN_VALUE_INT, 4, NULL, &family, &state);
        OK(mojolearn_member_fit(family, state, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0,
                                 0, 0, NULL, 0, 0, z, F2B_R, 4, MOJOLEARN_DTYPE_F32, 0, NULL));
        for (int i = 0; i < F2B_R * 4; i++) CHECK(isfinite(z[i]), "Nystroem transform word %d %g", i, z[i]);
        f2b_digest(nys, family, state, digest);
        OK(mojolearn_member_free(family, state));
        int64_t family2 = -1, state2 = 0;
        f2b_new1(nys, "kernel", MOJOLEARN_VALUE_TEXT, 0, "precomputed", &family2, &state2);
        REFUSED(mojolearn_member_fit(family2, state2, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                     MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
                "Nystroem(kernel='precomputed').fit");
        EXPECT_TEXT("mojolearn Nystroem: kernel='precomputed' is refused by name; the lane forms the kernel matrix on "
                    "the device and takes no matrix from the caller (kernel_methods/NOT_IMPLEMENTED.tsv)");
        OK(mojolearn_member_free(family2, state2));
    }
}

/* ---- Gp */

static void f2b_gp(void) {
    const char *gpr = MOJOLEARN_EST_GAUSSIANPROCESSREGRESSOR, *gpc = MOJOLEARN_EST_GAUSSIANPROCESSCLASSIFIER;
    const float *x = MOJOLEARN_CONFORMANCE_X;
    int64_t family = -1, state = 0, rows = 0, cols = 0;
    int32_t codes[F2B_R];
    float std[F2B_R];
    double words[64], proba[F2B_R * F2B_K];
    char digest[65];
    /* alpha given explicitly as the pinned 2**-20 (core/schema/gp.json's default): NUMERIC_IDENTICAL refuses every
     * other nonzero ridge (DEVIATION 1751, Python's fit the same; lane cfix-b: this case gave 0.01, which an
     * identical library refuses, so nothing after it ran); the refusal of 0.01 is its own case below */
    f2b_new1(gpr, "alpha", MOJOLEARN_VALUE_FLOAT, 9.5367431640625e-07, NULL, &family, &state);
    CHECK(family == MOJOLEARN_FAMILY_GP, "GaussianProcessRegressor family %lld", (long long)family);
    OK(f2b_fit_rc(family, state, x, 0));
    f2b_score_is_r2(gpr, family, state, x);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_STD, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             0, NULL, 0, 0, std, F2B_R, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    for (int i = 0; i < F2B_R; i++) CHECK(isfinite(std[i]) && std[i] >= 0, "GPR predict_std row %d %g", i, std[i]);
    /* info_: the Cholesky status, 0 for a factored kernel matrix (fam1-b-RESULT.md GPR smoke case) */
    f2b_attr(gpr, state, "info_", words, 64, &rows, &cols);
    CHECK(rows * cols == 1 && words[0] == 0, "GPR info_ %g", words[0]);
    f2b_digest(gpr, family, state, digest);
    OK(mojolearn_member_free(family, state));
    f2b_same_digest(gpr, "alpha", MOJOLEARN_VALUE_FLOAT, 9.5367431640625e-07, NULL, x, 0, digest);
    if (f2b_mode != MOJOLEARN_MODE_FAST) {
        /* an unpinned ridge is refused at fit by an identical library (gpr_fit_host, DEVIATION 1751) */
        f2b_new1(gpr, "alpha", MOJOLEARN_VALUE_FLOAT, 0.01, NULL, &family, &state);
        REFUSED(f2b_fit_rc(family, state, x, 0), "GaussianProcessRegressor(alpha=0.01).fit, identical");
        CHECK(strstr(last_error(), "NUMERIC_IDENTICAL refuses the unpinned alpha 0x3c23d70a") != NULL,
              "GPR alpha=0.01 refusal text: %s", last_error());
        OK(mojolearn_member_free(family, state));
    }
    f2b_refused_at_fit(gpr, x, 0, "optimizer", MOJOLEARN_VALUE_TEXT, 0, "bogus",
                       "mojolearn GaussianProcessRegressor: optimizer='bogus' is not one of None and 'fmin_l_bfgs_b'");

    /* normalize_y=True: the member's scaler route (route second / third; its direct word is the scaler entry's own
     * SCALER_OP_DIRECT answer, gaussian_process/gp_member.mojo `_fit`), the one path the C route adds to Gp */
    f2b_new1(gpr, "normalize_y", MOJOLEARN_VALUE_BOOL, 1, NULL, &family, &state);
    OK(f2b_fit_rc(family, state, x, 0));
    f2b_score_is_r2("GaussianProcessRegressor(normalize_y=True)", family, state, x);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_STD, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             0, NULL, 0, 0, std, F2B_R, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    for (int i = 0; i < F2B_R; i++)
        CHECK(isfinite(std[i]) && std[i] >= 0, "GPR(normalize_y=True) predict_std row %d %g", i, std[i]);
    f2b_digest("GaussianProcessRegressor", family, state, digest);  /* est is the NAME (its conformance case) */
    OK(mojolearn_member_free(family, state));
    f2b_same_digest(gpr, "normalize_y", MOJOLEARN_VALUE_BOOL, 1, NULL, x, 0, digest);

    f2b_new1(gpc, "max_iter_predict", MOJOLEARN_VALUE_INT, 50, NULL, &family, &state);
    OK(f2b_fit_rc(family, state, x, 1));
    int hits = f2b_predict_codes(family, state, x, codes);
    CHECK(hits == F2B_R, "GaussianProcessClassifier predicts %d of %d fixture codes", hits, F2B_R);
    f2b_score_is_accuracy(gpc, family, state, x, hits);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, NULL, 0,
                             0, 0, NULL, 0, 0, proba, F2B_R, F2B_K, MOJOLEARN_DTYPE_F64, 0, NULL));
    for (int i = 0; i < F2B_R; i++)
        CHECK(fabs(proba[i * F2B_K] + proba[i * F2B_K + 1] - 1.0) <= 1e-5, "GPC predict_proba row %d sums to %g", i,
              proba[i * F2B_K] + proba[i * F2B_K + 1]);
    f2b_attr(gpc, state, "n_classes_", words, 64, &rows, &cols);
    CHECK(rows * cols == 1 && words[0] == F2B_K, "GPC n_classes_ %g", words[0]);
    f2b_digest(gpc, family, state, digest);
    OK(mojolearn_member_free(family, state));
    f2b_same_digest(gpc, "max_iter_predict", MOJOLEARN_VALUE_INT, 50, NULL, x, 1, digest);
    f2b_refused_at_fit(gpc, x, 1, "multi_class", MOJOLEARN_VALUE_TEXT, 0, "one_vs_one",
                       "NotImplementedError: mojolearn GaussianProcessClassifier: multi_class='one_vs_one' is refused "
                       "BY NAME; it is not implemented (and the reference gives it no predict_proba). 'one_vs_rest' "
                       "runs (DEVIATION 2833)");
}

static void smoke_fam2b(void) {
    int64_t device = -1, vendor = -1;
    OK(mojolearn_core_column(&device, &vendor, &f2b_mode));
    f2b_discriminant();
    f2b_naive_bayes();
    f2b_kernel_svm();
    f2b_kernel_methods();
    f2b_gp();
    printf("capi_smoke: fam2b cases done (column device %lld vendor %lld mode %lld)\n", (long long)device,
           (long long)vendor, (long long)f2b_mode);
}

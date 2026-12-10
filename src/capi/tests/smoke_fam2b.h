/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_fam2b.h: THE KERNEL AND PROBABILISTIC FAMILIES FROM PLAIN C (lane fam2-b, family wave pass 2, 2026-12-06).
 * Included by capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and the
 * generated conformance.h (the fixtures), and run from main() as smoke_fam2b().
 *
 * Lane csmoke2-a (2026-12-09): every check the member case form expresses moved to member_cases_csmoke_a.json
 * (fam2b_*; C recoverable at 830ccb6d3b). Lane conv-a (2026-12-09): the checks that waited on version 2 moved to
 * member_cases_conv_a.json (fam2b_*: score = the accuracy / R^2 of the state's own predict, GaussianNB's
 * exp(predict_log_proba) rows summing to 1, SVC's decision sign by row and coef_[0] > 0; C recoverable at 5962180d95).
 * What stays here: C interface entries: each class's family code (the new entry's out-parameter),
 * mojolearn_member_outputs' width and dtype for SVC(probability=True).predict_proba (the dst sizing entry),
 * RBFSampler.fit_transform's fit_output word in the method table (a schema description entry).
 */

enum { F2B_R = MOJOLEARN_CONFORMANCE_ROWS, F2B_C = MOJOLEARN_CONFORMANCE_COLS, F2B_K = MOJOLEARN_CONFORMANCE_CLASSES };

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

/* KEPT (dst sizing entry): SVC(probability=True)'s predict_proba width and dtype */
static void f2b_svc_proba_outputs(void) {
    const float *x = MOJOLEARN_CONFORMANCE_X;
    int64_t family = -1, state = 0;
    const char *pk[4] = {"kernel", "C", "probability", "random_state"};
    int64_t pkk[4] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT};
    double pnn[4] = {0, 10.0, 1, 0};
    int64_t pii[4] = {0, 0, 1, 0};
    const char *ptt[4] = {"linear", NULL, NULL, NULL};
    int64_t oc = -1, od = -1;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_SVC, 4, pk, pkk, pnn, pii, ptt, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, x, F2B_R, F2B_C, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y_CODES, F2B_R, 1,
                            MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, F2B_K, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                            NULL, NULL, NULL, NULL));
    OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_PREDICT_PROBA, 0, 0, F2B_C, 0, NULL, &oc, &od));
    CHECK(oc == F2B_K && od == MOJOLEARN_DTYPE_F64, "SVC(probability=True) predict_proba outputs %lld, dtype %lld",
          (long long)oc, (long long)od);
    OK(mojolearn_member_free(family, state));
}

static void smoke_fam2b(void) {
    int64_t device = -1, vendor = -1, mode = -1;
    OK(mojolearn_core_column(&device, &vendor, &mode));
    f2b_families();
    f2b_svc_proba_outputs();
    printf("capi_smoke: fam2b cases done (column device %lld vendor %lld mode %lld)\n", (long long)device,
           (long long)vendor, (long long)mode);
}

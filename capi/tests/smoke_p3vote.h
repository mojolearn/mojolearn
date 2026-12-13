/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3vote.h: lane E1a META-VOTE (pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 3, 7.1), part
 * "p3vote", included by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Every
 * meta-estimator is made from its nested estimators' STATE HANDLES (mojolearn_estimator_new_with_handles), which are
 * freed before the fit (the meta-estimator holds clones: scikit-learn clones at fit). Expectations come from the
 * definitions of the estimators and from the Python source's words (file:line beside each), never from this library:
 *
 *   vote        VotingClassifier (hard) over LogisticRegression and GaussianNB, which each separate the two groups,
 *               predicts the groups (the majority of two agreeing votes), scores 1.0, n_classes_ 2, n_features_in_ 3;
 *               predict_proba under voting='hard' refused (bindings/trees_public_meta_door.mojo:2229); a soft vote with
 *               weights: probability rows sum to 1 and their argmax is the group, two fits give the same bytes
 *   refusals    the meta door's words at FIT, in its order (bindings/trees_meta_validate_unpack.mojo): voting :90,
 *               verbose :57 (xtrees/trees_forest_run.mojo:142), n_jobs == 0 (bindings/native_unit_threads_unpack.mojo:67),
 *               repeated names :132, every entry 'drop' :141, weights of the wrong count :159 (after the nested fits);
 *               a regressor inside a VotingClassifier: refused in the C words of the fallback list (spec 3.2 item 4)
 *   regressor   VotingRegressor over LinearRegression and Ridge predicts the mean of the two members' own predictions
 *               (scikit-learn's VotingRegressor: np.average of the members' predict); its score is the R^2 of its
 *               predict rounded to float32 (the Python door's `_regressor_score`), twice the same bytes
 *               (lane p3-e0b) estimators_ as states the caller owns, each predicting what the vote's transform holds
 *               for it (a hard vote's transform: each member's predicted label); VotingRegressor's transform: each
 *               member's own prediction
 *   stack       StackingClassifier (cv=2) predicts the groups; a VotingClassifier STATE nested in a StackingClassifier
 *               (a nested META, its handle freed before the fit) too; cv=1 refused (:78); (lane p3-e0b) explicit folds
 *               given with mojolearn_estimator_folds are fitted on (a row outside the fit refused), transform feeds
 *               final_estimator_ to the stack's own predict; StackingRegressor's score equals the R^2 of its own
 *               predict (score's definition)
 *   ovr         OneVsRestClassifier(LogisticRegression) on three separated groups predicts them, probability rows sum to
 *               1 (bindings/mojolearn/_trees_one_vs_rest.py: normalized per row for more than two classes); the
 *               estimator is required (the reader's missing-argument words)
 *   calibrated  CalibratedClassifierCV(GaussianNB, cv=2) and the default (LinearSVC) predict the groups, rows sum to 1;
 *               method :180, ensemble :184, cv='prefit' (a str: :76) refused in the door's words
 *   multi       MultiOutputRegressor(LinearRegression) predicts, per output, what LinearRegression fitted on that
 *               column predicts (scikit-learn's MultiOutputRegressor: one clone per column); its score is the uniform
 *               R^2 of its predict; (lane p3-e0b) MultiOutputClassifier over two labeled outputs lists each output's
 *               sorted classes and answers predict_proba; (audit-p3-e0b) its predict and score of two outputs are
 *               decoded and scored with its own labels (SHARED NEED F, applied in the second wiring pass)
 *   splitter    (lane p3-e0b) KFold as CalibratedClassifierCV's cv: fitted and predicting the groups, again after the
 *               splitter's handle is freed; calibrated_classifiers_ one base per fold
 *
 * One part, serial by nature (its cases share one library load and a few small fits).
 */
#ifndef MOJOLEARN_SMOKE_P3VOTE_H
#define MOJOLEARN_SMOKE_P3VOTE_H

#include <math.h>
#include <string.h>

#ifdef MOJOLEARN_EST_VOTINGCLASSIFIER

enum { PV_N = 8, PV_D = 3, PV3_N = 12, PV3_D = 2, PVR_N = 8, PVR_D = 2 };

/* two groups of 4 (x0 near 0, x0 near 10), distinct rows */
static const float PV_X[PV_N * PV_D] = {
    0.0f, 1.0f, 2.0f,   0.5f, 1.5f, 2.5f,   1.0f, 0.0f, 1.0f,   0.25f, 2.0f, 0.5f,
    10.0f, 11.0f, 12.0f, 10.5f, 11.5f, 12.5f, 11.0f, 10.0f, 11.0f, 10.25f, 12.0f, 10.5f,
};
static const int32_t PV_Y[PV_N] = {0, 0, 0, 0, 1, 1, 1, 1};

/* three groups of 4: near (0, 0), (10, 0), (0, 10) */
static const float PV3_X[PV3_N * PV3_D] = {
    0.0f, 0.0f,  0.5f, 0.25f,  0.25f, 0.5f,  1.0f, 1.0f,
    10.0f, 0.0f, 10.5f, 0.25f, 10.25f, 0.5f, 11.0f, 1.0f,
    0.0f, 10.0f, 0.5f, 10.25f, 0.25f, 10.5f, 1.0f, 11.0f,
};
static const int32_t PV3_Y[PV3_N] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2};

/* a regression on 8 rows: y0 = 1 + 2 x0 - x1, y1 = x0 + x1 (row-major, two outputs) */
static const float PVR_X[PVR_N * PVR_D] = {0, 0, 1, 0, 0, 1, 1, 1, 2, 1, 1, 2, 2, 2, 3, 1};
static void pvr_targets(float *y0, float *y01) {
    for (int i = 0; i < PVR_N; i++) {
        float a = PVR_X[i * PVR_D], b = PVR_X[i * PVR_D + 1];
        if (y0) y0[i] = 1.0f + 2.0f * a - b;
        if (y01) {
            y01[i * 2] = 1.0f + 2.0f * a - b;
            y01[i * 2 + 1] = a + b;
        }
    }
}

/* the named values of one construction (mojolearn_estimator_new_with_handles' arrays) */
typedef struct {
    int64_t n;
    const char *keys[8];
    int64_t kinds[8];
    double numbers[8];
    int64_t integers[8];
    const char *texts[8];
    const double *tuples[8];
    const int64_t *handles[8];
} pv_args;

static void pv_init(pv_args *a) { memset(a, 0, sizeof *a); }

static void pv_put(pv_args *a, const char *key, int64_t kind, double number, int64_t integer, const char *text,
                   const double *tuple, const int64_t *handles) {
    int64_t i = a->n++;
    a->keys[i] = key;
    a->kinds[i] = kind;
    a->numbers[i] = number;
    a->integers[i] = integer;
    a->texts[i] = text;
    a->tuples[i] = tuple;
    a->handles[i] = handles;
}

/* an ESTIMATOR_LIST of n handles named by `names` ("a\x1fb") */
static void pv_list(pv_args *a, const char *key, int64_t n, const int64_t *list, const char *names) {
    pv_put(a, key, MOJOLEARN_VALUE_ESTIMATOR_LIST, 0.0, n, names, NULL, list);
}
static void pv_est(pv_args *a, const char *key, int64_t handle) {
    pv_put(a, key, MOJOLEARN_VALUE_ESTIMATOR, 0.0, handle, NULL, NULL, NULL);
}
static void pv_int(pv_args *a, const char *key, int64_t v) {
    pv_put(a, key, MOJOLEARN_VALUE_INT, (double)v, v, NULL, NULL, NULL);
}
static void pv_bool(pv_args *a, const char *key, int v) {
    pv_put(a, key, MOJOLEARN_VALUE_BOOL, v ? 1.0 : 0.0, v ? 1 : 0, NULL, NULL, NULL);
}
static void pv_text(pv_args *a, const char *key, const char *v) {
    pv_put(a, key, MOJOLEARN_VALUE_TEXT, 0.0, 0, v, NULL, NULL);
}
static void pv_tuple(pv_args *a, const char *key, int64_t n, const double *v) {
    pv_put(a, key, MOJOLEARN_VALUE_NUMBERS, 0.0, n, NULL, v, NULL);
}

static int64_t pv_new(const char *est, const pv_args *a, int64_t *family, int64_t *state) {
    return mojolearn_estimator_new_with_handles(est, a->n, a->keys, a->kinds, a->numbers, a->integers, a->texts,
                                                a->tuples, a->handles, family, state);
}

/* a leaf by name with its defaults; the state (its family in *family) */
static int64_t pv_leaf(const char *est, int64_t *family) {
    int64_t state = 0;
    OK(mojolearn_estimator_new_named(est, 0, NULL, NULL, NULL, NULL, NULL, NULL, family, &state));
    return state;
}

static int64_t pv_fit_codes(int64_t f, int64_t s, const float *x, int64_t n, int64_t d, const int32_t *y, int64_t k) {
    return mojolearn_member_fit(f, s, x, n, d, MOJOLEARN_DTYPE_F32, y, n, 1, MOJOLEARN_DTYPE_I32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, k, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

static int64_t pv_fit_targets(int64_t f, int64_t s, const float *x, int64_t n, int64_t d, const float *y,
                              int64_t t) {
    return mojolearn_member_fit(f, s, x, n, d, MOJOLEARN_DTYPE_F32, y, n, t, MOJOLEARN_DTYPE_F32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

static int64_t pv_call(int64_t f, int64_t s, int64_t op, const float *x, int64_t n, int64_t d, void *dst,
                       int64_t cols, int64_t dtype) {
    return mojolearn_member_call(f, s, op, x, n, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, dst, n, cols,
                                 dtype, 0, NULL);
}

static void pv_rows_sum_one(const double *p, int64_t n, int64_t k, const char *what) {
    for (int64_t i = 0; i < n; i++) {
        double s = 0.0;
        for (int64_t c = 0; c < k; c++) s += p[i * k + c];
        /* the probabilities are float32 values read as double (1/3 + 2/3 in float32 is 1 + 2^-25): four float32
         * ulps of 1, as the soft-vote and score sums of this file's other checks */
        CHECK(fabs(s - 1.0) <= 4.0 * 1.1920928955078125e-07, "%s: probability row %lld sums to %.17g", what,
              (long long)i, s);
    }
}

static void pv_argmax_is(const double *p, int64_t n, int64_t k, const int32_t *want, const char *what) {
    for (int64_t i = 0; i < n; i++) {
        int64_t best = 0;
        for (int64_t c = 1; c < k; c++)
            if (p[i * k + c] > p[i * k + best]) best = c;
        CHECK(best == want[i], "%s: row %lld argmax %lld, expected %d", what, (long long)i, (long long)best, want[i]);
    }
}

/* lane p3-e0b: a meta-estimator's handle-valued RESULT attribute (core/meta_admit_result.mojo): its `n` state handles
 * and families (the caller owns the states); the count in the field, refused when more than `cap` */
static int64_t pv_handles(int64_t state, const char *attr, int64_t *handles, int64_t *families, int64_t cap) {
    int64_t result = 0, rows = 0, cols = 0, dtype = 0;
    OK(mojolearn_estimator_result(state, attr, &result));
    OK(mojolearn_result_get(result, attr, handles, cap * (int64_t)sizeof(int64_t), MOJOLEARN_DTYPE_I64, &rows, &cols,
                            &dtype));
    OK(mojolearn_result_get(result, "family", families, cap * (int64_t)sizeof(int64_t), MOJOLEARN_DTYPE_I64, &rows,
                            &cols, &dtype));
    mojolearn_result_free(result);
    return rows;
}

/* a VotingClassifier over a fresh LogisticRegression and GaussianNB (their handles freed once it is made) */
static int64_t pv_vote_lr_nb(const char *voting, const double *weights, int64_t n_weights, int64_t *family) {
    int64_t f1 = -1, f2 = -1;
    int64_t lr = pv_leaf(MOJOLEARN_EST_LOGISTICREGRESSION, &f1);
    int64_t nb = pv_leaf(MOJOLEARN_EST_GAUSSIANNB, &f2);
    int64_t list[2] = {lr, nb};
    pv_args a;
    pv_init(&a);
    pv_list(&a, "estimators", 2, list, "lr\x1fnb");
    if (voting) pv_text(&a, "voting", voting);
    if (weights) pv_tuple(&a, "weights", n_weights, weights);
    int64_t state = 0;
    OK(pv_new(MOJOLEARN_EST_VOTINGCLASSIFIER, &a, family, &state));
    OK(mojolearn_member_free(f1, lr));
    OK(mojolearn_member_free(f2, nb));
    return state;
}

static void pv_vote_case(void) {
    int64_t family = -1;
    int64_t state = pv_vote_lr_nb(NULL, NULL, 0, &family);
    CHECK(family == MOJOLEARN_FAMILY_ENSEMBLE, "VotingClassifier family %lld", (long long)family);
    OK(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2));
    int32_t pred[PV_N];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PV_X, PV_N, PV_D, pred, 1, MOJOLEARN_DTYPE_I32));
    for (int i = 0; i < PV_N; i++) CHECK(pred[i] == PV_Y[i], "hard vote row %d: %d, expected %d", i, pred[i], PV_Y[i]);
    double score = -1.0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, PV_X, PV_N, PV_D, MOJOLEARN_DTYPE_F32, PV_Y, PV_N, 1,
                             MOJOLEARN_DTYPE_I32, NULL, 0, 0, NULL, 0, 0, 0, 0, &score));
    CHECK(score == 1.0, "hard vote score %.17g (every row predicted)", score);
    CHECK(attr_i64(MOJOLEARN_EST_VOTINGCLASSIFIER, state, "n_classes_") == 2, "VotingClassifier n_classes_");
    CHECK(attr_i64(MOJOLEARN_EST_VOTINGCLASSIFIER, state, "n_features_in_") == PV_D, "VotingClassifier n_features_in_");
    double proba[PV_N * 2];
    REFUSED(pv_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, PV_X, PV_N, PV_D, proba, 2, MOJOLEARN_DTYPE_F64),
            "predict_proba of a hard vote");
    EXPECT_TEXT("AttributeError: predict_proba is not available when voting='hard'");
    /* lane p3-e0b: estimators_ (scikit-learn: the fitted clones, fitted on the encoded y) as states the caller owns,
     * and transform of a hard vote (VotingClassifier.transform: each member's predicted label, here its code) */
    int64_t clones[2], clone_families[2];
    CHECK(pv_handles(state, "estimators_", clones, clone_families, 2) == 2, "VotingClassifier estimators_ count");
    double t[PV_N * 2];
    OK(pv_call(family, state, MOJOLEARN_OP_TRANSFORM, PV_X, PV_N, PV_D, t, 2, MOJOLEARN_DTYPE_F64));
    OK(mojolearn_member_free(family, state));  /* the clones are independent of the meta-estimator */
    for (int j = 0; j < 2; j++) {
        int64_t own[PV_N];
        OK(pv_call(clone_families[j], clones[j], MOJOLEARN_OP_PREDICT, PV_X, PV_N, PV_D, own, 1, MOJOLEARN_DTYPE_I64));
        for (int i = 0; i < PV_N; i++)
            CHECK(t[i * 2 + j] == (double)own[i], "hard vote transform member %d row %d: %g, its clone predicts %lld", j,
                  i, t[i * 2 + j], (long long)own[i]);
        OK(mojolearn_member_free(clone_families[j], clones[j]));
    }

    /* soft, weighted: the weighted average of probability rows is a probability row; two fits, the same bytes */
    const double w[2] = {2.0, 1.0};
    double p1[PV_N * 2], p2[PV_N * 2];
    for (int run = 0; run < 2; run++) {
        state = pv_vote_lr_nb("soft", w, 2, &family);
        OK(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2));
        OK(pv_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, PV_X, PV_N, PV_D, run ? p2 : p1, 2,
                   MOJOLEARN_DTYPE_F64));
        OK(mojolearn_member_free(family, state));
    }
    /* lane sfix-meta: the members' probabilities are float32 rows (LogisticRegression's and GaussianNB's predict_proba),
     * each summing to one only within float32 rounding, so their weighted average does too (scikit-learn's
     * np.average of the members' rows; the run answered sums within 2e-8 of one): four float32 ulps, not 1e-9 */
    for (int64_t i = 0; i < PV_N; i++) {
        double s = p1[i * 2] + p1[i * 2 + 1];
        CHECK(fabs(s - 1.0) <= 4.0 * 1.1920928955078125e-07, "soft vote: probability row %lld sums to %.17g",
              (long long)i, s);
    }
    pv_argmax_is(p1, PV_N, 2, PV_Y, "soft vote");
    CHECK(memcmp(p1, p2, sizeof p1) == 0, "soft vote: two fits of the same data give different probabilities");
}

/* one VotingClassifier made with `extra` named values beside its two members; its fit is refused with `want` */
static void pv_vote_refused_at_fit(const char *key, int64_t kind, double number, int64_t integer, const char *text,
                                   const double *tuple, const char *want, const char *what) {
    int64_t f1 = -1, f2 = -1, family = -1, state = 0;
    int64_t lr = pv_leaf(MOJOLEARN_EST_LOGISTICREGRESSION, &f1);
    int64_t nb = pv_leaf(MOJOLEARN_EST_GAUSSIANNB, &f2);
    int64_t list[2] = {lr, nb};
    pv_args a;
    pv_init(&a);
    pv_list(&a, "estimators", 2, list, "lr\x1fnb");
    pv_put(&a, key, kind, number, integer, text, tuple, NULL);
    /* the constructor takes every value: the door checks them when it fits (scikit-learn's convention) */
    OK(pv_new(MOJOLEARN_EST_VOTINGCLASSIFIER, &a, &family, &state));
    REFUSED(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2), what);
    EXPECT_TEXT(want);
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(f1, lr));
    OK(mojolearn_member_free(f2, nb));
}

static void pv_vote_refusals_case(void) {
    /* bindings/trees_meta_validate_unpack.mojo:90 */
    pv_vote_refused_at_fit("voting", MOJOLEARN_VALUE_TEXT, 0.0, 0, "bogus", NULL, "voting must be 'hard' or 'soft'",
                           "voting='bogus'");
    /* :57 -> xtrees/trees_forest_run.mojo:142 `trees_refuse` */
    pv_vote_refused_at_fit("verbose", MOJOLEARN_VALUE_BOOL, 1.0, 1, NULL, NULL,
                           "NotImplementedError: verbose is not implemented: nothing logs per member. Refused by name "
                           "rather than accepted and ignored.", "verbose=True");
    /* bindings/native_unit_threads_unpack.mojo:67 */
    pv_vote_refused_at_fit("n_jobs", MOJOLEARN_VALUE_INT, 0.0, 0, NULL, NULL,
                           "ValueError: n_jobs == 0 in Parallel has no meaning", "n_jobs=0");
    /* :159, after the nested fits */
    const double three[3] = {1.0, 1.0, 1.0};
    pv_vote_refused_at_fit("weights", MOJOLEARN_VALUE_NUMBERS, 0.0, 3, NULL, three,
                           "weights has 3 entries, there are 2 estimators", "three weights for two members");

    /* the list: repeated names (:132), every entry 'drop' (:141) */
    int64_t f1 = -1, family = -1, state = 0;
    int64_t lr = pv_leaf(MOJOLEARN_EST_LOGISTICREGRESSION, &f1);
    int64_t twice[2] = {lr, lr};
    pv_args a;
    pv_init(&a);
    pv_list(&a, "estimators", 2, twice, "a\x1f" "a");
    OK(pv_new(MOJOLEARN_EST_VOTINGCLASSIFIER, &a, &family, &state));
    REFUSED(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2), "repeated names");
    EXPECT_TEXT("estimator names must be unique");
    OK(mojolearn_member_free(family, state));
    int64_t drops[2] = {-1, -1};
    pv_init(&a);
    pv_list(&a, "estimators", 2, drops, "a\x1f" "b");
    OK(pv_new(MOJOLEARN_EST_VOTINGCLASSIFIER, &a, &family, &state));
    REFUSED(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2), "every entry 'drop'");
    EXPECT_TEXT("all estimators are 'drop'");
    OK(mojolearn_member_free(family, state));

    /* the fallback list, item 1: a regressor in a VotingClassifier (the Python package's own door path) */
    int64_t f2 = -1;
    int64_t reg = pv_leaf(MOJOLEARN_EST_LINEARREGRESSION, &f2);
    int64_t mixed[2] = {lr, reg};
    pv_init(&a);
    pv_list(&a, "estimators", 2, mixed, "lr\x1freg");
    OK(pv_new(MOJOLEARN_EST_VOTINGCLASSIFIER, &a, &family, &state));
    REFUSED(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2), "a regressor in a VotingClassifier");
    CHECK(strstr(last_error(), "does not serve its nested LinearRegression") != NULL, "fallback words: %s",
          last_error());
    OK(mojolearn_member_free(family, state));
    /* a freed handle in the list is refused at construction (core/meta_admit.mojo, the state table's words) */
    OK(mojolearn_member_free(f2, reg));
    REFUSED(pv_new(MOJOLEARN_EST_VOTINGCLASSIFIER, &a, &family, &state), "a freed nested handle");
    OK(mojolearn_member_free(f1, lr));
}

static void pv_regressor_case(void) {
    float y[PVR_N];
    pvr_targets(y, NULL);
    /* the members on their own: LinearRegression and Ridge with their defaults */
    int64_t f1 = -1, f2 = -1;
    int64_t lr = pv_leaf(MOJOLEARN_EST_LINEARREGRESSION, &f1);
    int64_t ridge = pv_leaf(MOJOLEARN_EST_RIDGE, &f2);
    int64_t list[2] = {lr, ridge};
    pv_args a;
    pv_init(&a);
    pv_list(&a, "estimators", 2, list, "lr\x1fridge");
    int64_t family = -1, state = 0;
    OK(pv_new(MOJOLEARN_EST_VOTINGREGRESSOR, &a, &family, &state));
    OK(pv_fit_targets(f1, lr, PVR_X, PVR_N, PVR_D, y, 1));
    OK(pv_fit_targets(f2, ridge, PVR_X, PVR_N, PVR_D, y, 1));
    float p1[PVR_N], p2[PVR_N];
    OK(pv_call(f1, lr, MOJOLEARN_OP_PREDICT, PVR_X, PVR_N, PVR_D, p1, 1, MOJOLEARN_DTYPE_F32));
    OK(pv_call(f2, ridge, MOJOLEARN_OP_PREDICT, PVR_X, PVR_N, PVR_D, p2, 1, MOJOLEARN_DTYPE_F32));
    OK(mojolearn_member_free(f1, lr));
    OK(mojolearn_member_free(f2, ridge));
    OK(pv_fit_targets(family, state, PVR_X, PVR_N, PVR_D, y, 1));
    double vote[PVR_N];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PVR_X, PVR_N, PVR_D, vote, 1, MOJOLEARN_DTYPE_F64));
    for (int i = 0; i < PVR_N; i++) {
        double mean = ((double)p1[i] + (double)p2[i]) / 2.0;
        CHECK(fabs(vote[i] - mean) <= 1e-9 * (1.0 + fabs(mean)), "VotingRegressor row %d: %.17g, the members' mean "
              "%.17g", i, vote[i], mean);
    }
    /* lane p3-e0b: transform (VotingRegressor.transform: each member's prediction side by side, the door's float32
     * block): the members fitted on their own above give the same predictions */
    double t[PVR_N * 2];
    OK(pv_call(family, state, MOJOLEARN_OP_TRANSFORM, PVR_X, PVR_N, PVR_D, t, 2, MOJOLEARN_DTYPE_F64));
    for (int i = 0; i < PVR_N; i++) {
        CHECK(fabs(t[i * 2] - (double)p1[i]) <= 1e-6 * (1.0 + fabs((double)p1[i])), "VotingRegressor transform row %d "
              "member 0: %.9g, LinearRegression %.9g", i, t[i * 2], (double)p1[i]);
        CHECK(fabs(t[i * 2 + 1] - (double)p2[i]) <= 1e-6 * (1.0 + fabs((double)p2[i])), "VotingRegressor transform row "
              "%d member 1: %.9g, Ridge %.9g", i, t[i * 2 + 1], (double)p2[i]);
    }
    /* score (audit-p3-e1a: served): RegressorMixin.score = r2_score(y, predict(X)), the Python door's R^2 of the vote
     * rounded to float32 (bindings/trees_public_meta_door.mojo `_regressor_score`: `admit_f32` of the prediction); the
     * float32 R^2 program, so a float32-sized tolerance (needs RESULT audit-p3-e1a SHARED NEED 2: the member writes
     * predict only as float64) */
    double ymean = 0.0, ss_tot = 0.0, ss_res = 0.0;
    for (int i = 0; i < PVR_N; i++) ymean += y[i];
    ymean /= PVR_N;
    for (int i = 0; i < PVR_N; i++) {
        double v = (double)(float)vote[i];
        ss_tot += ((double)y[i] - ymean) * ((double)y[i] - ymean);
        ss_res += ((double)y[i] - v) * ((double)y[i] - v);
    }
    double score = -2.0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, PVR_X, PVR_N, PVR_D, MOJOLEARN_DTYPE_F32, y, PVR_N, 1,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL, 0, 0, 0, 0, &score));
    CHECK(fabs(score - (1.0 - ss_res / ss_tot)) < 1e-5, "VotingRegressor score %.17g, R^2 of its predict %.17g", score,
          1.0 - ss_res / ss_tot);
    /* the same call twice: the same bytes */
    double again = -3.0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, PVR_X, PVR_N, PVR_D, MOJOLEARN_DTYPE_F32, y, PVR_N, 1,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL, 0, 0, 0, 0, &again));
    CHECK(memcmp(&score, &again, sizeof score) == 0, "VotingRegressor score twice: %.17g then %.17g", score, again);
    OK(mojolearn_member_free(family, state));
}

static void pv_stack_case(void) {
    int64_t f1 = -1, f2 = -1, family = -1, state = 0;
    int64_t lr = pv_leaf(MOJOLEARN_EST_LOGISTICREGRESSION, &f1);
    int64_t nb = pv_leaf(MOJOLEARN_EST_GAUSSIANNB, &f2);
    int64_t list[2] = {lr, nb};
    pv_args a;
    pv_init(&a);
    pv_list(&a, "estimators", 2, list, "lr\x1fnb");
    pv_int(&a, "cv", 2);
    OK(pv_new(MOJOLEARN_EST_STACKINGCLASSIFIER, &a, &family, &state));
    OK(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2));
    int64_t pred[PV_N];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PV_X, PV_N, PV_D, pred, 1, MOJOLEARN_DTYPE_I64));
    for (int i = 0; i < PV_N; i++)
        CHECK(pred[i] == PV_Y[i], "stack row %d: %lld, expected %d", i, (long long)pred[i], PV_Y[i]);
    double proba[PV_N * 2];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, PV_X, PV_N, PV_D, proba, 2, MOJOLEARN_DTYPE_F64));
    pv_rows_sum_one(proba, PV_N, 2, "stack");
    /* lane p3-e0b: transform is the meta features the final estimator reads (StackingClassifier.transform; two
     * classes: one predict_proba column per member, scikit-learn's `_concatenate_predictions`), so the final
     * estimator's own predict on them (final_estimator_, a state the caller owns) is the stack's predict; and
     * stack_method_ names each member's method */
    double meta[PV_N * 2];
    OK(pv_call(family, state, MOJOLEARN_OP_TRANSFORM, PV_X, PV_N, PV_D, meta, 2, MOJOLEARN_DTYPE_F64));
    float meta32[PV_N * 2];
    for (int i = 0; i < PV_N * 2; i++) meta32[i] = (float)meta[i];
    int64_t final_h[1], final_f[1];
    CHECK(pv_handles(state, "final_estimator_", final_h, final_f, 1) == 1, "final_estimator_ count");
    int64_t final_pred[PV_N];
    OK(pv_call(final_f[0], final_h[0], MOJOLEARN_OP_PREDICT, meta32, PV_N, 2, final_pred, 1, MOJOLEARN_DTYPE_I64));
    for (int i = 0; i < PV_N; i++)
        CHECK(final_pred[i] == pred[i], "final_estimator_ on transform row %d: %lld, the stack %lld", i,
              (long long)final_pred[i], (long long)pred[i]);
    OK(mojolearn_member_free(final_f[0], final_h[0]));
    OK(mojolearn_member_free(family, state));
    /* lane p3-e0b: explicit folds (a user's cv index list, given with mojolearn_estimator_folds) are read by the fit:
     * two folds that hold both classes on each side; the fit and predict are served (was refused) */
    const int64_t train0[4] = {0, 1, 4, 5}, test0[4] = {2, 3, 6, 7};
    pv_init(&a);
    pv_list(&a, "estimators", 2, list, "lr\x1fnb");
    OK(pv_new(MOJOLEARN_EST_STACKINGCLASSIFIER, &a, &family, &state));
    OK(mojolearn_estimator_folds(state, 0, train0, 4, test0, 4));
    OK(mojolearn_estimator_folds(state, 1, test0, 4, train0, 4));
    OK(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2));
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PV_X, PV_N, PV_D, pred, 1, MOJOLEARN_DTYPE_I64));
    for (int i = 0; i < PV_N; i++)
        CHECK(pred[i] == PV_Y[i], "stack over explicit folds, row %d: %lld, expected %d", i, (long long)pred[i], PV_Y[i]);
    OK(mojolearn_member_free(family, state));
    /* a fold row outside the fit's rows: the door's `_splits` words (core/ensemble_member.mojo `_user_folds`) */
    const int64_t bad_test[4] = {2, 3, 6, 99};
    OK(pv_new(MOJOLEARN_EST_STACKINGCLASSIFIER, &a, &family, &state));
    OK(mojolearn_estimator_folds(state, 0, train0, 4, bad_test, 4));
    REFUSED(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2), "a fold row outside the fit's rows");
    OK(mojolearn_member_free(family, state));
    /* cv=1: :78 */
    pv_init(&a);
    pv_list(&a, "estimators", 2, list, "lr\x1fnb");
    pv_int(&a, "cv", 1);
    OK(pv_new(MOJOLEARN_EST_STACKINGCLASSIFIER, &a, &family, &state));
    REFUSED(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2), "cv=1");
    EXPECT_TEXT("cv=1: an int >= 2, a splitter with split(X, y), or an iterable of (train, test) index pairs");
    OK(mojolearn_member_free(family, state));

    /* a nested META: a soft VotingClassifier STATE stacked beside GaussianNB, its handle freed before the fit */
    int64_t fv = -1;
    int64_t vote = pv_vote_lr_nb("soft", NULL, 0, &fv);
    int64_t outer[2] = {vote, nb};
    pv_init(&a);
    pv_list(&a, "estimators", 2, outer, "vote\x1fnb");
    pv_int(&a, "cv", 2);
    OK(pv_new(MOJOLEARN_EST_STACKINGCLASSIFIER, &a, &family, &state));
    OK(mojolearn_member_free(fv, vote));
    OK(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2));
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PV_X, PV_N, PV_D, pred, 1, MOJOLEARN_DTYPE_I64));
    for (int i = 0; i < PV_N; i++)
        CHECK(pred[i] == PV_Y[i], "stack over a vote, row %d: %lld, expected %d", i, (long long)pred[i], PV_Y[i]);
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(f1, lr));
    OK(mojolearn_member_free(f2, nb));

    /* StackingRegressor: its score is the R^2 of its own predict (RegressorMixin.score) */
    float y[PVR_N];
    pvr_targets(y, NULL);
    int64_t g1 = -1, g2 = -1;
    int64_t lin = pv_leaf(MOJOLEARN_EST_LINEARREGRESSION, &g1);
    int64_t ridge = pv_leaf(MOJOLEARN_EST_RIDGE, &g2);
    int64_t regs[2] = {lin, ridge};
    pv_init(&a);
    pv_list(&a, "estimators", 2, regs, "lr\x1fridge");
    pv_int(&a, "cv", 2);
    OK(pv_new(MOJOLEARN_EST_STACKINGREGRESSOR, &a, &family, &state));
    OK(mojolearn_member_free(g1, lin));
    OK(mojolearn_member_free(g2, ridge));
    OK(pv_fit_targets(family, state, PVR_X, PVR_N, PVR_D, y, 1));
    double p[PVR_N];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PVR_X, PVR_N, PVR_D, p, 1, MOJOLEARN_DTYPE_F64));
    double mean = 0.0, ss_tot = 0.0, ss_res = 0.0;
    for (int i = 0; i < PVR_N; i++) mean += y[i];
    mean /= PVR_N;
    for (int i = 0; i < PVR_N; i++) {
        CHECK(isfinite(p[i]), "StackingRegressor row %d: %g", i, p[i]);
        ss_tot += ((double)y[i] - mean) * ((double)y[i] - mean);
        ss_res += ((double)y[i] - p[i]) * ((double)y[i] - p[i]);
    }
    double score = -1.0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, PVR_X, PVR_N, PVR_D, MOJOLEARN_DTYPE_F32, y, PVR_N,
                             1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL, 0, 0, 0, 0, &score));
    CHECK(fabs(score - (1.0 - ss_res / ss_tot)) < 1e-6, "StackingRegressor score %.17g, R^2 of its predict %.17g",
          score, 1.0 - ss_res / ss_tot);
    OK(mojolearn_member_free(family, state));
}

static void pv_ovr_case(void) {
    int64_t f1 = -1, family = -1, state = 0;
    int64_t lr = pv_leaf(MOJOLEARN_EST_LOGISTICREGRESSION, &f1);
    pv_args a;
    pv_init(&a);
    pv_est(&a, "estimator", lr);
    OK(pv_new(MOJOLEARN_EST_ONEVSRESTCLASSIFIER, &a, &family, &state));
    OK(mojolearn_member_free(f1, lr));
    OK(pv_fit_codes(family, state, PV3_X, PV3_N, PV3_D, PV3_Y, 3));
    int32_t pred[PV3_N];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PV3_X, PV3_N, PV3_D, pred, 1, MOJOLEARN_DTYPE_I32));
    for (int i = 0; i < PV3_N; i++) CHECK(pred[i] == PV3_Y[i], "ovr row %d: %d, expected %d", i, pred[i], PV3_Y[i]);
    double proba[PV3_N * 3];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, PV3_X, PV3_N, PV3_D, proba, 3, MOJOLEARN_DTYPE_F64));
    pv_rows_sum_one(proba, PV3_N, 3, "ovr");
    OK(mojolearn_member_free(family, state));
    /* estimator is required: OneVsRestClassifier(estimator, ...) */
    pv_init(&a);
    REFUSED(pv_new(MOJOLEARN_EST_ONEVSRESTCLASSIFIER, &a, &family, &state), "OneVsRestClassifier without estimator");
}

static void pv_calibrated_case(void) {
    int64_t f1 = -1, family = -1, state = 0;
    int64_t nb = pv_leaf(MOJOLEARN_EST_GAUSSIANNB, &f1);
    pv_args a;
    pv_init(&a);
    pv_est(&a, "estimator", nb);
    pv_int(&a, "cv", 2);
    OK(pv_new(MOJOLEARN_EST_CALIBRATEDCLASSIFIERCV, &a, &family, &state));
    OK(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2));
    double proba[PV_N * 2];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, PV_X, PV_N, PV_D, proba, 2, MOJOLEARN_DTYPE_F64));
    pv_rows_sum_one(proba, PV_N, 2, "calibrated");
    int32_t pred[PV_N];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PV_X, PV_N, PV_D, pred, 1, MOJOLEARN_DTYPE_I32));
    for (int i = 0; i < PV_N; i++)
        CHECK(pred[i] == PV_Y[i], "calibrated row %d: %d, expected %d", i, pred[i], PV_Y[i]);
    OK(mojolearn_member_free(family, state));
    /* the default base (LinearSVC(), as scikit-learn's estimator=None) */
    pv_init(&a);
    pv_int(&a, "cv", 2);
    OK(pv_new(MOJOLEARN_EST_CALIBRATEDCLASSIFIERCV, &a, &family, &state));
    OK(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2));
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PV_X, PV_N, PV_D, pred, 1, MOJOLEARN_DTYPE_I32));
    for (int i = 0; i < PV_N; i++)
        CHECK(pred[i] == PV_Y[i], "calibrated LinearSVC row %d: %d, expected %d", i, pred[i], PV_Y[i]);
    OK(mojolearn_member_free(family, state));
    /* the door's words at fit: method :180, ensemble :184 (trees_refuse), cv='prefit' (a str: :76) */
    struct { const char *key; int64_t kind; double number; int64_t integer; const char *text; const char *want; } bad[3] = {
        {"method", MOJOLEARN_VALUE_TEXT, 0.0, 0, "bogus", "method must be 'sigmoid' or 'isotonic'"},
        {"ensemble", MOJOLEARN_VALUE_INT, 2.0, 2, NULL,
         "NotImplementedError: ensemble=2 is not implemented: True or False. Refused by name rather than accepted and "
         "ignored."},
        {"cv", MOJOLEARN_VALUE_TEXT, 0.0, 0, "prefit",
         "TypeError: cv requires an integer, native splitter or list of index pairs; Python callbacks cannot execute"},
    };
    for (int b = 0; b < 3; b++) {
        pv_init(&a);
        pv_est(&a, "estimator", nb);
        pv_put(&a, bad[b].key, bad[b].kind, bad[b].number, bad[b].integer, bad[b].text, NULL, NULL);
        OK(pv_new(MOJOLEARN_EST_CALIBRATEDCLASSIFIERCV, &a, &family, &state));
        REFUSED(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2), bad[b].key);
        EXPECT_TEXT(bad[b].want);
        OK(mojolearn_member_free(family, state));
    }
    OK(mojolearn_member_free(f1, nb));
}

static void pv_multi_case(void) {
    float y0[PVR_N], y01[PVR_N * 2], col1[PVR_N];
    pvr_targets(y0, y01);
    for (int i = 0; i < PVR_N; i++) col1[i] = y01[i * 2 + 1];
    /* LinearRegression on each column on its own */
    float own[2][PVR_N];
    for (int j = 0; j < 2; j++) {
        int64_t f = -1;
        int64_t lr = pv_leaf(MOJOLEARN_EST_LINEARREGRESSION, &f);
        OK(pv_fit_targets(f, lr, PVR_X, PVR_N, PVR_D, j ? col1 : y0, 1));
        OK(pv_call(f, lr, MOJOLEARN_OP_PREDICT, PVR_X, PVR_N, PVR_D, own[j], 1, MOJOLEARN_DTYPE_F32));
        OK(mojolearn_member_free(f, lr));
    }
    int64_t f1 = -1, family = -1, state = 0;
    int64_t lr = pv_leaf(MOJOLEARN_EST_LINEARREGRESSION, &f1);
    pv_args a;
    pv_init(&a);
    pv_est(&a, "estimator", lr);
    OK(pv_new(MOJOLEARN_EST_MULTIOUTPUTREGRESSOR, &a, &family, &state));
    OK(mojolearn_member_free(f1, lr));
    OK(pv_fit_targets(family, state, PVR_X, PVR_N, PVR_D, y01, 2));
    double pred[PVR_N * 2];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PVR_X, PVR_N, PVR_D, pred, 2, MOJOLEARN_DTYPE_F64));
    double r2 = 0.0;
    for (int j = 0; j < 2; j++) {
        double mean = 0.0, ss_tot = 0.0, ss_res = 0.0;
        for (int i = 0; i < PVR_N; i++) mean += y01[i * 2 + j];
        mean /= PVR_N;
        for (int i = 0; i < PVR_N; i++) {
            double v = pred[i * 2 + j];
            CHECK(fabs(v - (double)own[j][i]) <= 1e-9 * (1.0 + fabs(v)), "MultiOutputRegressor output %d row %d: %.17g, "
                  "LinearRegression on that column %.9g", j, i, v, (double)own[j][i]);
            /* the Python public score's prediction is float32 (`_regressor_score` `admit_f32`) */
            v = (double)(float)v;
            ss_tot += ((double)y01[i * 2 + j] - mean) * ((double)y01[i * 2 + j] - mean);
            ss_res += ((double)y01[i * 2 + j] - v) * ((double)y01[i * 2 + j] - v);
        }
        r2 += (1.0 - ss_res / ss_tot) / 2.0;
    }
    double score = -1.0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, PVR_X, PVR_N, PVR_D, MOJOLEARN_DTYPE_F32, y01, PVR_N,
                             2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL, 0, 0, 0, 0, &score));
    /* the uniform R^2 of its predict (the metrics program on float32 blocks, audit-p3-e1a: was the member's own float64
     * `_score_multi`, which is not Python's public score): a float32-sized tolerance */
    CHECK(fabs(score - r2) < 1e-5, "MultiOutputRegressor score %.17g, the uniform R^2 of its predict %.17g", score, r2);
    OK(mojolearn_member_free(family, state));
    /* MultiOutputClassifier (lane p3-e0b: served): two outputs of numeric labels, each encoded on its own (output 0
     * {10, 20}, output 1 {-2, 3}: the groups of PV_Y under two labelings); GaussianNB separates PV_X's two groups (as
     * pv_calibrated_case reads), so predict answers each output's labels row by row, and classes_ lists each output's
     * sorted labels (scikit-learn's MultiOutputClassifier.classes_) */
    int64_t f2 = -1;
    int64_t nb = pv_leaf(MOJOLEARN_EST_GAUSSIANNB, &f2);
    pv_init(&a);
    pv_est(&a, "estimator", nb);
    OK(pv_new(MOJOLEARN_EST_MULTIOUTPUTCLASSIFIER, &a, &family, &state));
    OK(mojolearn_member_free(f2, nb));
    double ylab[PV_N * 2];
    for (int i = 0; i < PV_N; i++) {
        ylab[i * 2] = PV_Y[i] ? 20.0 : 10.0;
        ylab[i * 2 + 1] = PV_Y[i] ? -2.0 : 3.0;
    }
    OK(mojolearn_member_fit(family, state, PV_X, PV_N, PV_D, MOJOLEARN_DTYPE_F32, ylab, PV_N, 2, MOJOLEARN_DTYPE_F64,
                            NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                            NULL, NULL, NULL, NULL));
    double got[PV_N * 2];
    /* audit-p3-e0b SHARED NEED F (applied by lane W2-CORE: each output decoded and scored with its own labels in the
     * host door, the member's `_multi_decode_guard` removed; F5's smoke side by W2-CAPI): predict answers every cell
     * in its own output's labels ({10, 20} for column 0, {-2, 3} for column 1: a training fit of separable groups), and
     * the score is 1.0 (every row's every output right: scikit-learn's np.mean(np.all(y == y_pred, axis=1))) */
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PV_X, PV_N, PV_D, got, 2, MOJOLEARN_DTYPE_F64));
    for (int i = 0; i < PV_N * 2; i++)
        CHECK(got[i] == ylab[i], "MultiOutputClassifier cell %d: %g, expected %g", i, got[i], ylab[i]);
    double mscore = -1.0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, PV_X, PV_N, PV_D, MOJOLEARN_DTYPE_F32, ylab, PV_N, 2,
                             MOJOLEARN_DTYPE_F64, NULL, 0, 0, NULL, 0, 0, 0, 0, &mscore));
    CHECK(mscore == 1.0, "MultiOutputClassifier score %.17g, expected 1.0 (every output of every row right)", mscore);
    /* predict_proba is not decoded by the host door (probabilities in each output's class order): served; each
     * output's block of two columns sums to one per row (GaussianNB's probabilities) */
    double proba[PV_N * 4];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, PV_X, PV_N, PV_D, proba, 4, MOJOLEARN_DTYPE_F64));
    for (int i = 0; i < PV_N; i++)
        for (int j = 0; j < 2; j++)
            CHECK(fabs(proba[i * 4 + 2 * j] + proba[i * 4 + 2 * j + 1] - 1.0) < 1e-9,
                  "MultiOutputClassifier predict_proba row %d output %d does not sum to 1", i, j);
    int64_t result = 0, rows = 0, cols = 0, dtype = 0;
    double classes[4];
    int64_t counts[2];
    OK(mojolearn_estimator_result(state, "classes_", &result));
    OK(mojolearn_result_get(result, "classes_", classes, sizeof classes, MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype));
    OK(mojolearn_result_get(result, "class_counts", counts, sizeof counts, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype));
    mojolearn_result_free(result);
    CHECK(counts[0] == 2 && counts[1] == 2 && classes[0] == 10.0 && classes[1] == 20.0 && classes[2] == -2.0
          && classes[3] == 3.0, "MultiOutputClassifier classes_ [%g %g] [%g %g]", classes[0], classes[1], classes[2],
          classes[3]);
    OK(mojolearn_member_free(family, state));
}

#ifdef MOJOLEARN_EST_KFOLD
/* the fallback list, item 4: one of OUR splitters as cv (lane p3-e0b: served, its spec read at construction and
 * again at each fit while its handle lives): KFold(n_splits=4) (4 unshuffled folds of 2 rows over the 8 rows: every
 * train side holds both groups) under CalibratedClassifierCV over GaussianNB, which separates PV_X's groups; the same
 * predict after the splitter's handle is freed (the construction's spec). Lane sfix-meta: was KFold() (n_splits=5),
 * which scikit-learn's CalibratedClassifierCV.fit refuses for 4 rows a class ("Requesting 5-fold cross-validation but
 * provided less than 5 examples for at least one class.": n_folds is the splitter's n_splits,
 * xtrees/trees_calibrated_fit_run.mojo `cal_cv_check`), so the product's refusal was right and the case never fit.
 * Lane sfix2: over PV_X as given (classes sorted: 0 0 0 0 1 1 1 1) unshuffled KFold(4)'s test folds {0,1} {2,3}
 * {4,5} {6,7} each hold ONE class, so scikit-learn's sigmoid calibrator of each fold has one-class targets (Platt's
 * 1 / (prior0 + 2) = 1/4, or (prior1 + 1) / (prior1 + 2) = 3/4) and starts at its optimum (AB0 = (0, log 3) or
 * (0, -log 3)): every fold answers 1/4 or 3/4 for class 1 whatever the row, the ensemble mean is 1/2 on every row and
 * the argmax tie goes to class 0, so scikit-learn itself predicts 0 for rows 4 to 7 (the b2 failure: the product
 * agreed with it). The rows are therefore INTERLEAVED (0, 4, 1, 5, 2, 6, 3, 7 of PV_X): each unshuffled fold of 2
 * holds one row of each class and its train side 3 + 3; GaussianNB scores each test pair ~0 and ~1, Platt's targets
 * are 1/3 and 2/3 (prior0 = prior1 = 1) and its two parameters fit them exactly, so every class-1 row averages 2/3
 * and every class-0 row 1/3: the predictions are the labels with a margin. */
static void pv_splitter_case(void) {
    float PVI_X[PV_N * PV_D];
    int32_t PVI_Y[PV_N];
    for (int q = 0; q < PV_N; q++) {
        int src = (q % 2 == 0) ? q / 2 : PV_N / 2 + q / 2;
        for (int j = 0; j < PV_D; j++) PVI_X[q * PV_D + j] = PV_X[src * PV_D + j];
        PVI_Y[q] = PV_Y[src];
    }
    int64_t fk = -1, fs = -1, family = -1, state = 0;
    const char *kf_key[1] = {"n_splits"};
    int64_t kf_kind[1] = {MOJOLEARN_VALUE_INT};
    double kf_num[1] = {4.0};
    int64_t kf_int[1] = {4};
    int64_t kfold = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KFOLD, 1, kf_key, kf_kind, kf_num, kf_int, NULL, NULL, &fk, &kfold));
    int64_t nb = pv_leaf(MOJOLEARN_EST_GAUSSIANNB, &fs);
    pv_args a;
    pv_init(&a);
    pv_est(&a, "estimator", nb);
    pv_est(&a, "cv", kfold);
    OK(pv_new(MOJOLEARN_EST_CALIBRATEDCLASSIFIERCV, &a, &family, &state));
    OK(pv_fit_codes(family, state, PVI_X, PV_N, PV_D, PVI_Y, 2));
    double proba[PV_N * 2];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, PVI_X, PV_N, PV_D, proba, 2, MOJOLEARN_DTYPE_F64));
    pv_rows_sum_one(proba, PV_N, 2, "calibrated over KFold");
    for (int i = 0; i < PV_N; i++)
        CHECK(PVI_Y[i] == 1 ? proba[2 * i + 1] > 0.6 : proba[2 * i + 1] < 0.4,
              "calibrated over KFold row %d: P(class 1) %.17g, expected 2/3 for a class-1 row, 1/3 for a class-0 row",
              i, proba[2 * i + 1]);
    int32_t pred[PV_N];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PVI_X, PV_N, PV_D, pred, 1, MOJOLEARN_DTYPE_I32));
    for (int i = 0; i < PV_N; i++)
        CHECK(pred[i] == PVI_Y[i], "calibrated over KFold row %d: %d, expected %d", i, pred[i], PVI_Y[i]);
    OK(mojolearn_member_free(fk, kfold));
    OK(pv_fit_codes(family, state, PVI_X, PV_N, PV_D, PVI_Y, 2));  /* the splitter freed: the construction's spec */
    int32_t again[PV_N];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PVI_X, PV_N, PV_D, again, 1, MOJOLEARN_DTYPE_I32));
    CHECK(memcmp(pred, again, sizeof pred) == 0, "calibrated over a freed KFold: another predict");
    /* calibrated_classifiers_: one fitted base per fold (ensemble=True), each a state the caller owns */
    int64_t bases[8], base_families[8];
    int64_t m = pv_handles(state, "calibrated_classifiers_", bases, base_families, 8);
    CHECK(m == 4, "calibrated_classifiers_ count %lld, the 4 folds", (long long)m);
    for (int64_t u = 0; u < m; u++) OK(mojolearn_member_free(base_families[u], bases[u]));
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(fs, nb));
}
#endif

static void smoke_p3vote(void) {
    pv_vote_case();
    pv_vote_refusals_case();
    pv_regressor_case();
    pv_stack_case();
    pv_ovr_case();
    pv_calibrated_case();
    pv_multi_case();
#ifdef MOJOLEARN_EST_KFOLD
    pv_splitter_case();
#endif
}

#else /* no VotingClassifier in this schema yet */

static void smoke_p3vote(void) {
    /* lane AUDIT-W2-CAPI: core/schema/ensemble_vote.json is in the tree, so a header without it is stale: a FAIL */
    CHECK(0, "p3vote: no VotingClassifier in capi/mojolearn_estimators.h: regenerate (tools/ops/gen_member_schema.py)");
}

#endif /* MOJOLEARN_EST_VOTINGCLASSIFIER */

#endif /* MOJOLEARN_SMOKE_P3VOTE_H */

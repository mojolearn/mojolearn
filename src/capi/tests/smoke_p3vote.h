/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3vote.h: lane E1a META-VOTE (pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 3, 7.1), part
 * "p3vote", included by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Every
 * meta-estimator is made from its nested estimators' STATE HANDLES (mojolearn_estimator_new_with_handles), which are
 * freed before the fit (the meta-estimator holds clones: scikit-learn clones at fit). Expectations come from the
 * definitions of the estimators and from the Python source's words (file:line beside each), never from this library.
 *
 * Lane conv-b (2026-12-09) moved the vote, refusal, regressor, stack, ovr, calibrated and multi-output checks to member
 * cases conv_b.p3vote_* of capi/tests/member_cases_conv_b.json (recoverable at 5962180d95). What stays here is the C
 * interface itself:
 *
 *   freed handle  a freed nested handle in an estimator list refused at construction (core/meta_admit.mojo, the state
 *               table's words): a handle lifetime
 *   stack       (lane p3-e0b) explicit folds given with mojolearn_estimator_folds are fitted on (a row outside the fit
 *               refused); transform feeds final_estimator_ (a state the caller owns) its float32 cast to the stack's
 *               own predict (an output cast to another dtype as an input: no case form)
 *   splitter    (lane p3-e0b) KFold as CalibratedClassifierCV's cv: fitted and predicting the groups, again after the
 *               splitter's handle is freed (a handle lifetime); calibrated_classifiers_ one base per fold
 *
 * The pv_* named-value helpers are also smoke_wire6.h's (pv_args, pv_init, pv_est, pv_leaf, pv_new).
 *
 * One part, serial by nature (its cases share one library load and a few small fits).
 */
#ifndef MOJOLEARN_SMOKE_P3VOTE_H
#define MOJOLEARN_SMOKE_P3VOTE_H

#include <math.h>
#include <string.h>

#ifdef MOJOLEARN_EST_VOTINGCLASSIFIER

enum { PV_N = 8, PV_D = 3 };

/* two groups of 4 (x0 near 0, x0 near 10), distinct rows */
static const float PV_X[PV_N * PV_D] = {
    0.0f, 1.0f, 2.0f,   0.5f, 1.5f, 2.5f,   1.0f, 0.0f, 1.0f,   0.25f, 2.0f, 0.5f,
    10.0f, 11.0f, 12.0f, 10.5f, 11.5f, 12.5f, 11.0f, 10.0f, 11.0f, 10.25f, 12.0f, 10.5f,
};
static const int32_t PV_Y[PV_N] = {0, 0, 0, 0, 1, 1, 1, 1};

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

/* (the vote refusals at fit: member case conv_b.p3vote_vote_refusals_case.) A freed handle in the list is refused at
   construction (core/meta_admit.mojo, the state table's words): a handle lifetime, the C interface itself */
static void pv_freed_handle_case(void) {
    int64_t f1 = -1, f2 = -1, family = -1, state = 0;
    int64_t lr = pv_leaf(MOJOLEARN_EST_LOGISTICREGRESSION, &f1);
    int64_t reg = pv_leaf(MOJOLEARN_EST_LINEARREGRESSION, &f2);
    int64_t mixed[2] = {lr, reg};
    pv_args a;
    pv_init(&a);
    pv_list(&a, "estimators", 2, mixed, "lr\x1freg");
    OK(mojolearn_member_free(f2, reg));
    REFUSED(pv_new(MOJOLEARN_EST_VOTINGCLASSIFIER, &a, &family, &state), "a freed nested handle");
    OK(mojolearn_member_free(f1, lr));
}

/* lane w712: the names of a list of estimators DESCRIBED with their byte count (capi/mojolearn_core.h "DESCRIBED TEXTS",
 * MOJOLEARN_VALUE_ESTIMATOR_LIST | _STRIDED), the form every adapter sends: a name may hold the unit separator (joined,
 * it was read as two names), a NUL is refused, and get_param_items' NEGATED text cap answers each name with its NUL.
 * Text class labels described the same way: one holding a NUL is refused at the fit. */
static void pv_described_names_case(void) {
    int64_t f1 = -1, f2 = -1, family = -1, state = 0;
    int64_t lr = pv_leaf(MOJOLEARN_EST_LOGISTICREGRESSION, &f1);
    int64_t nb = pv_leaf(MOJOLEARN_EST_GAUSSIANNB, &f2);
    int64_t list[2] = {lr, nb};
    static const char odd[] = "a\x1f" "b\0c";  /* two names: 'a', the separator, 'b'; then 'c' (its NUL the literal's) */
    mojolearn_strided d;
    memset(&d, 0, sizeof d);
    d.data = odd;
    d.dtype = MOJOLEARN_DTYPE_TEXT;
    d.rank = 1;
    d.extent0 = 2;
    d.count = (int64_t)sizeof odd;
    pv_args a;
    pv_init(&a);
    pv_put(&a, "estimators", MOJOLEARN_VALUE_ESTIMATOR_LIST | MOJOLEARN_VALUE_STRIDED, 0.0, 2, NULL,
           (const double *)(const void *)&d, list);
    OK(pv_new(MOJOLEARN_EST_VOTINGCLASSIFIER, &a, &family, &state));
    char back[16];
    memset(back, '?', sizeof back);
    int64_t handles[2] = {0, 0}, count = -1, length = -1;
    OK(mojolearn_estimator_get_param_items(state, "estimators", NULL, 0, handles, 2, back, -(int64_t)sizeof back, &count,
                                           &length));
    CHECK(count == 2 && length == (int64_t)sizeof odd - 1 && memcmp(back, odd, sizeof odd) == 0,
          "described names came back as %lld names in %lld bytes", (long long)count, (long long)length);
    CHECK(handles[0] == lr && handles[1] == nb, "the handles came back changed");
    static const char labels[] = "x\0x\0x\0x\0y\0y\0y\0y\0z";  /* eight labels were given: the last holds a NUL */
    mojolearn_strided y = d;
    y.data = labels;
    y.extent0 = PV_N;
    y.count = (int64_t)sizeof labels;
    REFUSED(mojolearn_member_fit(family, state, PV_X, PV_N, PV_D, MOJOLEARN_DTYPE_F32, &y, PV_N, 1,
                                 MOJOLEARN_DTYPE_TEXT | MOJOLEARN_LAYOUT_STRIDED, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0,
                                 NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
            "a class label holding a NUL");
    CHECK(strstr(last_error(), "a text holds a NUL character") != NULL, "a label's NUL refused as: %s", last_error());
    OK(mojolearn_member_free(family, state));
    d.extent0 = 1;  /* the same bytes said to be ONE name: it holds a NUL */
    pv_init(&a);
    pv_put(&a, "estimators", MOJOLEARN_VALUE_ESTIMATOR_LIST | MOJOLEARN_VALUE_STRIDED, 0.0, 1, NULL,
           (const double *)(const void *)&d, list);
    REFUSED(pv_new(MOJOLEARN_EST_VOTINGCLASSIFIER, &a, &family, &state), "a name holding a NUL");
    CHECK(strstr(last_error(), "a text holds a NUL character") != NULL, "a name's NUL refused as: %s", last_error());
    OK(mojolearn_member_free(f1, lr));
    OK(mojolearn_member_free(f2, nb));
}

static void pv_stack_case(void) {
    int64_t f1 = -1, f2 = -1, family = -1, state = 0;
    int64_t lr = pv_leaf(MOJOLEARN_EST_LOGISTICREGRESSION, &f1);
    int64_t nb = pv_leaf(MOJOLEARN_EST_GAUSSIANNB, &f2);
    int64_t list[2] = {lr, nb};
    pv_args a;
    pv_init(&a);
    pv_list(&a, "estimators", 2, list, "lr\x1fnb");
    pv_put(&a, "cv", MOJOLEARN_VALUE_INT, 2.0, 2, NULL, NULL, NULL);
    OK(pv_new(MOJOLEARN_EST_STACKINGCLASSIFIER, &a, &family, &state));
    OK(pv_fit_codes(family, state, PV_X, PV_N, PV_D, PV_Y, 2));
    int64_t pred[PV_N];
    OK(pv_call(family, state, MOJOLEARN_OP_PREDICT, PV_X, PV_N, PV_D, pred, 1, MOJOLEARN_DTYPE_I64));
    /* (its predict, probability rows, cv=1, the nested vote and StackingRegressor's score: member case
       conv_b.p3vote_stack_case) */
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
    OK(mojolearn_member_free(f1, lr));
    OK(mojolearn_member_free(f2, nb));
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
    pv_freed_handle_case();
    pv_described_names_case();
    pv_stack_case();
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

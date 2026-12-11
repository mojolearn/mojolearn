/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3w1.h: THE ABI 9 WIRING FROM PLAIN C (lane P3-W1, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md section 9).
 * Included by capi_smoke.c (part `abi9`); uses its CHECK / OK / REFUSED / EXPECT_TEXT. Expectations come from the
 * Python behaviour's source (file:line beside each), never from this library's output:
 *
 *   notice      UMAP(n_neighbors=20, n_epochs=4, random_state=19) fitted on 8 rows leaves ONE warning, a UserWarning
 *               with the words "n_neighbors is larger than the dataset size; truncating to 7 (n_neighbors=20,
 *               8 samples)" (bindings/mojolearn/tests/test_umap_surface.py:158-179: the same estimator, the same
 *               row count, the same words and one warning of class UserWarning; umap-learn's UMAP.fit uses
 *               X.shape[0] - 1)
 *   call_named  StandardScaler's transform through mojolearn_member_call_named (no keyword, one rank-2 dst) writes
 *               the same bits as mojolearn_member_call (one body); a dst of rank 3 and an array block are refused in
 *               words (a member method writes rank 0-2; spec 9.5: member methods keep rank <= 2 until the neural
 *               surface's array block)
 *   params      get_param answers the value a state was made with and the default otherwise (scikit-learn's
 *               get_params: StandardScaler(with_mean=False) -> False, with_std -> True, its default,
 *               bindings/mojolearn/preprocessing.py); an unknown key is refused (Python's KeyError); set_params on an
 *               unfitted state is read back; on a fitted state it is refused in words (c_pending)
 *   handles     an estimator handle given to a parameter that takes none is refused in words (spec 9.1 D3: the
 *               reader's "... is an estimator, which <p> does not take"); a TENSORS value is refused in words; an
 *               ESTIMATOR value through the ABI 8 call (mojolearn_estimator_new_named, which has no `handles`) is
 *               refused in words; a freed handle in a list is refused in the reader's words
 *   nested      (when the schema serves it: MOJOLEARN_EST_VOTINGCLASSIFIER, lane E1a) a VotingClassifier over two
 *               served classifiers, made from their handles, which are freed BEFORE the fit (the meta-estimator
 *               cloned them, as scikit-learn clones at fit), predicts the two well-separated groups of the fixture
 *               (a hard vote of two classifiers that each separate them: the definition of the vote)
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3W1_H
#define MOJOLEARN_SMOKE_P3W1_H

enum { W1N = 8, W1D = 3 };

/* 8 rows x 3 features: two groups of 4 (x0 near 0, x0 near 10), distinct rows */
static const float W1_X[W1N * W1D] = {
    0.0f, 1.0f, 2.0f,   0.5f, 1.5f, 2.5f,   1.0f, 0.0f, 1.0f,   0.25f, 2.0f, 0.5f,
    10.0f, 11.0f, 12.0f, 10.5f, 11.5f, 12.5f, 11.0f, 10.0f, 11.0f, 10.25f, 12.0f, 10.5f,
};
#ifdef MOJOLEARN_EST_VOTINGCLASSIFIER
static const int32_t W1_Y[W1N] = {0, 0, 0, 0, 1, 1, 1, 1}; /* read only by the nested case (unused otherwise) */
#endif

static void w1_notice_case(void) {
    const char *k[3] = {"n_neighbors", "n_epochs", "random_state"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {20, 4, 19};
    int64_t ii[3] = {20, 4, 19};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_UMAP, 3, k, kk, nn, ii, NULL, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t count = -1, length = -1, category = -1;
    OK(mojolearn_estimator_notice(family, state, -1, NULL, 0, NULL, NULL, &count));
    CHECK(count == 1, "UMAP(n_neighbors=20) on 8 rows: %lld warnings, expected 1", (long long)count);
    char text[512];
    char tiny[8];
    const char *want = "n_neighbors is larger than the dataset size; truncating to 7 (n_neighbors=20, 8 samples)";
    if (count >= 1) {
        REFUSED(mojolearn_estimator_notice(family, state, 0, tiny, (int64_t)sizeof tiny, &length, &category, NULL),
                "a notice buffer too short");
        OK(mojolearn_estimator_notice(family, state, 0, text, (int64_t)sizeof text, &length, &category, NULL));
        CHECK(strcmp(text, want) == 0, "UMAP notice\n  got:  %s\n  want: %s", text, want);
        CHECK(length == (int64_t)strlen(want), "notice length %lld, expected %lld", (long long)length,
              (long long)strlen(want));
        CHECK(category == MOJOLEARN_NOTICE_CATEGORY_USER, "notice category %lld, expected UserWarning (%d)",
              (long long)category, MOJOLEARN_NOTICE_CATEGORY_USER);
    }
    REFUSED(mojolearn_estimator_notice(family, state, count, text, (int64_t)sizeof text, NULL, NULL, NULL),
            "a notice index past the count");
    OK(mojolearn_member_free(family, state));
}

static void w1_call_named_case(void) {
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    OK(mojolearn_member_fit(family, state, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    float plain[W1N * W1D], named[W1N * W1D];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, plain, W1N, W1D, MOJOLEARN_DTYPE_F32, 0, NULL));
    void *dsts[1] = {named};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {W1N, W1D};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    int64_t result = -1;
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32, NULL,
                                   0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                   0, NULL, NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes, dtypes, 0, NULL, &result));
    CHECK(memcmp(plain, named, sizeof plain) == 0, "transform through mojolearn_member_call_named differs from "
          "mojolearn_member_call");
    CHECK(result == 0, "a transform kept a RESULT (%lld)", (long long)result);
    int64_t form[MOJOLEARN_X_FORM_WORDS] = {0};
    OK(mojolearn_member_call_form(family, state, MOJOLEARN_OP_TRANSFORM, MOJOLEARN_CALL_KEEP_FORM,
                                  W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, -1, 0, form));
    CHECK(form[16] < 0, "StandardScaler's plain transform must admit a checked destination");
    if (form[16] < 0) {
        int64_t check = -form[16];
        memset(named, 0, sizeof named);
        OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32,
                                       NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL,
                                       NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes, dtypes,
                                       check, NULL, &result));
        CHECK(memcmp(plain, named, sizeof plain) == 0, "checked transform differs from plain transform");
        shape[0]--;
        float untouched[W1N * W1D] = {0};
        memset(named, 0, sizeof named);
        CHECK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32,
                                            NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL,
                                            NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes,
                                            dtypes, check, NULL, &result) == MOJOLEARN_FORM_STALE, "short cached transform destination");
        CHECK(memcmp(named, untouched, sizeof named) == 0, "short cached transform wrote before its refusal");
        shape[0]++;
        REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32,
                                            NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL,
                                            NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes,
                                            dtypes, check | 1, NULL, &result), "a query cannot consume a plain cached form");
        CHECK(memcmp(named, untouched, sizeof named) == 0, "cached query wrote before its refusal");
    }
    /* a member method writes rank 0-2, output 0 also rank 3 since interface version 13 (contract A3.2: [n, t, f]; rt-classical:
       this refused a rank-3 output 0, now served): a rank-4 dst and an array block are refused in words */
    int64_t rank3[1] = {3};
    int64_t shape3[3] = {W1N, 1, W1D};
    const int64_t *shapes3[1] = {shape3};
    int64_t rank4[1] = {4};
    int64_t shape4[4] = {W1N, 1, 1, W1D};
    const int64_t *shapes4[1] = {shape4};
    REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32,
                                        NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL,
                                        NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts, rank4, shapes4, dtypes, 0,
                                        NULL, &result), "a rank-4 dst of a member method");
    const char *akeys[1] = {"X"};
    const void *arrays[1] = {W1_X};
    REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32,
                                        NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL,
                                        NULL, NULL, 1, akeys, arrays, rank3, shapes3, dtypes, 1, dsts, ranks, shapes,
                                        dtypes, 0, NULL, &result), "an array block on a member method");
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_FIT, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32, NULL,
                                        0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL,
                                        NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL,
                                        &result));
    CHECK(result == 0, "plain named StandardScaler.fit returned a result object");
    OK(mojolearn_member_free(family, state));
}

static void w1_params_case(void) {
    const char *k[1] = {"with_mean"};
    int64_t kk[1] = {MOJOLEARN_VALUE_BOOL};
    double nn[1] = {0.0};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
    int64_t kind = -1, integer = -1, handle = -1;
    double number = -1.0;
    int64_t text_length = -1;
    OK(mojolearn_estimator_get_param(state, "with_mean", &kind, &number, &integer, NULL, 0, &text_length, &handle));
    CHECK(kind == MOJOLEARN_VALUE_BOOL && number == 0.0, "get_param with_mean: kind %lld number %g", (long long)kind,
          number);
    CHECK(text_length == 0, "get_param of a bool answers text_length 0, got %lld", (long long)text_length);
    OK(mojolearn_estimator_get_param(state, "with_std", &kind, &number, NULL, NULL, 0, NULL, NULL));
    CHECK(kind == MOJOLEARN_VALUE_BOOL && number == 1.0, "get_param with_std (default True): kind %lld number %g",
          (long long)kind, number);
    REFUSED(mojolearn_estimator_get_param(state, "no_such_param", &kind, NULL, NULL, NULL, 0, NULL, NULL),
            "get_param of an unknown key");
    EXPECT_TEXT("KeyError: 'no_such_param'");
    double one[1] = {1.0};
    /* an unknown key: scikit-learn's set_params ValueError, in the Python package's words
       (bindings/mojolearn/tests/test_native_full_reset_params.py:97) */
    const char *unknown[1] = {"no_such_param"};
    REFUSED(mojolearn_estimator_set_params(state, 1, unknown, kk, one, NULL, NULL, NULL, NULL),
            "set_params of an unknown key");
    CHECK(strstr(last_error(), "ValueError: Invalid parameter 'no_such_param' for estimator StandardScaler. Valid "
                 "parameters are: [") != NULL, "set_params unknown key words: %s", last_error());
    OK(mojolearn_estimator_set_params(state, 1, k, kk, one, NULL, NULL, NULL, NULL));
    OK(mojolearn_estimator_get_param(state, "with_mean", &kind, &number, NULL, NULL, 0, NULL, NULL));
    CHECK(number == 1.0, "set_params(with_mean=True) then get_param answers %g", number);
    OK(mojolearn_member_fit(family, state, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    /* ABI 10 (lane W1C-CAPI, audit-a-python SHARED NEED; capi/mojolearn_core.h mojolearn_estimator_set_params): a
       FITTED state keeps its fit, as scikit-learn's BaseEstimator.set_params does (it sets the attributes and checks
       no fitted state); ABI 9 refused it, and this check still expected that refusal (lane SFIX-CORE) */
    OK(mojolearn_estimator_set_params(state, 1, k, kk, nn, NULL, NULL, NULL, NULL));
    OK(mojolearn_estimator_get_param(state, "with_mean", &kind, &number, NULL, NULL, 0, NULL, NULL));
    CHECK(number == 0.0, "set_params(with_mean=False) of a fitted state, then get_param answers %g", number);
    OK(mojolearn_member_free(family, state));
}

static void w1_handles_case(void) {
    int64_t sf = -1, scaler = 0, family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &sf,
                                     &scaler));
    /* an estimator where KMeans takes a number: the reader's refusal (spec 9.1 D3) at the parameter's own stage.
     * n_clusters is checked at fit (core/schema/kmeans.json "stage": "fit_xy", as scikit-learn's KMeans validates
     * its parameters in fit), so the construction keeps the value and the FIT refuses it (audit P3-W1-AUDIT: the
     * case expected a refusal at construction, which no stage of n_clusters makes) */
    const char *k[1] = {"n_clusters"};
    int64_t est[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    double nn[1] = {0.0};
    int64_t ii[1] = {scaler};
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_KMEANS, 1, k, est, nn, ii, NULL, NULL, NULL, &family,
                                            &state));
    REFUSED(mojolearn_member_fit(family, state, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                 MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
            "an estimator handle where a number is taken");
    CHECK(strstr(last_error(), "is an estimator, which n_clusters does not take") != NULL,
          "the reader's words for an estimator given to n_clusters: %s", last_error());
    OK(mojolearn_member_free(family, state));
    family = -1;
    state = 0;
    /* the same value through the ABI 8 call, which takes no handles: refused as an argument */
    REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 1, k, est, nn, ii, NULL, NULL, &family, &state),
            "an estimator value through mojolearn_estimator_new_named");
    /* a TENSORS value: the neural surface's, refused in words */
    int64_t tensors[1] = {MOJOLEARN_VALUE_TENSORS};
    REFUSED(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_KMEANS, 1, k, tensors, nn, ii, NULL, NULL, NULL, &family,
                                                 &state), "a TENSORS value");
    OK(mojolearn_member_free(sf, scaler));
}

#ifdef MOJOLEARN_EST_VOTINGCLASSIFIER
static void w1_nested_case(void) {
    int64_t f1 = -1, lr = 0, f2 = -1, nb = 0, family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_LOGISTICREGRESSION, 0, NULL, NULL, NULL, NULL, NULL, NULL, &f1, &lr));
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_GAUSSIANNB, 0, NULL, NULL, NULL, NULL, NULL, NULL, &f2, &nb));
    const char *k[1] = {"estimators"};
    int64_t kk[1] = {MOJOLEARN_VALUE_ESTIMATOR_LIST};
    double nn[1] = {0.0};
    int64_t ii[1] = {2};
    const char *names[1] = {"lr\x1fnb"};
    int64_t list[2] = {lr, nb};
    const int64_t *handles[1] = {list};
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_VOTINGCLASSIFIER, 1, k, kk, nn, ii, names, NULL, handles,
                                            &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_ENSEMBLE, "VotingClassifier family %lld", (long long)family);
    /* the nested handles go before the fit: the meta-estimator holds clones (spec 3.3) */
    OK(mojolearn_member_free(f1, lr));
    OK(mojolearn_member_free(f2, nb));
    OK(mojolearn_member_fit(family, state, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32, W1_Y, W1N, 1, MOJOLEARN_DTYPE_I32,
                            NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                            NULL));
    int32_t pred[W1N];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, W1_X, W1N, W1D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, pred, W1N, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
    for (int i = 0; i < W1N; i++)
        CHECK(pred[i] == W1_Y[i], "VotingClassifier predict row %d: %d, expected %d", i, pred[i], W1_Y[i]);
    OK(mojolearn_member_free(family, state));
    /* a freed handle in the list: the reader's words (spec 9.1 D2, core/member_schema.mojo `_nested_one`) */
    REFUSED(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_VOTINGCLASSIFIER, 1, k, kk, nn, ii, names, NULL, handles,
                                                 &family, &state), "a freed nested handle");
}
#endif

static void smoke_p3w1(void) {
    w1_notice_case();
    w1_call_named_case();
    w1_params_case();
    w1_handles_case();
#ifdef MOJOLEARN_EST_VOTINGCLASSIFIER
    w1_nested_case();
#else
    printf("capi_smoke: abi9: no VotingClassifier in this schema yet (lane E1a): the nested-estimator case waits\n");
#endif
}

#endif /* MOJOLEARN_SMOKE_P3W1_H */

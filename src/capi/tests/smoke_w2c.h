/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_w2c.h: ABI 11's own entries and words (lane W2-CAPI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 9.9), part
 * `abi11` of capi_smoke.c (included above its main; uses OK / CHECK / REFUSED / last_error defined there). Every
 * expectation is from the header's text, never from this library's output:
 *   class        mojolearn_estimator_class: the length first (buf NULL), the name, a short buffer refused with nothing
 *                written, a state of mojolearn_member_new refused
 *   format       mojolearn_estimator_model_format: KMeans saves "mojolearn-kmeans-1" (the format tag the Python package's
 *                KMeans.save writes); LabelEncoder saves the module file "mojolearn-module-1" (its classes and fitted
 *                blocks, core/archive_member_module.mojo, since 771a3671c2); RidgeCV, a fitted estimator with no
 *                format of its own, "mojolearn-meta-1"; KFold, which has no fit, no model file (length 0, an empty text)
 *   notice       mojolearn_result_notice past the end of a RESULT without warnings answers category -1, length 0, rc 0;
 *                a negative index is refused as arguments
 *   families     the second batch's families are routed (mojolearn_member_route_check of BIOMED, SIGNAL_SPATIAL,
 *                COVARIANCE answers 0); a number of the neural surface's reserved range (62) is not
 *   given y      LinearRegression.fit with y NULL is refused as a MISSING y (Python's TypeError words); with a non-NULL y
 *                of 0 rows it is GIVEN and empty: refused, but not as missing (decision (o))
 *   array value  KMeans(init=<2 x 3 array>): get_param answers ARRAY, *integer 6 elements, *number 3 COLUMNS (ABI 11);
 *                the same value LENT constructs and answers the plain ARRAY kind; the LENT flag on a FLOAT refused as
 *                arguments; a CALLABLE value refused by the core (return 1), never accepted
 * One small part, serial by nature (one library load, a few 8-row fits).
 */
#ifndef MOJOLEARN_SMOKE_W2C_H
#define MOJOLEARN_SMOKE_W2C_H

enum { W2C_N = 8, W2C_D = 3 };

static void smoke_abi11(void) {
    float x[W2C_N * W2C_D];
    for (int i = 0; i < W2C_N * W2C_D; i++) x[i] = (float)((i * 5) % 13) - 4.0f;
    int64_t family = -1, state = 0, length = -1;

    /* class */
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    OK(mojolearn_estimator_class(state, NULL, 0, &length));
    CHECK(length == 6, "mojolearn_estimator_class(KMeans): length %lld, want 6", (long long)length);
    char name[32] = "unset";
    OK(mojolearn_estimator_class(state, name, (int64_t)sizeof name, &length));
    CHECK(strcmp(name, "KMeans") == 0, "mojolearn_estimator_class: '%s', want 'KMeans'", name);
    char tiny[3] = {'u', 'u', 'u'};
    REFUSED(mojolearn_estimator_class(state, tiny, (int64_t)sizeof tiny, &length), "a class buffer of three bytes");
    CHECK(tiny[0] == 'u' && length == 6, "a refused class buffer was written, or *length %lld is not 6",
          (long long)length);
    REFUSED(mojolearn_estimator_class(state, NULL, 0, NULL), "class with buf and length NULL");

    /* notice: KMeans' get_feature_names_out RESULT carries no warning */
    OK(mojolearn_member_fit(family, state, x, W2C_N, W2C_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                            0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t result = 0;
    double unused = 0.0;
    int64_t rc = mojolearn_member_call_named(family, state, MOJOLEARN_OP_NAMES, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                             0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                             NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0,
                                             &unused, &result);
    CHECK(rc == 0 && result != 0, "KMeans.get_feature_names_out: %s", last_error());
    if (rc == 0 && result != 0) {
        int64_t category = -9;
        length = -9;
        OK(mojolearn_result_notice(result, 0, &category, NULL, 0, &length));
        CHECK(category == -1 && length == 0, "a RESULT with no warning: notice 0 answers category %lld length %lld, "
              "want -1 and 0 (past the end)", (long long)category, (long long)length);
        REFUSED(mojolearn_result_notice(result, -1, &category, NULL, 0, &length), "a negative notice index");
        OK(mojolearn_result_free(result));
    }
    OK(mojolearn_member_free(family, state));
    double none[1] = {0.0};
    double words[64];
    int64_t n_words = 0, raw = 0;
    OK(mojolearn_member_defaults(MOJOLEARN_FAMILY_SCALER, 0, words, 64, &n_words)); /* StandardScaler's words */
    OK(mojolearn_member_new(MOJOLEARN_FAMILY_SCALER, words, n_words, MOJOLEARN_DEVICE_DEFAULT, &raw));
    if (raw != 0) {
        REFUSED(mojolearn_estimator_class(raw, name, (int64_t)sizeof name, &length), "the class of a raw state");
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_SCALER, raw));
    }

    /* format */
    char tag[64] = "unset";
    OK(mojolearn_estimator_model_format(MOJOLEARN_EST_KMEANS, tag, (int64_t)sizeof tag, &length));
    CHECK(strcmp(tag, "mojolearn-kmeans-1") == 0 && length == 18, "KMeans' model format '%s' (%lld bytes), want "
          "'mojolearn-kmeans-1'", tag, (long long)length);
    OK(mojolearn_estimator_model_format(MOJOLEARN_EST_LABELENCODER, tag, (int64_t)sizeof tag, &length));
    CHECK(strcmp(tag, "mojolearn-module-1") == 0 && length == 18, "LabelEncoder's model format '%s' (%lld bytes), "
          "want 'mojolearn-module-1'", tag, (long long)length);
    strcpy(tag, "unset");
    OK(mojolearn_estimator_model_format(MOJOLEARN_EST_RIDGECV, tag, (int64_t)sizeof tag, &length));
    CHECK(strcmp(tag, "mojolearn-meta-1") == 0 && length == 16, "RidgeCV's model format '%s' (%lld bytes), want "
          "'mojolearn-meta-1'", tag, (long long)length);
    strcpy(tag, "unset");
    OK(mojolearn_estimator_model_format(MOJOLEARN_EST_KFOLD, tag, (int64_t)sizeof tag, &length));
    CHECK(length == 0 && tag[0] == '\0', "KFold has no model file: '%s' (%lld bytes)", tag, (long long)length);
    REFUSED(mojolearn_estimator_model_format("NoSuchEstimator", tag, (int64_t)sizeof tag, &length), "an unknown class");

    /* families */
    OK(mojolearn_member_route_check(MOJOLEARN_FAMILY_BIOMED, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
    OK(mojolearn_member_route_check(MOJOLEARN_FAMILY_SIGNAL_SPATIAL, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
    OK(mojolearn_member_route_check(MOJOLEARN_FAMILY_COVARIANCE, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
    /* ABI 13 (lane wire-core; wave 2, lane wire-core2): 62 is NN_SESSION, 63 NN_SEQUENTIAL routed now; the second wave
       (lane integ2): 66 (NN_OPTIM) is routed (lane nn2b2) */
    OK(mojolearn_member_route_check(MOJOLEARN_FAMILY_NN_SEQUENTIAL, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
    OK(mojolearn_member_route_check(MOJOLEARN_FAMILY_NN_OPTIM, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
    /* lane w694: the count is no number typed here (it was 78 and went stale when lanes w550-a17, w550-a4 and w630
       added families 78 .. 80): the generated header's MOJOLEARN_FAMILY_COUNT is pinned to
       core/member_family_count.mojo's MEMBER_FAMILY_COUNT by tools/ops/check_capi_header.py, the one place. What the
       library must agree on: every family the header names is below the count (the highest of this part's), and the
       family numbered MOJOLEARN_FAMILY_COUNT is no family it routes */
    CHECK(MOJOLEARN_FAMILY_COUNT > MOJOLEARN_FAMILY_SINGLE_CELL_DATA && MOJOLEARN_FAMILY_COUNT > MOJOLEARN_FAMILY_NN_OPTIM,
          "MOJOLEARN_FAMILY_COUNT %d is not past the families the header names (SINGLE_CELL_DATA %d)",
          MOJOLEARN_FAMILY_COUNT, MOJOLEARN_FAMILY_SINGLE_CELL_DATA);
    REFUSED(mojolearn_member_route_check(MOJOLEARN_FAMILY_COUNT, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT),
            "the family numbered MOJOLEARN_FAMILY_COUNT");

    /* given y: missing vs given-and-empty */
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_LINEARREGRESSION, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    REFUSED(mojolearn_member_fit(family, state, x, W2C_N, W2C_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                 NULL), "LinearRegression.fit with no y");
    CHECK(strstr(last_error(), "missing 1 required positional argument: 'y'") != NULL, "no y: %s", last_error());
    float empty_y[1] = {0.0f};
    REFUSED(mojolearn_member_fit(family, state, x, W2C_N, W2C_D, MOJOLEARN_DTYPE_F32, empty_y, 0, 1,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL,
                                 NULL, NULL, NULL, NULL, NULL), "LinearRegression.fit with a given empty y");
    CHECK(strstr(last_error(), "missing 1 required positional argument") == NULL,
          "a given empty y was refused as missing: %s", last_error());
    OK(mojolearn_member_free(family, state));

    /* array value: KMeans(n_clusters=2, init=<2 x 3 array>) */
    const char *keys[2] = {"n_clusters", "init"};
    double centers[6] = {-1.0, 0.0, 1.0, 2.0, 3.0, 4.0};
    const double *tuples[2] = {NULL, centers};
    int64_t integers[2] = {2, 6};
    double numbers[2] = {2.0, 3.0}; /* init: 3 columns (the ARRAY encoding's numbers[i]) */
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_ARRAY};
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 2, keys, kinds, numbers, integers, NULL, tuples, &family,
                                     &state));
    int64_t kind = -1, count = -1;
    double number = -1.0;
    if (state != 0) {
        OK(mojolearn_estimator_get_param(state, "init", &kind, &number, &count, NULL, 0, NULL, NULL));
        CHECK(kind == MOJOLEARN_VALUE_ARRAY && count == 6 && number == 3.0, "get_param(init): kind %lld, %lld "
              "elements, *number %g (want ARRAY, 6, 3 columns)", (long long)kind, (long long)count, number);
        OK(mojolearn_member_free(family, state));
    }
    int64_t lent_kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_ARRAY | MOJOLEARN_VALUE_LENT};
    state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 2, keys, lent_kinds, numbers, integers, NULL, tuples,
                                     &family, &state));
    if (state != 0) {
        OK(mojolearn_estimator_get_param(state, "init", &kind, &number, &count, NULL, 0, NULL, NULL));
        CHECK(kind == MOJOLEARN_VALUE_ARRAY && count == 6, "a LENT init answers kind %lld with %lld elements",
              (long long)kind, (long long)count);
        OK(mojolearn_member_free(family, state)); /* `centers` stays alive until here: the LENT rule */
    }
    const char *tol_key[1] = {"tol"};
    int64_t lent_float[1] = {MOJOLEARN_VALUE_FLOAT | MOJOLEARN_VALUE_LENT};
    double tol[1] = {1e-4};
    CHECK(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 1, tol_key, lent_float, tol, NULL, NULL, NULL, &family,
                                        &state) == 2, "the LENT flag on a FLOAT is refused as arguments: %s",
          last_error());
    const char *call_key[1] = {"n_clusters"};
    int64_t callable_kind[1] = {MOJOLEARN_VALUE_CALLABLE};
    const char *call_repr[1] = {"<function pick at 0x0>"};
    state = 0;
    rc = mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 1, call_key, callable_kind, none, NULL, call_repr, NULL,
                                       &family, &state);
    if (rc == 0 && state != 0) {
        /* n_clusters is checked at the parameter's own stage (KMeans: fit): the callable is refused there */
        rc = mojolearn_member_fit(family, state, x, W2C_N, W2C_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32,
                                  NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                  NULL);
        OK(mojolearn_member_free(family, state));
    }
    CHECK(rc == 1 && mojolearn_core_last_error(NULL, 0) > 0, "a CALLABLE n_clusters: rc %lld, the core's refusal in "
          "the parameter's words expected (%s)", (long long)rc, last_error());

    /* the dtype table's numbers (the header is the contract) */
    CHECK(MOJOLEARN_DTYPE_U32 == 9 && MOJOLEARN_DTYPE_I8 == 10 && MOJOLEARN_DTYPE_C64 == 11 && MOJOLEARN_DTYPE_C128 == 12
              && MOJOLEARN_DTYPE_ESTIMATOR == 13 && MOJOLEARN_DTYPE_NONE == 14 && MOJOLEARN_DTYPE_DATETIME_NS == 15,
          "the ONE dtype table");
}

#endif /* MOJOLEARN_SMOKE_W2C_H */

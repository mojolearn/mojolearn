/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_w1c.h: ABI 10's own entries (lane W1C-CAPI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 9.8), part `abi10`
 * of capi_smoke.c (included above its main; uses OK / CHECK / REFUSED / EXPECT_TEXT / last_error and the column words
 * defined there). The wave-1 lanes' own entries are their parts' (save: model files; digest: the training digest):
 *   version      mojolearn_core_version: a length, the text, a short buffer refused with nothing written
 *   used         mojolearn_member_used answers this library's column words; all-NULL refused
 *   clone        an UNFITTED state with the same parameters (its get_param equal; its digest refused unfitted)
 *   items        mojolearn_estimator_get_param_items of a NUMBERS value; an INTEGERS value keeps its kind and exact
 *                elements; a TEXTS value without its texts refused as arguments
 *   refit size   MOJOLEARN_SIZE_FIT_OUTPUT: a fitted StandardScaler asked for fit_transform's width on a 4-column X
 *                answers 4 (the new input), never the last fit's 3
 *   set_params   on a FITTED StandardScaler: served (the fit carried; the state still fitted and transforming)
 *   result       a non-handle attribute refused in words by mojolearn_estimator_result
 *   format       mojolearn_model_format refuses bytes that are no model file, and a negative length as arguments
 * One small part, serial by nature (one library load, a few 8-row fits).
 */
#ifndef MOJOLEARN_SMOKE_W1C_H
#define MOJOLEARN_SMOKE_W1C_H

enum { W1C_N = 8, W1C_D = 3 };

static void smoke_w1c(void) {
    float x[W1C_N * W1C_D], z[W1C_N * W1C_D];
    for (int i = 0; i < W1C_N * W1C_D; i++) x[i] = (float)((i * 7) % 11) - 3.0f;
    int64_t family = -1, state = 0, length = -1;

    /* version */
    OK(mojolearn_core_version(NULL, 0, &length));
    CHECK(length > 0, "mojolearn_core_version: length %lld", (long long)length);
    char version[64] = "unset";
    if (length > 0 && length < (int64_t)sizeof version) {
        OK(mojolearn_core_version(version, length + 1, NULL));
        CHECK((int64_t)strlen(version) == length, "mojolearn_core_version: '%s' is not %lld bytes", version,
              (long long)length);
    }
    char tiny[1] = {'u'};
    if (length > 0) {
        REFUSED(mojolearn_core_version(tiny, 1, NULL), "a version buffer of one byte");
        CHECK(tiny[0] == 'u', "a refused version buffer was written");
    }

    /* citation (2026-12-08): the core's text names the paper's entry, a software entry and THIS library's version */
    int64_t cite_length = -1;
    OK(mojolearn_core_citation(NULL, 0, &cite_length));
    CHECK(cite_length > 0 && cite_length < 8192, "mojolearn_core_citation: length %lld", (long long)cite_length);
    char citation[8192] = "unset";
    if (cite_length > 0 && cite_length < (int64_t)sizeof citation) {
        OK(mojolearn_core_citation(citation, cite_length + 1, NULL));
        CHECK((int64_t)strlen(citation) == cite_length, "mojolearn_core_citation: the text is not %lld bytes",
              (long long)cite_length);
        CHECK(strstr(citation, "@misc{") != NULL, "mojolearn_core_citation: no paper entry");
        CHECK(strstr(citation, "@software{") != NULL, "mojolearn_core_citation: no software entry");
        CHECK(strstr(citation, "https://doi.org/") != NULL, "mojolearn_core_citation: no DOI address");
        CHECK(strstr(citation, version) != NULL, "mojolearn_core_citation: the version '%s' is not in the text", version);
        CHECK(strstr(citation, "@VERSION@") == NULL, "mojolearn_core_citation: a version mark was left unfilled");
        CHECK(strstr(citation, "10.5281/zenodo.22068632") != NULL, "mojolearn_core_citation: no software concept DOI");
        CHECK(strstr(citation, "PUT-THE") == NULL, "mojolearn_core_citation: a placeholder was left in the text");
        REFUSED(mojolearn_core_citation(tiny, 1, NULL), "a citation buffer of one byte");
        CHECK(tiny[0] == 'u', "a refused citation buffer was written");
    }

    /* used */
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    int64_t dev = -9, ven = -9, mod = -9;
    OK(mojolearn_member_used(family, state, &dev, &ven, &mod));
    CHECK(dev == column_device && ven == column_vendor && mod == column_mode,
          "mojolearn_member_used: (%lld, %lld, %lld), the library's column (%lld, %lld, %lld)", (long long)dev,
          (long long)ven, (long long)mod, (long long)column_device, (long long)column_vendor, (long long)column_mode);
    REFUSED(mojolearn_member_used(family, state, NULL, NULL, NULL), "used with every pointer NULL");
    OK(mojolearn_member_free(family, state));

    /* clone: StandardScaler(with_mean=False), fitted; its clone unfitted with the same with_mean */
    const char *wm[1] = {"with_mean"};
    int64_t kb[1] = {MOJOLEARN_VALUE_BOOL};
    double zero[1] = {0.0};
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 1, wm, kb, zero, NULL, NULL, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, x, W1C_N, W1C_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                            0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t cfam = -1, clone = 0, kind = -1;
    double number = -1.0;
    OK(mojolearn_estimator_clone(state, &cfam, &clone));
    CHECK(cfam == family && clone != 0 && clone != state, "clone: family %lld, handle %lld", (long long)cfam,
          (long long)clone);
    OK(mojolearn_estimator_get_param(clone, "with_mean", &kind, &number, NULL, NULL, 0, NULL, NULL));
    CHECK(kind == MOJOLEARN_VALUE_BOOL && number == 0.0, "clone's with_mean: kind %lld, %g", (long long)kind, number);
    char digest[65];
    REFUSED(mojolearn_member_digest(cfam, clone, digest, (int64_t)sizeof digest, NULL), "the clone is unfitted");
    OK(mojolearn_member_free(cfam, clone));

    /* refit size: the fitted state (3 columns) asked for fit_transform on 4 columns */
    int64_t rows = -1, cols = -1, dtype = -9;
    OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_TRANSFORM, MOJOLEARN_SIZE_FIT_OUTPUT, W1C_N, 4, 0, &rows,
                                &cols, &dtype));
    CHECK(rows == W1C_N && cols == 4, "a refit's fit_transform sized %lld x %lld, want %d x 4 (the new input)",
          (long long)rows, (long long)cols, W1C_N);
    (void)dtype;

    /* set_params on the fitted state: the fit is carried, the state still transforms */
    double one[1] = {1.0};
    const char *ws[1] = {"with_std"};
    OK(mojolearn_estimator_set_params(state, 1, ws, kb, one, NULL, NULL, NULL, NULL));
    int64_t features = -1, outputs = -1, classes = -1;
    OK(mojolearn_member_shape(family, state, &features, &outputs, &classes));
    CHECK(features == W1C_D, "set_params of a fitted state lost its fit: features %lld", (long long)features);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, x, W1C_N, W1C_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, z, W1C_N, W1C_D, MOJOLEARN_DTYPE_F32, 0, NULL));

    /* result: a non-handle attribute */
    int64_t result = -1;
    REFUSED(mojolearn_estimator_result(state, "mean_", &result), "mean_ is not handle-valued");
    CHECK(strstr(last_error(), "is not a handle-valued attribute") != NULL, "result refusal: %s", last_error());
    CHECK(result == 0, "a refused result answered handle %lld", (long long)result);
    OK(mojolearn_member_free(family, state));

    /* items: MinMaxScaler(feature_range=(2, 3)) as NUMBERS, then as INTEGERS (exact, its kind kept) */
    const char *fr[1] = {"feature_range"};
    int64_t kn[1] = {MOJOLEARN_VALUE_NUMBERS}, ki[1] = {MOJOLEARN_VALUE_INTEGERS}, len2[1] = {2};
    double range23[2] = {2.0, 3.0};
    int64_t irange[2] = {2, 3};
    const double *t23[1] = {range23};
    const double *ti[1] = {(const double *)(const void *)irange};
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_MINMAXSCALER, 1, fr, kn, zero, len2, NULL, t23, &family, &state));
    double got[4] = {0, 0, 0, 0};
    int64_t count = -1, tlen = -1;
    OK(mojolearn_estimator_get_param_items(state, "feature_range", 0, got, 4, NULL, 0, NULL, 0, &count, &tlen));
    CHECK(count == 2 && got[0] == 2.0 && got[1] == 3.0 && tlen == 0, "feature_range items: %lld [%g, %g] text %lld",
          (long long)count, got[0], got[1], (long long)tlen);
    REFUSED(mojolearn_estimator_get_param_items(state, "feature_range", 0, got, 1, NULL, 0, NULL, 0, &count, NULL),
            "a numbers buffer of one double");
    REFUSED(mojolearn_estimator_get_param_items(state, "feature_range", 0, got, -4, NULL, 0, NULL, 0, &count, NULL),
            "a negative capacity (the order is asked by flags; lane w712a)");
    REFUSED(mojolearn_estimator_get_param_items(state, "feature_range", 1, got, 4, NULL, 0, NULL, 0, &count, NULL),
            "a flag that is none of the entry's");
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_MINMAXSCALER, 1, fr, ki, zero, len2, NULL, ti, &family, &state));
    OK(mojolearn_estimator_get_param(state, "feature_range", &kind, NULL, &count, NULL, 0, NULL, NULL));
    CHECK(kind == MOJOLEARN_VALUE_INTEGERS && count == 2, "an INTEGERS value answered kind %lld, count %lld",
          (long long)kind, (long long)count);
    int64_t exact[2] = {0, 0};
    OK(mojolearn_estimator_get_param_items(state, "feature_range", 0, NULL, 0, exact, 2, NULL, 0, &count, NULL));
    CHECK(exact[0] == 2 && exact[1] == 3, "INTEGERS elements [%lld, %lld]", (long long)exact[0], (long long)exact[1]);
    OK(mojolearn_member_fit(family, state, x, W1C_N, W1C_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                            0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_member_free(family, state));
    /* lane w712a: a matrix value in both orders. KMeans(init=[[1, 2, 3], [4, 5, 6]]) row by row, and column by column
     * with MOJOLEARN_LAYOUT_COLUMN_MAJOR; ProphetForecaster(changepoints=) of four days in two rows, [18050, 18060;
     * 18100, 18110], as days (the strided unit word 4) */
    {
        const char *ik[1] = {"init"}, *ck[1] = {"changepoints"};
        const int64_t ak[1] = {MOJOLEARN_VALUE_ARRAY}, dk[1] = {MOJOLEARN_VALUE_DATETIMES}, six[1] = {6}, four[1] = {4};
        const double three_cols[1] = {3.0}, two_cols[1] = {2.0};
        const double centers[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
        const double *ct[1] = {centers};
        double by_row[6] = {0}, by_col[6] = {0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 1, ik, ak, three_cols, six, NULL, ct, &family, &state));
        OK(mojolearn_estimator_get_param_items(state, "init", 0, by_row, 6, NULL, 0, NULL, 0, &count, NULL));
        CHECK(count == 6 && memcmp(by_row, centers, sizeof centers) == 0, "init row by row: %g, %g, ..", by_row[0], by_row[1]);
        OK(mojolearn_estimator_get_param_items(state, "init", MOJOLEARN_LAYOUT_COLUMN_MAJOR, by_col, 6, NULL, 0, NULL, 0,
                                               &count, NULL));
        CHECK(by_col[0] == 1.0 && by_col[1] == 4.0 && by_col[2] == 2.0 && by_col[3] == 5.0 && by_col[4] == 3.0 &&
                  by_col[5] == 6.0,
              "init column by column: %g %g %g %g %g %g", by_col[0], by_col[1], by_col[2], by_col[3], by_col[4], by_col[5]);
        OK(mojolearn_member_free(family, state));
        const int64_t day = 86400000000000LL;  /* nanoseconds */
        const int64_t ns[4] = {18050 * day, 18060 * day, 18100 * day, 18110 * day};
        const double *nt[1] = {(const double *)(const void *)ns};
        int64_t ticks[4] = {0, 0, 0, 0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_PROPHETFORECASTER, 1, ck, dk, two_cols, four, NULL, nt, &family,
                                         &state));
        OK(mojolearn_estimator_get_param_times(state, "changepoints", 4, 1, 0, ticks, 4, &count));
        CHECK(count == 4 && ticks[0] == 18050 && ticks[1] == 18060 && ticks[2] == 18100 && ticks[3] == 18110,
              "changepoints row by row: %lld %lld %lld %lld", (long long)ticks[0], (long long)ticks[1], (long long)ticks[2],
              (long long)ticks[3]);
        OK(mojolearn_estimator_get_param_times(state, "changepoints", 4, 1, MOJOLEARN_LAYOUT_COLUMN_MAJOR, ticks, 4, &count));
        CHECK(count == 4 && ticks[0] == 18050 && ticks[1] == 18100 && ticks[2] == 18060 && ticks[3] == 18110,
              "changepoints column by column: %lld %lld %lld %lld", (long long)ticks[0], (long long)ticks[1],
              (long long)ticks[2], (long long)ticks[3]);
        /* Julia's own ask, the order and the epoch in one flags word: 1970-01-01 is day 719163 from 0000-12-31, so day
         * 18050 is 737213 and day 18100 is 737263 */
        OK(mojolearn_estimator_get_param_times(state, "changepoints", 4, 1,
                                               MOJOLEARN_LAYOUT_COLUMN_MAJOR | MOJOLEARN_STRIDED_EPOCH_RATA_DIE, ticks, 4,
                                               &count));
        CHECK(ticks[0] == 737213 && ticks[1] == 737263, "changepoints from 0000-12-31: %lld, %lld",
              (long long)ticks[0], (long long)ticks[1]);
        REFUSED(mojolearn_estimator_get_param_times(state, "changepoints", 4, 1, 0, ticks, -4, &count),
                "a negative capacity of ticks");
        OK(mojolearn_member_free(family, state));
    }
    /* a TEXTS value with no texts: the library refuses the arguments (2) */
    int64_t kt[1] = {MOJOLEARN_VALUE_TEXTS};
    int64_t rc = mojolearn_estimator_new_named(MOJOLEARN_EST_MINMAXSCALER, 1, fr, kt, zero, len2, NULL, NULL, &family,
                                               &state);
    CHECK(rc == 2, "a TEXTS value without texts returned %lld (want 2): %s", (long long)rc, last_error());

    /* format: no model file; a negative length */
    const char junk[8] = "notazip";
    REFUSED(mojolearn_model_format(junk, (int64_t)sizeof junk, NULL, 0, &length), "bytes that are no model file");
    rc = mojolearn_model_format(junk, -1, NULL, 0, &length);
    CHECK(rc == 2, "mojolearn_model_format with length -1 returned %lld (want 2)", (long long)rc);

    /* sparse (lane w712, mojolearn_sparse_write): [5 0 6; 0 7 0] as the 0-based float32 CSR the core answers, written as
     * a 1-based float64 CSC (Julia's own form); an index past the shape is refused */
    const float sv[3] = {5.0f, 6.0f, 7.0f};
    int64_t sc[3] = {0, 2, 1};
    const int64_t so[3] = {0, 2, 3};
    double dv[3] = {0, 0, 0};
    int64_t di[3] = {0, 0, 0}, dp[4] = {0, 0, 0, 0}, stored = -1;
    mojolearn_sparse src = {MOJOLEARN_SPARSE_CSR, 2, 3, 3, sv, MOJOLEARN_DTYPE_F32, sc, MOJOLEARN_DTYPE_I64, so,
                            MOJOLEARN_DTYPE_I64, 0, 0};
    mojolearn_sparse dst = {MOJOLEARN_SPARSE_CSC, 2, 3, 3, dv, MOJOLEARN_DTYPE_F64, di, MOJOLEARN_DTYPE_I64, dp,
                            MOJOLEARN_DTYPE_I64, MOJOLEARN_SPARSE_ONE_BASED, 0};
    OK(mojolearn_sparse_write(&src, &dst, 0, &stored));
    CHECK(stored == 3 && dp[0] == 1 && dp[1] == 2 && dp[2] == 3 && dp[3] == 4 && di[0] == 1 && di[1] == 2 && di[2] == 1 &&
              dv[0] == 5.0 && dv[1] == 7.0 && dv[2] == 6.0,
          "sparse_write: %lld stored, offsets %lld %lld %lld %lld, rows %lld %lld %lld, values %g %g %g",
          (long long)stored, (long long)dp[0], (long long)dp[1], (long long)dp[2], (long long)dp[3], (long long)di[0],
          (long long)di[1], (long long)di[2], dv[0], dv[1], dv[2]);
    sc[1] = 3;
    REFUSED(mojolearn_sparse_write(&src, &dst, 0, &stored), "a column index past the matrix's three columns");
}

#endif /* MOJOLEARN_SMOKE_W1C_H */

/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3gbdt.h: THE GRADIENT-BOOSTING FAMILY FROM PLAIN C (lane M-GBDT, pass 3 wave 1, 2026-12-06; deciding test of
 * docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row M-GBDT). Included by capi/tests/capi_smoke.c after its helpers (OK, CHECK,
 * REFUSED, EXPECT_TEXT, last_error, digest_or_refused and the conformance arrays of conformance.h), just before
 * `int main`; run by `smoke_p3gbdt()` from main (WIRING LINES of the lane's RESULT).
 *
 *   1. the five by name, each with non-default values, fitted on the shared conformance fixture (12 rows x 3), every
 *      served method called, the fitted attributes read, the digest of two equal fits equal (an identical library):
 *      GradientBoosting(loss='RMSE', n_estimators=20, max_depth=3), GradientBoostingClassifier(n_estimators=20,
 *      max_depth=3) on numeric labels, GradientBoostingRegressor(n_estimators=20), OrderedRMSE(n_estimators=10,
 *      max_depth=3) with its `permutation` fit keyword, ExperimentalTwoLevelFeatureFreq(sources=(0, 1)) (constructed;
 *      its fit needs dense category codes the fixture lacks: its S2 refusal is checked);
 *   2. EVERY RULE GROUP of ~/mojolearn-evidence/briefs-20261205/afam1-c-gbdt-rules.md (R1-R36) refused at
 *      GradientBoosting's construction with its exact text (the door's literal, bindings/trees_public_gbdt_fit_door.mojo
 *      line beside each), and the adapters' at their fit (R3 for GradientBoostingClassifier, S3 for the regressor);
 *   3. the other libraries' names (S4): eta accepted, max_bin refused naming border_count (needs the SHARED NEED of
 *      the lane's RESULT wired: member_host_new_named calls core/gbdt_schema.mojo gbdt_schema_names);
 *   4. OrderedRMSE without its permutation refused in Python's words.
 * Expectations are the Python source's texts (file:line) or properties, never invented numbers. Every output is asked
 * as float64. On a GPU library the same cases run on the GPU route; the L40S digests are compared with the host's by
 * the orchestrator (RUN OWED).
 */

#define P3GBDT_N MOJOLEARN_CONFORMANCE_ROWS
#define P3GBDT_D MOJOLEARN_CONFORMANCE_COLS
#define P3GBDT_T MOJOLEARN_VALUE_TEXT
#define P3GBDT_F MOJOLEARN_VALUE_FLOAT
#define P3GBDT_I MOJOLEARN_VALUE_INT
#define P3GBDT_B MOJOLEARN_VALUE_BOOL
#define P3GBDT_U MOJOLEARN_VALUE_NUMBERS

typedef struct {
    const char *key;
    int64_t kind;
    double number;
    const char *text;
    int64_t count;
    double tuple[12];
} p3gbdt_value;

typedef struct {
    int n;
    p3gbdt_value v[3];
    const char *text;
} p3gbdt_rule;

static void p3gbdt_arrays(int n, const p3gbdt_value *v, const char **keys, int64_t *kinds, double *numbers,
                          int64_t *integers, const char **texts, const double **tuples) {
    for (int i = 0; i < n; i++) {
        keys[i] = v[i].key;
        kinds[i] = v[i].kind;
        numbers[i] = v[i].number;
        integers[i] = v[i].kind == P3GBDT_U ? v[i].count : (int64_t)v[i].number;
        texts[i] = v[i].text;
        tuples[i] = v[i].tuple;
    }
}

static int64_t p3gbdt_new(const char *est, int n, const p3gbdt_value *v, int64_t *family, int64_t *state) {
    const char *keys[4];
    int64_t kinds[4], integers[4];
    double numbers[4];
    const char *texts[4];
    const double *tuples[4];
    p3gbdt_arrays(n, v, keys, kinds, numbers, integers, texts, tuples);
    return mojolearn_estimator_new_named(est, n, keys, kinds, numbers, integers, texts, tuples, family, state);
}

/* fit on the fixture: y float64 (targets or numeric labels), with up to one fit keyword */
static int64_t p3gbdt_fit(int64_t family, int64_t state, const double *y, int64_t classes, int nk,
                          const p3gbdt_value *kw) {
    const char *keys[2];
    int64_t kinds[2], integers[2];
    double numbers[2];
    const char *texts[2];
    const double *tuples[2];
    if (nk > 0) p3gbdt_arrays(nk, kw, keys, kinds, numbers, integers, texts, tuples);
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3GBDT_N, P3GBDT_D, MOJOLEARN_DTYPE_F32,
                                y, P3GBDT_N, 1, MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F32, classes, 0, 0, NULL,
                                0, 0, 0, nk, nk ? keys : NULL, nk ? kinds : NULL, nk ? numbers : NULL,
                                nk ? integers : NULL, nk ? texts : NULL, nk ? tuples : NULL);
}

static int64_t p3gbdt_cols(int64_t family, int64_t state, int64_t op, const char *what) {
    int64_t cols = -1, dtype = -2;
    OK(mojolearn_member_outputs(family, state, op, 0, 0, P3GBDT_D, 0, NULL, &cols, &dtype));
    CHECK(cols >= 1 && cols <= 8, "%s: %lld output columns", what, (long long)cols);
    return cols >= 1 && cols <= 8 ? cols : 1;
}

static void p3gbdt_finite(const char *what, const double *v, int64_t count) {
    for (int64_t i = 0; i < count; i++) CHECK(isfinite(v[i]), "%s[%lld] = %g", what, (long long)i, v[i]);
}

/* predict (and predict_proba when `proba`) over the fixture, finite; the digest into `text` */
static void p3gbdt_predicts(const char *est, int64_t family, int64_t state, int proba, char *text) {
    double out[P3GBDT_N * 8];
    int64_t pc = p3gbdt_cols(family, state, MOJOLEARN_OP_PREDICT, est);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, P3GBDT_N, P3GBDT_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, out, P3GBDT_N, pc, MOJOLEARN_DTYPE_F64, 0,
                             NULL));
    p3gbdt_finite(est, out, P3GBDT_N * pc);
    if (proba) {
        int64_t qc = p3gbdt_cols(family, state, MOJOLEARN_OP_PREDICT_PROBA, est);
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, MOJOLEARN_CONFORMANCE_X, P3GBDT_N,
                                 P3GBDT_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, out, P3GBDT_N, qc,
                                 MOJOLEARN_DTYPE_F64, 0, NULL));
        for (int i = 0; i < P3GBDT_N; i++) {
            double sum = 0.0;
            for (int j = 0; j < qc; j++) sum += out[i * qc + j];
            CHECK(fabs(sum - 1.0) <= 1e-5, "%s.predict_proba row %d sums to %g", est, i, sum);
        }
    }
    text[0] = '\0';
    int served = digest_or_refused(est, family, state, text);
    printf("capi_smoke: p3gbdt digest %s %s\n", est, served ? text : "refused");
}

/* two equal fits of one estimator by name give one digest (an identical library; "" for a refused digest) */
static void p3gbdt_twice(const char *est, int n, const p3gbdt_value *v, const double *y, int64_t classes, int nk,
                         const p3gbdt_value *kw, int proba) {
    char first[80], second[80];
    for (int round = 0; round < 2; round++) {
        int64_t family = -1, state = 0;
        OK(p3gbdt_new(est, n, v, &family, &state));
        if (state == 0) return;
        OK(p3gbdt_fit(family, state, y, classes, nk, kw));
        p3gbdt_predicts(est, family, state, proba, round == 0 ? first : second);
        double nf = NAN;
        int64_t r = 0, c = 0, t = -1, nfi = -1;
        OK(mojolearn_estimator_attribute(est, state, "n_features_in_", &nfi, (int64_t)sizeof nfi, -1, &r, &c, &t));
        CHECK(nfi == P3GBDT_D, "%s.n_features_in_ = %lld", est, (long long)nfi);
        (void)nf;
        OK(mojolearn_member_free(family, state));
    }
    CHECK(strcmp(first, second) == 0, "%s: two equal fits gave the digests %s and %s", est, first, second);
}

static void p3gbdt_rules(void) {
    /* every text: bindings/trees_public_gbdt_fit_door.mojo at the line named (afam1-c-gbdt-rules.md R1-R36) */
    static const p3gbdt_rule rules[] = {
        {1, {{"loss", P3GBDT_T, 0, "Nope"}}, /* R1 :1855 */
         "mojolearn: loss must be one of ('MultiClass', 'MultiClassOneVsAll', 'RMSE', 'Logloss', 'CrossEntropy', 'Quantile', 'MAE', 'LogLinQuantile', 'MAPE', 'Poisson', 'Lq', 'Expectile', 'Tweedie', 'Huber', 'QueryRMSE', 'PairLogit', 'YetiRank', 'MultiRMSE', 'lambdarank', 'rank_xendcg', 'QuerySoftMax'), got 'Nope'"},
        {1, {{"loss", P3GBDT_T, 0, "Lq"}}, /* R2 :1858 */
         "mojolearn: Lq requires loss_q= (CatBoost's 'q', which it makes mandatory)"},
        {1, {{"reg_alpha", P3GBDT_F, -1.0, NULL}}, /* R3 :1866 */
         "mojolearn: reg_alpha must be a finite nonnegative number or None, got -1.0"},
        {1, {{"max_delta_step", P3GBDT_F, 1e39, NULL}}, /* R4 :1867 */
         "mojolearn: max_delta_step must be a finite number or None, got 1e+39"},
        {1, {{"monotone_penalty", P3GBDT_F, -1.0, NULL}}, /* R5 :1868 */
         "mojolearn: monotone_penalty must be a finite nonnegative number or None, got -1.0"},
        {1, {{"monotone_constraints", P3GBDT_T, 0, "(2,0)"}}, /* R6 :359 */
         "mojolearn: monotone_constraints entries must be -1, 0 or 1, got 2"},
        {2, {{"loss", P3GBDT_T, 0, "MAE"}, {"reg_alpha", P3GBDT_F, 1.0, NULL}}, /* R7 :1874 */
         "mojolearn: monotone_constraints, interaction_constraints, reg_alpha and max_delta_step support loss 'RMSE', 'Logloss' and 'CrossEntropy', got loss='MAE'"},
        {1, {{"bootstrap_type", P3GBDT_T, 0, "Nope"}}, /* R8 :1893 */
         "mojolearn: bootstrap_type must be one of ('Bayesian', 'Bernoulli', 'Poisson', 'No'), got 'Nope'"},
        {1, {{"subsample", P3GBDT_F, 0.5, NULL}}, /* R9 :1897 */
         "mojolearn: the default bootstrap_type='Bayesian' (CatBoost's GPU default, bootstrap_options.h:18) does not support subsample; pass bootstrap_type='Bernoulli' or 'Poisson' with it"},
        {2, {{"bagging_temperature", P3GBDT_F, 2.0, NULL}, {"bootstrap_type", P3GBDT_T, 0, "Bernoulli"}}, /* R10 :1904 */
         "mojolearn: bagging_temperature is read only by bootstrap_type='Bayesian'; with bootstrap_type='Bernoulli' it would be ignored, so it is refused"},
        {2, {{"subsample", P3GBDT_F, 0.5, NULL}, {"bootstrap_type", P3GBDT_T, 0, "No"}}, /* R11 :1908 */
         "mojolearn: subsample is read only by bootstrap_type='Bernoulli' or 'Poisson'; with bootstrap_type='No' it would be ignored, so it is refused"},
        {1, {{"leaf_estimation_method", P3GBDT_T, 0, "Nope"}}, /* R12 :1913 */
         "mojolearn: leaf_estimation_method must be one of ('Gradient', 'Newton', 'Exact', 'Simple'), got 'Nope'"},
        {1, {{"grow_policy", P3GBDT_T, 0, "Region"}}, /* R13 :1916 */
         "NotImplementedError: mojolearn: grow_policy='Region' is EGrowPolicy::Region, which no lane implements (greedy_search_helper.cpp:325-350); reachable values are ('SymmetricTree', 'Depthwise', 'Lossguide')"},
        {1, {{"grow_policy", P3GBDT_T, 0, "Nope"}}, /* R14 :1920 */
         "mojolearn: grow_policy must be one of ('SymmetricTree', 'Depthwise', 'Lossguide'), got 'Nope'"},
        {1, {{"feature_fraction", P3GBDT_F, 0.0, NULL}}, /* R15 :1924 */
         "mojolearn: feature_fraction must be finite and in (0, 1]"},
        {2, {{"feature_fraction", P3GBDT_F, 0.5, NULL}, {"cat_features", P3GBDT_U, 0, NULL, 1, {0.0}}}, /* R16 :1928 */
         "NotImplementedError: mojolearn: feature_fraction < 1 requires numeric features; categorical, one-hot and CTR features are unsupported"},
        {1, {{"min_split_gain", P3GBDT_F, 1.0, NULL}}, /* R17 :1937 */
         "mojolearn: min_split_gain is only supported for Depthwise and Lossguide"},
        {2, {{"loss", P3GBDT_T, 0, "QueryRMSE"}, {"grow_policy", P3GBDT_T, 0, "Depthwise"}}, /* R18 :1944 */
         "NotImplementedError: mojolearn: Error: optimization scheme is not supported for GPU learning Loss=QueryRMSE;OptimizationScheme=Depthwise supported non-symmetric objectives: ['CrossEntropy', 'Expectile', 'Huber', 'LogLinQuantile', 'Logloss', 'MAE', 'MAPE', 'Poisson', 'Quantile', 'RMSE', 'Tweedie', 'lambdarank', 'rank_xendcg']"},
        {1, {{"max_depth", P3GBDT_I, 17, NULL}}, /* R19 :1957 */
         "mojolearn: max_depth must be in 0..16 (CatBoost's maximum tree depth), got 17"},
        {1, {{"max_leaves", P3GBDT_I, 8, NULL}}, /* R20 :1964 */
         "mojolearn: max_leaves option works only with lossguide tree growing (catboost_options.cpp:998); under grow_policy='SymmetricTree' CatBoost pins it to 2 ** max_depth == 64, got 8"},
        {1, {{"min_data_in_leaf", P3GBDT_I, 5, NULL}}, /* R21 :1976 */
         "mojolearn: min_data_in_leaf=5 does nothing under grow_policy='SymmetricTree' -- CatBoost's IsTerminalLeaf tests the leaf size only for Depthwise and Lossguide (greedy_search_helper.cpp:685) and discards the value on oblivious trees. Use a non-symmetric grow_policy or leave it at 1."},
        {1, {{"score_function", P3GBDT_T, 0, "SolarL2"}}, /* R22 :1989 */
         "NotImplementedError: mojolearn: score_function='SolarL2' is not honored here -- the greedy searcher this implementation runs has no SolarL2 arm and falls through to Cosine (greedy_search_helper.mojo:3134-3162), so the fit would silently be a Cosine fit. Its calcer exists only on the pointwise searcher (pointwise_scores.mojo:1569). Reachable values are ('Cosine', 'L2', 'NewtonCosine', 'NewtonL2')."},
        {1, {{"min_child_hessian", P3GBDT_F, 1.0, NULL}}, /* R23 :2000 */
         "mojolearn: min_child_hessian requires Depthwise or Lossguide"},
        {1, {{"nan_mode", P3GBDT_T, 0, "Nope"}}, /* R24 :2008 */
         "mojolearn: nan_mode must be one of ('Min', 'Max', 'Forbidden'), got 'Nope'"},
        {1, {{"feature_border_type", P3GBDT_T, 0, "Nope"}}, /* R25 :2011 */
         "mojolearn: feature_border_type must be one of ('GreedyLogSum', 'Median', 'Uniform', 'UniformAndQuantiles', 'MaxLogSum', 'MinEntropy', 'GreedyMinEntropy'), got 'Nope'"},
        {2, {{"use_pointwise_searcher", P3GBDT_B, 1, NULL}, {"grow_policy", P3GBDT_T, 0, "Depthwise"}}, /* R26 RUN:126 */
         "mojolearn: use_pointwise_searcher=True is an OBLIVIOUS searcher; grow_policy='Depthwise' requires the greedy subsets searcher"},
        {1, {{"border_build_max_samples", P3GBDT_I, -1, NULL}}, /* R27 :2022 */
         "mojolearn: border_build_max_samples must be >= 0 (0 means every row), got -1"},
        {1, {{"class_weights", P3GBDT_U, 0, NULL, 2, {1.0, 2.0}}}, /* R28 :2037 */
         "mojolearn: class_weights is not accepted with loss='RMSE', which has no class structure to weight"},
        {1, {{"boosting_type", P3GBDT_T, 0, "Nope"}}, /* R29 :2043 */
         "mojolearn: boosting_type must be one of ('Plain', 'Ordered') or None, got 'Nope'"},
        {2, {{"boosting_type", P3GBDT_T, 0, "Ordered"}, {"grow_policy", P3GBDT_T, 0, "Depthwise"}}, /* R30 RUN:77 */
         "mojolearn: Ordered boosting is not supported for nonsymmetric trees. (catboost_options.cpp:757-759)"},
        {1, {{"fold_len_multiplier", P3GBDT_F, 1.0, NULL}}, /* R31 :2061 */
         "mojolearn: fold len multiplier should be greater than 1, got 1.0"},
        {1, {{"fold_permutation_block", P3GBDT_I, 300, NULL}}, /* R32 :2064 */
         "mojolearn: fold_permutation_block must be an integer in 0..256 or None, got 300"},
        {2, {{"boosting_type", P3GBDT_T, 0, "Plain"}, {"fold_len_multiplier", P3GBDT_F, 3.0, NULL}}, /* R33 :2070 */
         "mojolearn: fold_len_multiplier and fold_permutation_block are read only by Ordered boosting (dynamic_boosting.h:115-223); with boosting_type='Plain' they would be accepted and ignored"},
        {2, {{"boosting_type", P3GBDT_T, 0, "Plain"}, {"permutation_count", P3GBDT_I, 2, NULL}}, /* R34 :2082 */
         "mojolearn: permutation_count is read only by the categorical path (doc_parallel_dataset_builder.cpp:190-262) and by Ordered boosting; with no cat_features it would be accepted and ignored. Pass cat_features= or leave it unset."},
        {1, {{"max_ctr_complexity", P3GBDT_I, 2, NULL}}, /* R35 :2097 */
         "mojolearn: max_ctr_complexity is read only by the categorical path (it combines categorical features); with no cat_features it would be accepted and ignored. Pass cat_features= or leave it unset."},
        {1, {{"monotone_constraints_method", P3GBDT_T, 0, "intermediate"}}, /* R36 :1771 */
         "NotImplementedError: mojolearn: monotone_constraints_method='intermediate' is not implemented; use 'basic' (each split's two sides are bounded by their mid-point, XGBoost's method and LightGBM's 'basic')"},
        {1, {{"scale_pos_weight", P3GBDT_F, 2.0, NULL}}, /* R36 :1788 */
         "mojolearn: scale_pos_weight weights the positive class of a binary classification and requires loss='Logloss', got loss='RMSE'"},
        {2, {{"reg_alpha", P3GBDT_F, 1.0, NULL}, {"grow_policy", P3GBDT_T, 0, "SymmetricTree"}}, /* R36 :1797 */
         "mojolearn: monotone_constraints, interaction_constraints, reg_alpha and max_delta_step require grow_policy='Depthwise' or 'Lossguide' (the constrained learner chooses one split per leaf); got grow_policy='SymmetricTree'. Leave grow_policy unset (None resolves to 'Depthwise' with these parameters)"},
    };
    for (size_t i = 0; i < sizeof rules / sizeof rules[0]; i++) {
        int64_t family = -1, state = 0;
        REFUSED(p3gbdt_new("GradientBoosting", rules[i].n, rules[i].v, &family, &state), rules[i].v[0].key);
        EXPECT_TEXT(rules[i].text);
        if (state != 0) OK(mojolearn_member_free(family, state));
    }
}

/* ---- audit lane AUDIT-P3-M-GBDT: the methods, attributes and forms the audit served or fixed. Expectations from the
 * Python source (file:line) or properties, never from our own output. */

/* the fitted state's int64 / int32 block `block` as words (NULL when it has none) */
static void *p3gbdt_block(int64_t family, int64_t state, int64_t block, int64_t *count, int64_t width) {
    int64_t rows = 0, cols = 0, dtype = -1;
    *count = 0;
    if (mojolearn_member_export(family, state, block, 0, NULL, 0, &rows, &cols, &dtype, NULL, NULL) != 0) return NULL;
    int64_t n = rows * cols;
    void *words = calloc((size_t)(n > 0 ? n : 1) + 1, (size_t)width);
    if (words == NULL) return NULL;
    if (n > 0 && mojolearn_member_export(family, state, block, 0, words, n * width, &rows, &cols, &dtype, NULL,
                                         NULL) != 0) {
        free(words);
        return NULL;
    }
    *count = n;
    return words;
}

/* HostGBDT by name from a fitted GradientBoosting's own model text (block FAMILY, its byte count SCALARS[7]) and its
 * category map `map_text` (NULL: none): its predict equals the model's on the CPU column (HostGBDT is the CPU copy of
 * a saved model, bindings/mojolearn/_gbdt_host.py; the same entry's XG_PREDICT, core/member_route_rows_p3gbdt.mojo);
 * n_trees is the tree count. A GPU library refuses HostGBDT in words (its route row): the case is then skipped. */
static void p3gbdt_host_copy(int64_t family, int64_t state, const char *map_text, int64_t trees, int map_as_array,
                             const double *map_array, int64_t map_count) {
    int64_t n_words = 0, n_scalars = 0;
    int32_t *words = (int32_t *)p3gbdt_block(family, state, MOJOLEARN_BLOCK_FAMILY, &n_words, 4);
    double *scalars = (double *)p3gbdt_block(family, state, MOJOLEARN_BLOCK_SCALARS, &n_scalars, 8);
    CHECK(words != NULL && scalars != NULL && n_scalars == 9, "GradientBoosting model text / scalars blocks");
    if (words == NULL || scalars == NULL || n_scalars != 9) {
        free(words);
        free(scalars);
        return;
    }
    int64_t nbytes = (int64_t)scalars[7];
    ((char *)words)[nbytes] = '\0';
    const char *keys[6] = {"loss", "text", "n_features_in", "approx_dim", "estimator", "category_map"};
    int64_t kinds[6] = {P3GBDT_T, P3GBDT_T, P3GBDT_I, P3GBDT_I, P3GBDT_T, P3GBDT_T};
    double numbers[6] = {0, 0, (double)P3GBDT_D, 1.0, 0, 0};
    int64_t integers[6] = {0, 0, P3GBDT_D, 1, 0, map_as_array ? map_count : 0};
    const char *texts[6] = {"RMSE", (const char *)words, NULL, NULL, "GradientBoosting", map_text};
    const double *tuples[6] = {NULL, NULL, NULL, NULL, NULL, map_as_array ? map_array : NULL};
    /* map_as_array 1: a float64 ARRAY vector; 2: an INTEGERS vector (ABI 10 decision (c): `map_array` then points at
     * the map's int64 words, numbers[5] its column count 0), read whole by core/gbdt_schema.mojo
     * `_category_map_words` (sfix-gbdt) */
    if (map_as_array) kinds[5] = map_as_array == 2 ? MOJOLEARN_VALUE_INTEGERS : MOJOLEARN_VALUE_ARRAY;
    int n = (map_text != NULL || map_as_array) ? 6 : 5;
    int64_t hfam = -1, host = 0;
    int64_t rc = mojolearn_estimator_new_named("HostGBDT", n, keys, kinds, numbers, integers, texts, tuples, &hfam,
                                               &host);
    if (map_as_array == 1) {
        /* a map's keys are 64-bit words above 2**53 (gbdt/data/category_map.mojo THE KEY): a float64 array cannot
         * carry them; refused in words naming the text form, never rounded (core/gbdt_schema.mojo
         * `_category_map_words`) */
        CHECK(rc != 0, "HostGBDT with a float64 category_map was not refused");
        if (rc != 0)
            CHECK(strstr(last_error(), "give category_map as text") != NULL
                      || strstr(last_error(), "HostGBDT is CPU inference") != NULL,
                  "HostGBDT map refusal: %s", last_error());
        if (rc == 0 && host != 0) OK(mojolearn_member_free(hfam, host));
    } else if (rc != 0 && strstr(last_error(), "HostGBDT is CPU inference") != NULL) {
        printf("capi_smoke: p3gbdt HostGBDT skipped on this GPU library: %s\n", last_error());
    } else {
        OK(rc);
        if (rc == 0 && host != 0) {
            double a[P3GBDT_N], b[P3GBDT_N];
            OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, P3GBDT_N, P3GBDT_D,
                                     MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, a, P3GBDT_N, 1,
                                     MOJOLEARN_DTYPE_F64, 0, NULL));
            OK(mojolearn_member_call(hfam, host, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, P3GBDT_N, P3GBDT_D,
                                     MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, b, P3GBDT_N, 1,
                                     MOJOLEARN_DTYPE_F64, 0, NULL));
            for (int i = 0; i < P3GBDT_N; i++)
                CHECK(a[i] == b[i], "HostGBDT copy predicts %.17g, the model %.17g (row %d)", b[i], a[i], i);
            int64_t r = 0, c = 0, t = -1, count = -1;
            OK(mojolearn_estimator_attribute("HostGBDT", host, "n_trees", &count, (int64_t)sizeof count, -1, &r, &c,
                                             &t));
            CHECK(count == trees, "HostGBDT.n_trees = %lld, the model has %lld trees", (long long)count,
                  (long long)trees);
            OK(mojolearn_member_free(hfam, host));
        }
    }
    free(words);
    free(scalars);
}

static void p3gbdt_audit(const double *targets, const double *labels) {
    /* R32 by the value's KIND: a FLOAT 2.0 is refused as the door refuses a float (DOOR:2063 isinstance(block,
     * Integral); repr(2.0) == '2.0') */
    {
        int64_t family = -1, state = 0;
        p3gbdt_value block[1] = {{"fold_permutation_block", P3GBDT_F, 2.0, NULL}};
        REFUSED(p3gbdt_new("GradientBoosting", 1, block, &family, &state), "fold_permutation_block=2.0");
        EXPECT_TEXT("mojolearn: fold_permutation_block must be an integer in 0..256 or None, got 2.0");
        if (state != 0) OK(mojolearn_member_free(family, state));
    }
    /* ExperimentalTwoLevelFeatureFreq's learning_rate is read by the FIT (float(), bindings/member_gbdt_boundary_door
     * .mojo:161 `_real_setting`): constructed as given, refused at the fit in float()'s words */
    {
        int64_t family = -1, state = 0;
        p3gbdt_value fast[2] = {{"sources", P3GBDT_U, 0, NULL, 2, {0.0, 1.0}}, {"learning_rate", P3GBDT_T, 0, "fast"}};
        OK(p3gbdt_new("ExperimentalTwoLevelFeatureFreq", 2, fast, &family, &state));
        if (state != 0) {
            REFUSED(p3gbdt_fit(family, state, targets, 0, 0, NULL), "FeatureFreq learning_rate='fast'");
            EXPECT_TEXT("ValueError: could not convert string to float: 'fast'");
            OK(mojolearn_member_free(family, state));
        }
    }
    /* GradientBoosting(loss='Logloss'): predict_classes (query 0: flags 1) is the argmax of predict_proba, ties to the
     * first class (bindings/mojolearn/ensemble.py:1219-1222); the tree inspections (query 1, 2: flags 2, 3) give one
     * count per tree, each 2 ** depth for a symmetric tree (core/trees_gbdt_metadata.mojo `1 << size`, depth <= 3),
     * and one leaf value per leaf (dim 1); before the fit they are refused in the door's words
     * (bindings/trees_public_gbdt_door.mojo:354) */
    {
        int64_t family = -1, state = 0;
        p3gbdt_value logloss[3] = {{"loss", P3GBDT_T, 0, "Logloss"}, {"n_estimators", P3GBDT_I, 20, NULL},
                                   {"max_depth", P3GBDT_I, 3, NULL}};
        OK(p3gbdt_new("GradientBoosting", 3, logloss, &family, &state));
        if (state != 0) {
            int64_t result = 0;
            REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, 0, NULL, 0, 0, 0,
                                                NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                                                NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 2, NULL, &result),
                    "get_tree_leaf_counts before fit");
            EXPECT_TEXT("NotFittedError: mojolearn: tree inspection before fit(): this member is not fitted yet");
            OK(p3gbdt_fit(family, state, labels, 0, 0, NULL));
            double proba[P3GBDT_N * 2], classes[P3GBDT_N];
            OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, MOJOLEARN_CONFORMANCE_X, P3GBDT_N,
                                     P3GBDT_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, proba, P3GBDT_N, 2,
                                     MOJOLEARN_DTYPE_F64, 0, NULL));
            OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, P3GBDT_N, P3GBDT_D,
                                     MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, classes, P3GBDT_N, 1,
                                     MOJOLEARN_DTYPE_F64, 1, NULL));
            for (int i = 0; i < P3GBDT_N; i++) {
                double want = proba[2 * i + 1] > proba[2 * i] ? 1.0 : 0.0;
                CHECK(classes[i] == want, "predict_classes row %d = %g, argmax of predict_proba %g", i, classes[i],
                      want);
            }
            int64_t rows = 0, cols = 0, dtype = -1, total = 0;
            int64_t counts[64];
            result = 0;
            OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, 0,
                                           0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                           NULL, 0, NULL, NULL, NULL, NULL, 2, NULL, &result));
            if (result != 0) {
                OK(mojolearn_result_get(result, "leaf_counts", counts, (int64_t)sizeof counts, MOJOLEARN_DTYPE_I64,
                                        &rows, &cols, &dtype));
                /* a result field's *cols is 0 for a vector, its *rows the element count (capi/mojolearn_core.h
                 * mojolearn_result_get; core/member_result.mojo `member_result_array` rank 1): the count is rows */
                int64_t n_counts = cols > 0 ? rows * cols : rows;
                CHECK(n_counts == 20, "get_tree_leaf_counts: %lld counts for 20 trees", (long long)n_counts);
                for (int64_t t = 0; t < n_counts && t < 64; t++) {
                    CHECK(counts[t] == 1 || counts[t] == 2 || counts[t] == 4 || counts[t] == 8,
                          "tree %lld has %lld leaves", (long long)t, (long long)counts[t]);
                    total += counts[t];
                }
                OK(mojolearn_result_free(result));
            }
            result = 0;
            OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, 0,
                                           0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                           NULL, 0, NULL, NULL, NULL, NULL, 3, NULL, &result));
            if (result != 0) {
                OK(mojolearn_result_get(result, "leaf_values", NULL, 0, -1, &rows, &cols, &dtype));
                int64_t n_values = cols > 0 ? rows * cols : rows;  /* a vector: *cols 0 (as leaf_counts above) */
                CHECK(n_values == total, "get_leaf_values: %lld values for %lld leaves", (long long)n_values,
                      (long long)total);
                OK(mojolearn_result_free(result));
            }
            OK(mojolearn_member_free(family, state));
        }
    }
    /* predict_classes of an RMSE model: refused in the door's words (gbdt/gbdt_member.mojo `_booster_classes`,
     * moved from the door's `gbdt_predict_classes`), as for OrderedRMSE, whose loss is RMSE */
    {
        int64_t family = -1, state = 0;
        p3gbdt_value rmse[2] = {{"n_estimators", P3GBDT_I, 5, NULL}, {"max_depth", P3GBDT_I, 2, NULL}};
        OK(p3gbdt_new("GradientBoosting", 2, rmse, &family, &state));
        if (state != 0) {
            OK(p3gbdt_fit(family, state, targets, 0, 0, NULL));
            double classes[P3GBDT_N];
            REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, P3GBDT_N,
                                          P3GBDT_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, classes, P3GBDT_N,
                                          1, MOJOLEARN_DTYPE_F64, 1, NULL),
                    "predict_classes of an RMSE model");
            EXPECT_TEXT("mojolearn: predict_classes needs a classification loss; this model was fitted with 'RMSE'.");
            /* the CPU copy of this model by name (kind word 6, imported through the member's one import body) */
            p3gbdt_host_copy(family, state, NULL, 5, 0, NULL, 0);
            OK(mojolearn_member_free(family, state));
        }
    }
    /* a categorical model's CPU copy: its category map handed EXACTLY as text (each int64 word in decimal), the
     * float64 array form refused; the copy predicts what the model predicts (the map codes X's raw values) */
    {
        int64_t family = -1, state = 0;
        p3gbdt_value cat[3] = {{"n_estimators", P3GBDT_I, 5, NULL}, {"max_depth", P3GBDT_I, 2, NULL},
                               {"cat_features", P3GBDT_U, 0, NULL, 1, {0.0}}};
        OK(p3gbdt_new("GradientBoosting", 3, cat, &family, &state));
        if (state != 0) {
            OK(p3gbdt_fit(family, state, targets, 0, 0, NULL));
            int64_t n_map = 0;
            int64_t *map = (int64_t *)p3gbdt_block(family, state, MOJOLEARN_BLOCK_FAMILY + 2, &n_map, 8);
            CHECK(map != NULL && n_map >= 2, "the categorical model's category map: %lld words", (long long)n_map);
            if (map != NULL && n_map >= 2) {
                char *text = (char *)calloc((size_t)n_map * 22 + 1, 1);
                double *as_doubles = (double *)calloc((size_t)n_map, sizeof(double));
                if (text != NULL && as_doubles != NULL) {
                    size_t at = 0;
                    for (int64_t k = 0; k < n_map; k++) {
                        at += (size_t)snprintf(text + at, 22, k ? " %lld" : "%lld", (long long)map[k]);
                        as_doubles[k] = (double)map[k];
                    }
                    p3gbdt_host_copy(family, state, text, 5, 0, NULL, 0);
                    p3gbdt_host_copy(family, state, NULL, 5, 1, as_doubles, n_map);
                    /* the same words EXACTLY as INTEGERS: accepted, the copy predicts what the model predicts */
                    p3gbdt_host_copy(family, state, NULL, 5, 2, (const double *)map, n_map);
                }
                free(text);
                free(as_doubles);
            }
            free(map);
            OK(mojolearn_member_free(family, state));
        }
    }
    /* cat_features as INTEGERS (ABI 10 decision (c): exact int64 column indices, read as ints by
     * core/gbdt_schema.mojo `_items`): accepted at construction as Python accepts a sequence of int
     * (bindings/mojolearn/ensemble.py:647) */
    {
        int64_t family = -1, state = 0;
        static const int64_t column[1] = {0};
        const char *keys[1] = {"cat_features"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INTEGERS};
        double numbers[1] = {0.0};
        int64_t integers[1] = {1};
        const char *texts[1] = {NULL};
        const double *tuples[1] = {(const double *)column};
        OK(mojolearn_estimator_new_named("GradientBoosting", 1, keys, kinds, numbers, integers, texts, tuples, &family,
                                         &state));
        if (state != 0) OK(mojolearn_member_free(family, state));
    }
}

static void smoke_p3gbdt(void) {
    double targets[P3GBDT_N], labels[P3GBDT_N];
    for (int i = 0; i < P3GBDT_N; i++) {
        targets[i] = (double)i;
        labels[i] = (double)MOJOLEARN_CONFORMANCE_Y_CODES[i];
    }
    /* 1. the five by name */
    p3gbdt_value gb[3] = {{"loss", P3GBDT_T, 0, "RMSE"}, {"n_estimators", P3GBDT_I, 20, NULL},
                          {"max_depth", P3GBDT_I, 3, NULL}};
    p3gbdt_twice("GradientBoosting", 3, gb, targets, 0, 0, NULL, 0);
    p3gbdt_value gbc[2] = {{"n_estimators", P3GBDT_I, 20, NULL}, {"max_depth", P3GBDT_I, 3, NULL}};
    p3gbdt_twice("GradientBoostingClassifier", 2, gbc, labels, MOJOLEARN_CLASSES_LABELS, 0, NULL, 1);
    p3gbdt_value gbr[1] = {{"n_estimators", P3GBDT_I, 20, NULL}};
    p3gbdt_twice("GradientBoostingRegressor", 1, gbr, targets, 0, 0, NULL, 0);
    p3gbdt_value ordered[2] = {{"n_estimators", P3GBDT_I, 10, NULL}, {"max_depth", P3GBDT_I, 3, NULL}};
    p3gbdt_value perm[1] = {{"permutation", P3GBDT_U, 0, NULL, P3GBDT_N,
                             {11.0, 3.0, 7.0, 0.0, 5.0, 9.0, 1.0, 10.0, 2.0, 8.0, 4.0, 6.0}}};
    p3gbdt_twice("OrderedRMSE", 2, ordered, targets, 0, 1, perm, 0);
    /* 4. OrderedRMSE without its permutation: Python's words (gbdt/gbdt_member.mojo _ORDERED_NO_PERMUTATION) */
    {
        int64_t family = -1, state = 0;
        OK(p3gbdt_new("OrderedRMSE", 2, ordered, &family, &state));
        if (state != 0) {
            REFUSED(p3gbdt_fit(family, state, targets, 0, 0, NULL), "OrderedRMSE.fit without permutation");
            EXPECT_TEXT("TypeError: OrderedRMSE.fit() missing 1 required keyword-only argument: 'permutation'");
            OK(mojolearn_member_free(family, state));
        }
    }
    /* ExperimentalTwoLevelFeatureFreq: constructed with two sources; S2 refused (DOOR:2291) */
    {
        int64_t family = -1, state = 0;
        p3gbdt_value two[1] = {{"sources", P3GBDT_U, 0, NULL, 2, {0.0, 1.0}}};
        OK(p3gbdt_new("ExperimentalTwoLevelFeatureFreq", 1, two, &family, &state));
        if (state != 0) OK(mojolearn_member_free(family, state));
        p3gbdt_value same[1] = {{"sources", P3GBDT_U, 0, NULL, 2, {1.0, 1.0}}};
        state = 0;
        REFUSED(p3gbdt_new("ExperimentalTwoLevelFeatureFreq", 1, same, &family, &state), "sources=(1, 1)");
        EXPECT_TEXT("mojolearn: sources need at least two unique indices");
    }
    /* 2. every rule group at GradientBoosting's construction */
    p3gbdt_rules();
    /* the adapters refuse at their fit (`_validate_params`): R3 for the classifier, S3 for the regressor */
    {
        int64_t family = -1, state = 0;
        p3gbdt_value bad[1] = {{"reg_alpha", P3GBDT_F, -1.0, NULL}};
        OK(p3gbdt_new("GradientBoostingClassifier", 1, bad, &family, &state));
        if (state != 0) {
            REFUSED(p3gbdt_fit(family, state, labels, MOJOLEARN_CLASSES_LABELS, 0, NULL), "GBC reg_alpha=-1.0");
            EXPECT_TEXT("mojolearn: reg_alpha must be a finite nonnegative number or None, got -1.0");
            OK(mojolearn_member_free(family, state));
        }
        p3gbdt_value cw[1] = {{"class_weights", P3GBDT_U, 0, NULL, 2, {1.0, 2.0}}};
        state = 0;
        OK(p3gbdt_new("GradientBoostingRegressor", 1, cw, &family, &state));
        if (state != 0) {
            REFUSED(p3gbdt_fit(family, state, targets, 0, 0, NULL), "GBR class_weights");
            EXPECT_TEXT("NotImplementedError: GradientBoostingRegressor does not support class_weights");
            OK(mojolearn_member_free(family, state));
        }
    }
    /* 5. audit lane AUDIT-P3-M-GBDT: query methods, HostGBDT's exact copy, kinds and stages */
    p3gbdt_audit(targets, labels);
    /* 3. the other libraries' names (bindings/mojolearn/_boosting_param_names.py) */
    {
        int64_t family = -1, state = 0;
        p3gbdt_value eta[1] = {{"eta", P3GBDT_F, 0.1, NULL}};
        OK(p3gbdt_new("GradientBoosting", 1, eta, &family, &state));
        if (state != 0) OK(mojolearn_member_free(family, state));
        p3gbdt_value max_bin[1] = {{"max_bin", P3GBDT_I, 10, NULL}};
        state = 0;
        REFUSED(p3gbdt_new("GradientBoosting", 1, max_bin, &family, &state), "max_bin");
        EXPECT_TEXT("ValueError: max_bin (CatBoost, XGBoost, LightGBM) is not accepted: max_bin counts bins in XGBoost and LightGBM but split borders in CatBoost; use border_count, the number of split borders per numeric feature");
        p3gbdt_value twice[2] = {{"n_estimators", P3GBDT_I, 50, NULL}, {"iterations", P3GBDT_I, 60, NULL}};
        state = 0;
        REFUSED(p3gbdt_new("GradientBoosting", 2, twice, &family, &state), "n_estimators and iterations");
        EXPECT_TEXT("ValueError: n_estimators was given twice with different values, as n_estimators and iterations; give one of them");
    }
}

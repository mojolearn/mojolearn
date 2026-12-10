/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3gbdt.h: THE GRADIENT-BOOSTING FAMILY FROM PLAIN C (lane M-GBDT, pass 3 wave 1, 2026-12-06; deciding test of
 * docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row M-GBDT). Included by capi/tests/capi_smoke.c after its helpers (OK, CHECK,
 * REFUSED, EXPECT_TEXT, last_error and the conformance arrays of conformance_load.h), just before `int main`; run by
 * `smoke_p3gbdt()` from main (WIRING LINES of the lane's RESULT).
 *
 * Lane csmoke2-b (2026-12-09): the member-level checks of this part are member cases of
 * src/capi/tests/member_cases_csmoke_b.json (csmoke_b.p3gbdt_*), replayed by every language's runner: the four
 * estimators fitted twice by name (predict finite, predict_proba rows summing to 1, n_features_in_, one digest for two
 * equal fits), EVERY RULE GROUP R1-R36 refused at GradientBoosting's construction in its exact text, the adapters' R3 /
 * S3 at their fit, OrderedRMSE without its permutation, ExperimentalTwoLevelFeatureFreq's sources=(1, 1) and
 * learning_rate='fast', R32 by a FLOAT, the tree inspection before the fit and the leaf counts after it,
 * predict_classes of an RMSE model, max_bin and n_estimators / iterations. What stays here:
 *   - the export-block walk and HostGBDT's exact copy of a fitted model (the C interface's export blocks);
 *   - predict_classes is the argmax of predict_proba and get_leaf_values holds one value per counted leaf (relations
 *     between outputs the form cannot state: FORM NEEDED ARGMAX / SUM in ~/mojolearn-evidence/briefs-20261209/
 *     csmoke2-b-RESULT.md);
 *   - constructions whose only check is that they construct (ExperimentalTwoLevelFeatureFreq sources=(0, 1), eta,
 *     cat_features as INTEGERS: FORM NEEDED MAKE-ONLY / CONSTRUCT-INTEGERS).
 * Expectations are the Python source's texts (file:line) or properties, never invented numbers.
 */

#define P3GBDT_N MOJOLEARN_CONFORMANCE_ROWS
#define P3GBDT_D MOJOLEARN_CONFORMANCE_COLS
#define P3GBDT_T MOJOLEARN_VALUE_TEXT
#define P3GBDT_F MOJOLEARN_VALUE_FLOAT
#define P3GBDT_I MOJOLEARN_VALUE_INT
#define P3GBDT_U MOJOLEARN_VALUE_NUMBERS

typedef struct {
    const char *key;
    int64_t kind;
    double number;
    const char *text;
    int64_t count;
    double tuple[12];
} p3gbdt_value;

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
    /* GradientBoosting(loss='Logloss'): predict_classes (query 0: flags 1) is the argmax of predict_proba, ties to the
     * first class (bindings/mojolearn/ensemble.py:1219-1222); get_leaf_values (query 2: flags 3) holds one leaf value
     * per leaf counted by get_tree_leaf_counts (query 1: flags 2; its 20 counts in {1, 2, 4, 8} and the refusal before
     * the fit are the member case csmoke_b.p3gbdt_audit_logloss_tree_inspection) */
    {
        int64_t family = -1, state = 0;
        p3gbdt_value logloss[3] = {{"loss", P3GBDT_T, 0, "Logloss"}, {"n_estimators", P3GBDT_I, 20, NULL},
                                   {"max_depth", P3GBDT_I, 3, NULL}};
        OK(p3gbdt_new("GradientBoosting", 3, logloss, &family, &state));
        if (state != 0) {
            int64_t result = 0;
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
                for (int64_t t = 0; t < n_counts && t < 64; t++) total += counts[t];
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
    /* the CPU copy of an RMSE model by name (kind word 6, imported through the member's one import body); its
     * predict_classes refusal is the member case csmoke_b.p3gbdt_audit_rmse_predict_classes */
    {
        int64_t family = -1, state = 0;
        p3gbdt_value rmse[2] = {{"n_estimators", P3GBDT_I, 5, NULL}, {"max_depth", P3GBDT_I, 2, NULL}};
        OK(p3gbdt_new("GradientBoosting", 2, rmse, &family, &state));
        if (state != 0) {
            OK(p3gbdt_fit(family, state, targets, 0, 0, NULL));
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
    /* ExperimentalTwoLevelFeatureFreq: constructed with two sources (its sources=(1, 1) refusal is the member case
       csmoke_b.p3gbdt_feature_freq_same_sources) */
    {
        int64_t family = -1, state = 0;
        p3gbdt_value two[1] = {{"sources", P3GBDT_U, 0, NULL, 2, {0.0, 1.0}}};
        OK(p3gbdt_new("ExperimentalTwoLevelFeatureFreq", 1, two, &family, &state));
        if (state != 0) OK(mojolearn_member_free(family, state));
    }
    /* audit lane AUDIT-P3-M-GBDT: query methods, HostGBDT's exact copy, kinds and stages */
    p3gbdt_audit(targets, labels);
    /* the other libraries' names (bindings/mojolearn/_boosting_param_names.py): eta accepted (max_bin and
       n_estimators / iterations refused are the member cases csmoke_b.p3gbdt_other_names_*) */
    {
        int64_t family = -1, state = 0;
        p3gbdt_value eta[1] = {{"eta", P3GBDT_F, 0.1, NULL}};
        OK(p3gbdt_new("GradientBoosting", 1, eta, &family, &state));
        if (state != 0) OK(mojolearn_member_free(family, state));
    }
}

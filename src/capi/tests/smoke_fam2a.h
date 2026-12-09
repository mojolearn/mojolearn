/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_fam2a.h: THE LINEAR-MODEL FAMILIES THROUGH C (lane fam2-a, family wave pass 2, 2026-12-06): Logistic,
 * XLinear, Sgd, Cd and LinearSvm, every public class (27; LinearRegression / Ridge are capi_smoke.c's own cases).
 * Included by capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and called
 * once from main: `smoke_fam2a();`. Every member is made with the library's default device, so on a GPU library the
 * whole file runs on that GPU column (tools/ops/capi_smoke.sh --target --mode).
 *
 * One case per class, on the conformance fixture of capi/tests/conformance.h (12 rows x 3 columns, two groups at 0
 * and at 10; y 0 .. 11, codes 6 x 0 then 6 x 1):
 *   - construct BY NAME with non-default parameters, fit (y as the fit method's inputs say);
 *   - call EVERY method the schema lists (the core's own method table: mojolearn_estimator_method), each output
 *     sized by mojolearn_member_outputs, float outputs finite;
 *   - read EVERY attribute (mojolearn_estimator_attribute_info / _attribute); n_features_in_ equals the columns;
 *     an attribute the schema marks c_pending is refused in its words;
 *   - THE SCORE PROPERTY: score equals the metric of the estimator's own predict (accuracy: the share of equal codes;
 *     R^2: 1 - SS_res / SS_tot in float64 of the float32 predictions, bindings/classical_labels_door.mojo:1826 and the
 *     spec's C25 rule), no number invented;
 *   - on an identical column: two equal fits give one fitted digest, printed ("capi_smoke: fam2a digest <est> <hex>")
 *     for the cross-column comparison of the release's verification;
 *   - one refusal with its exact text, at its stage (the texts are the Python doors' words in core/schema/*.json,
 *     each cited beside its case).
 * Plus the weights admission of the linear families (core/linear_models_admit.mojo): a negative weight and a weights
 * vector of the wrong length, in the Python doors' words.
 */

enum { FAM2A_MAX_PARAMS = 3 };

typedef struct {
    const char *est;                 /* the class */
    int n;                           /* non-default parameters given */
    const char *keys[FAM2A_MAX_PARAMS];
    int64_t kinds[FAM2A_MAX_PARAMS];
    double numbers[FAM2A_MAX_PARAMS];
    const char *texts[FAM2A_MAX_PARAMS];
    int fixture;                     /* 0 the conformance fixture; 1 its first column (one feature); 2 y + 1 (y > 0) */
    const char *bad_key;             /* the refusal: one parameter, its value */
    int64_t bad_kind;
    double bad_number;
    const char *bad_text;
    int bad_stage;                   /* 0 refused at construction, 1 at fit */
    const char *refusal;             /* the exact text */
    const char *pending_attr;        /* an attribute the schema marks c_pending (refused in its words), or NULL */
} fam2a_case;

static int64_t fam2a_column_mode(void) {
    int64_t device = -1, vendor = -1, mode = -1;
    OK(mojolearn_core_column(&device, &vendor, &mode));
    return mode;
}

/* the fixture of a case: X (rows x cols) and its float y */
static void fam2a_fixture(int fixture, float *x, int *cols, float *y) {
    const int n = MOJOLEARN_CONFORMANCE_ROWS, d = MOJOLEARN_CONFORMANCE_COLS;
    for (int i = 0; i < n; i++) {
        y[i] = MOJOLEARN_CONFORMANCE_Y[i] + (fixture == 2 ? 1.0f : 0.0f);
        if (fixture == 1) {
            x[i] = MOJOLEARN_CONFORMANCE_X[i * d];
        } else {
            for (int j = 0; j < d; j++) x[i * d + j] = MOJOLEARN_CONFORMANCE_X[i * d + j];
        }
    }
    *cols = fixture == 1 ? 1 : d;
}

static int fam2a_is_float(int64_t dtype) { return dtype == MOJOLEARN_DTYPE_F32 || dtype == MOJOLEARN_DTYPE_F64; }

static double fam2a_elem(const void *buf, int64_t dtype, int64_t i) {
    if (dtype == MOJOLEARN_DTYPE_F32) return ((const float *)buf)[i];
    if (dtype == MOJOLEARN_DTYPE_F64) return ((const double *)buf)[i];
    if (dtype == MOJOLEARN_DTYPE_I32) return ((const int32_t *)buf)[i];
    if (dtype == MOJOLEARN_DTYPE_I64) return (double)((const int64_t *)buf)[i];
    return ((const uint8_t *)buf)[i];
}

/* fit a state of the case's class with its parameters on its fixture; 0 when it fails (counted) */
static int64_t fam2a_fit(const fam2a_case *k, const float *x, int cols, const float *y, int64_t *family,
                         int64_t *inputs) {
    int64_t state = 0;
    int64_t integers[FAM2A_MAX_PARAMS];
    for (int p = 0; p < k->n; p++) integers[p] = (int64_t)k->numbers[p];
    OK(mojolearn_estimator_new_named(k->est, k->n, k->n ? k->keys : NULL, k->n ? k->kinds : NULL,
                                     k->n ? k->numbers : NULL, k->n ? integers : NULL, k->n ? k->texts : NULL, NULL,
                                     family, &state));
    if (state == 0) return 0;
    *inputs = 0;
    OK(mojolearn_estimator_method(k->est, "fit", 0, NULL, 0, NULL, NULL, NULL, inputs, NULL, NULL, NULL, NULL));
    const int n = MOJOLEARN_CONFORMANCE_ROWS;
    int64_t rc;
    if (*inputs & MOJOLEARN_INPUT_Y_CODES) {
        rc = mojolearn_member_fit(*family, state, x, n, cols, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y_CODES, n, 1,
                                  MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_CLASSES, 0, 0,
                                  NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
    } else if (*inputs & MOJOLEARN_INPUT_Y) {
        rc = mojolearn_member_fit(*family, state, x, n, cols, MOJOLEARN_DTYPE_F32, y, n, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                                  MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
    } else {
        rc = mojolearn_member_fit(*family, state, x, n, cols, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                  MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
    }
    CHECK(rc == 0, "%s fit: %s", k->est, last_error());
    if (rc != 0) {
        OK(mojolearn_member_free(*family, state));
        return 0;
    }
    return state;
}

/* every method of the class over a fitted state; the predict output and the score kept for the score property */
static void fam2a_methods(const fam2a_case *k, int64_t family, int64_t state, const float *x, int cols,
                          const float *y, int64_t fit_inputs) {
    const int n = MOJOLEARN_CONFORMANCE_ROWS;
    int64_t count = -1;
    OK(mojolearn_estimator_method(k->est, NULL, -1, NULL, 0, &count, NULL, NULL, NULL, NULL, NULL, NULL, NULL));
    CHECK(count > 1, "%s method count %lld", k->est, (long long)count);
    int labelled = (fit_inputs & MOJOLEARN_INPUT_Y_CODES) != 0;
    double score = NAN, metric = NAN;
    int have_score = 0, have_predict = 0;
    for (int64_t m = 0; m < count; m++) {
        char name[64];
        int64_t op = -1, fo = 0, inputs = 0, output = -1, odt = -1, role = -1, query = -1;
        OK(mojolearn_estimator_method(k->est, NULL, m, name, (int64_t)sizeof name, NULL, &op, &fo, &inputs, &output, &odt,
                                      &role, &query));
        if (op == MOJOLEARN_OP_FIT && fo == 0) continue; /* fit itself: done */
        /* get_feature_names_out (MOJOLEARN_OP_NAMES, a TEXT RESULT) is not a mojolearn_member_call operation: it is read
           through mojolearn_member_call_named (smoke_lack_b.h `lackb_names`); IsotonicRegression gained it with
           scikit-learn's (rt-classical: this loop sized it and called it as a plain output) */
        if (op == MOJOLEARN_OP_NAMES) continue;
        int64_t out_op = op == MOJOLEARN_OP_FIT ? fo : op;
        int64_t oc = 1, od = -1;
        if (output != MOJOLEARN_OUTPUT_SCALAR) {
            OK(mojolearn_member_outputs(family, state, out_op, 0, 0, cols, 1, NULL, &oc, &od));
            CHECK(oc >= 1, "%s.%s output width %lld", k->est, name, (long long)oc);
            if (oc < 1) continue;
        }
        int64_t dtype = odt >= 0 ? odt : (od >= 0 ? od : MOJOLEARN_DTYPE_F32);
        void *dst = output == MOJOLEARN_OUTPUT_SCALAR ? NULL : calloc((size_t)(n * oc), 8);
        int64_t rc;
        double value = NAN;
        if (op == MOJOLEARN_OP_FIT) {
            const void *fy = labelled ? (const void *)MOJOLEARN_CONFORMANCE_Y_CODES
                                      : ((fit_inputs & MOJOLEARN_INPUT_Y) ? (const void *)y : NULL);
            rc = mojolearn_member_fit(family, state, x, n, cols, MOJOLEARN_DTYPE_F32, fy, fy ? n : 0, fy ? 1 : 0,
                                      labelled ? MOJOLEARN_DTYPE_I32 : MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32,
                                      labelled ? MOJOLEARN_CONFORMANCE_CLASSES : 0, 0, fo, dst, n, oc, dtype, 0, NULL,
                                      NULL, NULL, NULL, NULL, NULL);
        } else if (op == MOJOLEARN_OP_SCORE) {
            rc = mojolearn_member_call(family, state, op, x, n, cols, MOJOLEARN_DTYPE_F32,
                                       labelled ? (const void *)MOJOLEARN_CONFORMANCE_Y_CODES : (const void *)y, n, 1,
                                       labelled ? MOJOLEARN_DTYPE_I32 : MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL, 0, 0, 0,
                                       query >= 0 ? query + 1 : 0, &value);
        } else {
            rc = mojolearn_member_call(family, state, op, x, n, cols, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, dst, n,
                                       oc, dtype,
                                       query >= 0 ? query + 1 : 0, NULL);
        }
        CHECK(rc == 0, "%s.%s: %s", k->est, name, last_error());
        if (rc == 0 && op == MOJOLEARN_OP_SCORE) {
            CHECK(isfinite(value), "%s.score %g", k->est, value);
            score = value;
            have_score = 1;
        }
        if (rc == 0 && dst != NULL && fam2a_is_float(dtype)) {
            for (int64_t i = 0; i < n * oc; i++)
                if (!isfinite(fam2a_elem(dst, dtype, i))) {
                    CHECK(0, "%s.%s output [%lld] is %g", k->est, name, (long long)i, fam2a_elem(dst, dtype, i));
                    break;
                }
        }
        if (rc == 0 && op == MOJOLEARN_OP_PREDICT && strcmp(name, "predict") == 0 && oc == 1) {
            have_predict = 1;
            if (labelled) { /* accuracy: the share of predicted codes equal to y's */
                int hits = 0;
                for (int i = 0; i < n; i++) hits += fam2a_elem(dst, dtype, i) == (double)MOJOLEARN_CONFORMANCE_Y_CODES[i];
                metric = (double)hits / (double)n;
            } else { /* R^2 in float64 of the float32 predictions */
                double mean = 0.0, res = 0.0, tot = 0.0;
                for (int i = 0; i < n; i++) mean += y[i];
                mean /= n;
                for (int i = 0; i < n; i++) {
                    double p = (double)(float)fam2a_elem(dst, dtype, i);
                    res += ((double)y[i] - p) * ((double)y[i] - p);
                    tot += ((double)y[i] - mean) * ((double)y[i] - mean);
                }
                metric = 1.0 - res / tot;
            }
        }
        free(dst);
    }
    if (have_score && have_predict)
        CHECK(fabs(score - metric) <= 1e-6 * (fabs(metric) > 1.0 ? fabs(metric) : 1.0),
              "%s.score %.17g, the metric of its own predict %.17g", k->est, score, metric);
}

/* every attribute of the class over a fitted state */
static void fam2a_attributes(const fam2a_case *k, int64_t state, int cols, int labelled) {
    int64_t count = -1;
    OK(mojolearn_estimator_attribute_info(k->est, NULL, -1, NULL, 0, &count, NULL, NULL));
    CHECK(count >= 1, "%s attribute count %lld", k->est, (long long)count);
    for (int64_t a = 0; a < count; a++) {
        char name[64];
        int64_t rank = -1, dtype = -2;
        OK(mojolearn_estimator_attribute_info(k->est, NULL, a, name, (int64_t)sizeof name, NULL, &rank, &dtype));
        int64_t r = 0, c = 0, t = -1;
        if (k->pending_attr && strcmp(name, k->pending_attr) == 0) {
            REFUSED(mojolearn_estimator_attribute(k->est, state, name, NULL, 0, -1, &r, &c, &t), name);
            CHECK(strstr(last_error(), "is not served yet") != NULL, "%s.%s refusal: %s", k->est, name, last_error());
            continue;
        }
        if (labelled && strcmp(name, "classes_") == 0) {
            /* a fit on class CODES: the labels are the adapter's own (core/member_schema_run.mojo SCHEMA_ATTR_LABELS) */
            REFUSED(mojolearn_estimator_attribute(k->est, state, name, NULL, 0, -1, &r, &c, &t), "classes_ of a codes fit");
            CHECK(strstr(last_error(), "was fitted on class codes") != NULL, "%s.classes_ refusal: %s", k->est,
                  last_error());
            continue;
        }
        int64_t rc = mojolearn_estimator_attribute(k->est, state, name, NULL, 0, -1, &r, &c, &t);
        CHECK(rc == 0 && r >= 1 && c >= 0, "%s.%s: %lld x %lld (%s)", k->est, name, (long long)r, (long long)c,
              rc == 0 ? "sized" : last_error());
        if (rc != 0) continue;
        size_t bytes = (size_t)(r * (c > 0 ? c : 1)) * 8;
        void *dst = calloc(bytes, 1);
        OK(mojolearn_estimator_attribute(k->est, state, name, dst, (int64_t)bytes, -1, &r, &c, &t));
        if (strcmp(name, "n_features_in_") == 0)
            CHECK(fam2a_elem(dst, t, 0) == (double)cols, "%s.n_features_in_ %g (expected %d)", k->est,
                  fam2a_elem(dst, t, 0), cols);
        /* LogisticRegressionCV.Cs_ (was c_pending; served since M-XNB SN1 from the NEW words, core/schema/xlinear.json
         * "new_words"): Cs=4 is a grid of four C values (scikit-learn: np.logspace(-4, 4, Cs)) */
        if (strcmp(k->est, "LogisticRegressionCV") == 0 && strcmp(name, "Cs_") == 0)
            CHECK(r * (c > 0 ? c : 1) == 4 && fam2a_elem(dst, t, 0) > 0.0, "%s.Cs_ holds %lld values (Cs=4)", k->est,
                  (long long)(r * (c > 0 ? c : 1)));
        free(dst);
    }
}

static void fam2a_run(const fam2a_case *k, int64_t column_mode) {
    float x[MOJOLEARN_CONFORMANCE_ROWS * MOJOLEARN_CONFORMANCE_COLS], y[MOJOLEARN_CONFORMANCE_ROWS];
    int cols = 0;
    fam2a_fixture(k->fixture, x, &cols, y);
    int64_t family = -1, inputs = 0;
    int64_t state = fam2a_fit(k, x, cols, y, &family, &inputs);
    if (state == 0) return;
    fam2a_attributes(k, state, cols, (inputs & MOJOLEARN_INPUT_Y_CODES) != 0);
    fam2a_methods(k, family, state, x, cols, y, inputs);
    /* determinism: two equal fits, one digest (identical columns only: a fast state has no digest) */
    if (column_mode == MOJOLEARN_MODE_IDENTICAL) {
        char a[65] = "", b[65] = "";
        int64_t family2 = -1, inputs2 = 0;
        /* lane CAPI-STATE: served (Python's digest_) or refused in words, as the estimator's conformance case says */
        int served = digest_or_refused(k->est, family, state, a);
        int64_t again = fam2a_fit(k, x, cols, y, &family2, &inputs2);
        if (again) {
            (void)digest_or_refused(k->est, family2, again, b);
            CHECK(strcmp(a, b) == 0, "%s: two equal fits gave digests %s and %s", k->est, a, b);
            OK(mojolearn_member_free(family2, again));
        }
        printf("capi_smoke: fam2a digest %s %s\n", k->est, served ? a : "refused");
    }
    OK(mojolearn_member_free(family, state));
    /* the refusal, at its stage, with the exact text */
    const char *keys[1] = {k->bad_key};
    int64_t kinds[1] = {k->bad_kind}, integers[1] = {(int64_t)k->bad_number};
    double numbers[1] = {k->bad_number};
    const char *texts[1] = {k->bad_text};
    state = 0;
    if (k->bad_stage == 0) {
        REFUSED(mojolearn_estimator_new_named(k->est, 1, keys, kinds, numbers, integers, texts, NULL, &family, &state),
                k->est);
        EXPECT_TEXT(k->refusal);
        return;
    }
    OK(mojolearn_estimator_new_named(k->est, 1, keys, kinds, numbers, integers, texts, NULL, &family, &state));
    if (state == 0) return;
    const int n = MOJOLEARN_CONFORMANCE_ROWS;
    int labelled = (inputs & MOJOLEARN_INPUT_Y_CODES) != 0;
    const void *fy = labelled ? (const void *)MOJOLEARN_CONFORMANCE_Y_CODES
                              : ((inputs & MOJOLEARN_INPUT_Y) ? (const void *)y : NULL);
    REFUSED(mojolearn_member_fit(family, state, x, n, cols, MOJOLEARN_DTYPE_F32, fy, fy ? n : 0, fy ? 1 : 0,
                                 labelled ? MOJOLEARN_DTYPE_I32 : MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32,
                                 labelled ? MOJOLEARN_CONFORMANCE_CLASSES : 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                                 NULL, NULL, NULL),
            k->est);
    EXPECT_TEXT(k->refusal);
    OK(mojolearn_member_free(family, state));
}

#define FAM2A_F MOJOLEARN_VALUE_FLOAT
#define FAM2A_I MOJOLEARN_VALUE_INT
#define FAM2A_B MOJOLEARN_VALUE_BOOL
#define FAM2A_T MOJOLEARN_VALUE_TEXT

/* the cases: {class, n, keys, kinds, numbers, texts, fixture, bad key, kind, number, text, stage, refusal, pending} */
static const fam2a_case FAM2A_CASES[] = {
    /* Logistic (core/schema/logistic.json): C's min text (:40), QNRegressor's construct-stage l1 / l2 text (:137) */
    {"LogisticRegression", 1, {"C"}, {FAM2A_F}, {10.0}, {NULL}, 0, "C", FAM2A_F, 0.0, NULL, 1,
     "C must be positive, got 0.0", NULL},
    {"QNRegressor", 1, {"l2_strength"}, {FAM2A_F}, {0.5}, {NULL}, 0, "l1_strength", FAM2A_F, -1.0, NULL, 0,
     "mojolearn QNRegressor: l1_strength and l2_strength must be non-negative, got -1.0 and 0.0", NULL},
    /* LinearSvm (core/schema/linear_svm.json): penalized_intercept (:48), LinearSVR epsilon (:139) */
    {"LinearSVC", 1, {"C"}, {FAM2A_F}, {0.5}, {NULL}, 0, "penalized_intercept", FAM2A_B, 1.0, NULL, 1,
     "NotImplementedError: mojolearn LinearSVC: penalized_intercept=True is not implemented (the reference appends a "
     "column of ones to X and fits without a bias, linear.cu:150-163); the intercept is never penalized here", NULL},
    {"LinearSVR", 1, {"epsilon"}, {FAM2A_F}, {0.1}, {NULL}, 0, "epsilon", FAM2A_F, -1.0, NULL, 1,
     "mojolearn LinearSVR: epsilon must be finite and non-negative, got -1.0", NULL},
    /* Cd (core/schema/cd.json): positive=True (:55, Lasso :151 says ElasticNet: the shared door's words) */
    {"ElasticNet", 1, {"alpha"}, {FAM2A_F}, {0.1}, {NULL}, 0, "positive", FAM2A_B, 1.0, NULL, 1,
     "NotImplementedError: mojolearn ElasticNet: positive=True is not supported (cuML raises UnsupportedOnGPU for it "
     "too, elastic_net.py:143)", NULL},
    {"Lasso", 1, {"alpha"}, {FAM2A_F}, {0.1}, {NULL}, 0, "positive", FAM2A_B, 1.0, NULL, 1,
     "NotImplementedError: mojolearn ElasticNet: positive=True is not supported (cuML raises UnsupportedOnGPU for it "
     "too, elastic_net.py:143)", NULL},
    /* Sgd (core/schema/sgd.json): early_stopping (:19 ...), PassiveAggressive C (:169, :215), nu (:256) */
    /* loss='log_loss': predict_proba exists for log_loss / modified_huber only (the schema lists it; Python raises
       AttributeError for hinge), and every listed method is called */
    {"SGDClassifier", 2, {"random_state", "loss"}, {FAM2A_I, FAM2A_T}, {0, 0}, {NULL, "log_loss"}, 0, "early_stopping",
     FAM2A_B, 1.0, NULL, 1,
     "mojolearn SGDClassifier: early_stopping is not implemented (x_linear/NOT_IMPLEMENTED.tsv)", NULL},
    {"SGDRegressor", 1, {"random_state"}, {FAM2A_I}, {0}, {NULL}, 0, "early_stopping", FAM2A_B, 1.0, NULL, 1,
     "mojolearn SGDRegressor: early_stopping is not implemented (x_linear/NOT_IMPLEMENTED.tsv)", NULL},
    {"Perceptron", 1, {"random_state"}, {FAM2A_I}, {1}, {NULL}, 0, "early_stopping", FAM2A_B, 1.0, NULL, 1,
     "mojolearn Perceptron: early_stopping is not implemented (x_linear/NOT_IMPLEMENTED.tsv)", NULL},
    {"PassiveAggressiveClassifier", 2, {"C", "random_state"}, {FAM2A_F, FAM2A_I}, {0.5, 0}, {NULL, NULL}, 0, "C",
     FAM2A_F, 0.0, NULL, 1, "mojolearn PassiveAggressiveClassifier: C must be > 0", NULL},
    {"PassiveAggressiveRegressor", 2, {"C", "random_state"}, {FAM2A_F, FAM2A_I}, {0.5, 0}, {NULL, NULL}, 0, "C",
     FAM2A_F, 0.0, NULL, 1, "mojolearn PassiveAggressiveRegressor: C must be > 0", NULL},
    {"SGDOneClassSVM", 2, {"nu", "random_state"}, {FAM2A_F, FAM2A_I}, {0.3, 0}, {NULL, NULL}, 0, "nu", FAM2A_F, 0.0,
     NULL, 1, "mojolearn SGDOneClassSVM: nu must be in (0, 1]", NULL},
    /* XLinear (core/schema/xlinear.json): the refuse-unless-default texts (:16 ...), Huber epsilon (:105), Quantile
       alpha (:278), the CV classes' selection (:371, :411), LogisticRegressionCV dual (:454), Isotonic bounds */
    {"PoissonRegressor", 1, {"alpha"}, {FAM2A_F}, {0.5}, {NULL}, 0, "warm_start", FAM2A_B, 1.0, NULL, 1,
     "mojolearn PoissonRegressor: warm_start is not implemented", NULL},
    {"GammaRegressor", 1, {"alpha"}, {FAM2A_F}, {0.5}, {NULL}, 2, "warm_start", FAM2A_B, 1.0, NULL, 1,
     "mojolearn GammaRegressor: warm_start is not implemented", NULL},
    {"TweedieRegressor", 1, {"alpha"}, {FAM2A_F}, {0.5}, {NULL}, 0, "warm_start", FAM2A_B, 1.0, NULL, 1,
     "mojolearn TweedieRegressor: warm_start is not implemented", NULL},
    {"HuberRegressor", 1, {"epsilon"}, {FAM2A_F}, {1.5}, {NULL}, 0, "epsilon", FAM2A_F, 0.5, NULL, 1,
     "mojolearn HuberRegressor: epsilon must be >= 1.0", NULL},
    {"BayesianRidge", 1, {"max_iter"}, {FAM2A_I}, {50}, {NULL}, 0, "compute_score", FAM2A_B, 1.0, NULL, 1,
     "mojolearn BayesianRidge: compute_score is not implemented", NULL},
    {"ARDRegression", 1, {"max_iter"}, {FAM2A_I}, {50}, {NULL}, 0, "compute_score", FAM2A_B, 1.0, NULL, 1,
     "mojolearn ARDRegression: compute_score is not implemented", NULL},
    {"Lars", 1, {"n_nonzero_coefs"}, {FAM2A_I}, {2}, {NULL}, 0, "jitter", FAM2A_F, 0.1, NULL, 1,
     "mojolearn Lars: jitter is not implemented", NULL},
    {"LassoLars", 1, {"alpha"}, {FAM2A_F}, {0.1}, {NULL}, 0, "jitter", FAM2A_F, 0.1, NULL, 1,
     "mojolearn LassoLars: jitter is not implemented", NULL},
    {"QuantileRegressor", 1, {"alpha"}, {FAM2A_F}, {0.5}, {NULL}, 0, "alpha", FAM2A_F, -1.0, NULL, 1,
     "mojolearn QuantileRegressor: alpha must be >= 0", NULL},
    {"RidgeClassifier", 1, {"alpha"}, {FAM2A_F}, {0.5}, {NULL}, 0, "positive", FAM2A_B, 1.0, NULL, 1,
     "mojolearn RidgeClassifier: positive=True is not implemented", NULL},
    {"RidgeCV", 1, {"store_cv_results"}, {FAM2A_B}, {1.0}, {NULL}, 0, "alpha_per_target", FAM2A_B, 1.0, NULL, 1,
     "mojolearn RidgeCV: only scoring=None, alpha_per_target=False are implemented", NULL},
    {"LassoCV", 1, {"max_iter"}, {FAM2A_I}, {500}, {NULL}, 0, "selection", FAM2A_T, 0.0, "random", 1,
     "mojolearn LassoCV: selection='random' is not implemented", NULL},
    {"ElasticNetCV", 1, {"max_iter"}, {FAM2A_I}, {500}, {NULL}, 0, "selection", FAM2A_T, 0.0, "random", 1,
     "mojolearn ElasticNetCV: selection='random' is not implemented", NULL},
    {"LogisticRegressionCV", 1, {"Cs"}, {FAM2A_I}, {4}, {NULL}, 0, "dual", FAM2A_B, 1.0, NULL, 1,
     "mojolearn LogisticRegressionCV: only penalty='l2' (primal) is implemented", NULL},
    {"IsotonicRegression", 1, {"out_of_bounds"}, {FAM2A_T}, {0.0}, {"clip"}, 1, "out_of_bounds", FAM2A_T, 0.0, "bogus",
     1, "mojolearn IsotonicRegression: out_of_bounds must be 'nan', 'clip' or 'raise'", NULL},
};

/* THE WEIGHTS ADMISSION of the linear families on the C path (core/linear_models_admit.mojo
 * `linear_models_weights_admit`): the Python doors' words, before the member (bindings/admitted_family_door.mojo
 * :448-450, admitted_input_unpack.mojo:855) */
static void fam2a_weights_case(void) {
    const int n = MOJOLEARN_CONFORMANCE_ROWS, d = MOJOLEARN_CONFORMANCE_COLS;
    const char *keys[1] = {"random_state"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT}, integers[1] = {0};
    double numbers[1] = {0};
    int64_t family = -1, state = 0;
    float w[MOJOLEARN_CONFORMANCE_ROWS];
    for (int i = 0; i < n; i++) w[i] = 1.0f;
    OK(mojolearn_estimator_new_named("SGDRegressor", 1, keys, kinds, numbers, integers, NULL, NULL, &family, &state));
    if (state == 0) return;
    OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, n, d, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y, n,
                            1, MOJOLEARN_DTYPE_F32, w, n, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                            NULL, NULL, NULL));
    w[3] = -1.0f;
    REFUSED(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, n, d, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y,
                                 n, 1, MOJOLEARN_DTYPE_F32, w, n, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                                 NULL, NULL, NULL, NULL),
            "SGDRegressor.fit with a negative sample weight");
    EXPECT_TEXT("Negative values in data passed to `sample_weight`");
    w[3] = 1.0f;
    REFUSED(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, n, d, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y,
                                 n, 1, MOJOLEARN_DTYPE_F32, w, 3, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                                 NULL, NULL, NULL, NULL),
            "SGDRegressor.fit with 3 sample weights for 12 rows");
    EXPECT_TEXT("sample_weight.shape == (3,), expected (12,)!");
    /* lane doors-meta D6: a non-NULL weights pointer with weights_len 0 is a GIVEN EMPTY sample_weight, refused in the
     * deleted door's words (check_sample_weight); it was read as "none" and ignored */
    REFUSED(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, n, d, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y,
                                 n, 1, MOJOLEARN_DTYPE_F32, w, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                                 NULL, NULL, NULL, NULL),
            "SGDRegressor.fit with an empty sample_weight");
    EXPECT_TEXT("sample_weight.shape == (0,), expected (12,)!");
    OK(mojolearn_member_free(family, state));
}

static void smoke_fam2a(void) {
    int64_t mode = fam2a_column_mode();
    /* the five families are routed on this column, in the library's modes */
    int64_t fams[5] = {MOJOLEARN_FAMILY_LOGISTIC, MOJOLEARN_FAMILY_XLINEAR, MOJOLEARN_FAMILY_SGD, MOJOLEARN_FAMILY_CD,
                       MOJOLEARN_FAMILY_LINEAR_SVM};
    for (int f = 0; f < 5; f++) {
        int64_t devices = -1, modes = -1;
        OK(mojolearn_member_route_check(fams[f], MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
        OK(mojolearn_member_capabilities(fams[f], 0, NULL, &devices, &modes));
        CHECK(devices != 0 && (modes & ((int64_t)1 << mode)) != 0, "family %lld devices %lld modes %lld",
              (long long)fams[f], (long long)devices, (long long)modes);
    }
    for (size_t c = 0; c < sizeof FAM2A_CASES / sizeof FAM2A_CASES[0]; c++) fam2a_run(&FAM2A_CASES[c], mode);
    fam2a_weights_case();
}

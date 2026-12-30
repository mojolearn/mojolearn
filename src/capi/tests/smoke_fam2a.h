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
 *
 * Lane csmoke2-a (2026-12-09): the two-fit digest, each row's refusal and the weights refusals are member cases now
 * (member_cases_csmoke_a.json fam2a_*; C recoverable at 830ccb6d3b). Here stay the walk (FORM W), the digest printed
 * for the release's cross-column comparison, the route / capability entries and the C pointer / length-0 rule.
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
        if (op == MOJOLEARN_OP_PARTIAL_FIT) {
            /* lane w694: partial_fit (lane w520-s1: every SGD kind, scikit-learn's one epoch from the fitted state) is
               mojolearn_member_fit with flags MOJOLEARN_OP_PARTIAL_FIT (ABI 8, as smoke_fam2e.h calls it), never a
               member call; one more epoch over the fitted state with the fit's y; its exact t_ and its two-epoch
               identity are member case w694.sgd_regressor_two_partial_fits_are_two_epochs */
            const void *py = labelled ? (const void *)MOJOLEARN_CONFORMANCE_Y_CODES
                                      : ((fit_inputs & MOJOLEARN_INPUT_Y) ? (const void *)y : NULL);
            OK(mojolearn_member_fit(family, state, x, n, cols, MOJOLEARN_DTYPE_F32, py, py ? n : 0, py ? 1 : 0,
                                    labelled ? MOJOLEARN_DTYPE_I32 : MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32,
                                    labelled ? MOJOLEARN_CONFORMANCE_CLASSES : 0, MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, 0, 0,
                                    0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
            continue;
        }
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
            /* lane w696 (restored): every float output is finite, predict_log_proba's included: scikit-learn's
               np.log of its float64 expit is finite for these decisions, and x_linear/sgd_member.mojo
               `_log_proba_rows` writes the stable log-sigmoid (lane w694 had admitted -inf, the log of a float32
               probability that underflowed to 0). The requirement is this table's, by what its rows are (lane w696a):
               FAM2A_CASES holds linear models only, whose probabilities are a sigmoid or softmax of finite decisions,
               so a -inf is never scikit-learn's answer here. A class whose log-probability IS -inf in scikit-learn
               (a naive Bayes class with zero counts at alpha 0, a tree leaf with no row of a class) is never added to
               this loop: its member case states the exact -inf ({"range": ["-inf", 0]} with its values) */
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
                /* PoissonRegressor and GammaRegressor score D^2, the share of their own deviance explained (scikit-learn's
                   _GeneralizedLinearRegressor.score); R^2 is the same with the squared error */
                int is_poisson = strcmp(k->est, "PoissonRegressor") == 0, is_gamma = strcmp(k->est, "GammaRegressor") == 0;
                for (int i = 0; i < n; i++) {
                    double p = (double)(float)fam2a_elem(dst, dtype, i), t = (double)y[i];
                    if (is_poisson) {
                        res += 2.0 * ((t > 0.0 ? t * log(t / p) : 0.0) - t + p);
                        tot += 2.0 * ((t > 0.0 ? t * log(t / mean) : 0.0) - t + mean);
                    } else if (is_gamma) {
                        res += 2.0 * (log(p / t) + t / p - 1.0);
                        tot += 2.0 * (log(mean / t) + t / mean - 1.0);
                    } else {
                        res += (t - p) * (t - p);
                        tot += (t - mean) * (t - mean);
                    }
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
            /* a fit on class CODES: its classes are the codes themselves, 0 .. k-1 as int64 (core/member_schema_run.mojo
             * SCHEMA_ATTR_LABELS; lane fix-round2, DECIDED in wave 6: class labels are the core's; it was refused) */
            int64_t want = MOJOLEARN_CONFORMANCE_CLASSES;
            int64_t codes[64] = {0};
            int64_t rc = mojolearn_estimator_attribute(k->est, state, name, codes, (int64_t)sizeof codes, -1, &r, &c, &t);
            CHECK(rc == 0 && t == MOJOLEARN_DTYPE_I64 && r * (c > 0 ? c : 1) == want, "%s.classes_ of a codes fit: %s",
                  k->est, rc == 0 ? "the wrong size or dtype" : last_error());
            for (int64_t i = 0; rc == 0 && i < want && i < 64; i++)
                CHECK(codes[i] == i, "%s.classes_[%lld] = %lld", k->est, (long long)i, (long long)codes[i]);
            continue;
        }
        int64_t rc = mojolearn_estimator_attribute(k->est, state, name, NULL, 0, -1, &r, &c, &t);
        if (rc == 0 && r == 0) {
            /* lane w694: an empty read is Python's None only where the library presents it so: an always-None
               attribute (rows 0, cols 0, MOJOLEARN_DTYPE_NONE: RidgeClassifier.n_iter_ of the closed-form solve, lane
               w520-s1; LogisticRegressionCV.l1_ratio_ / l1_ratios_ with no elastic-net search) or a "none_when_empty"
               one left empty by its settings (history_ without store_history=True, lane w530-t11) */
            int64_t form = -1;
            OK(mojolearn_estimator_attribute_form(k->est, state, name, &form));
            CHECK(form == MOJOLEARN_PRESENT_NONE, "%s.%s: %lld x %lld (dtype %lld), presented as form %lld, not None",
                  k->est, name, (long long)r, (long long)c, (long long)t, (long long)form);
            continue;
        }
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
    /* the fitted digest printed for the cross-column comparison of the release's verification (identical columns
       only: a fast state has no digest). The twin fit's equal digest and each row's refusal are the member cases
       fam2a_<class>_digest_twice / fam2a_<class>_refusal (member_cases_csmoke_a.json, lane csmoke2-a) */
    if (column_mode == MOJOLEARN_MODE_IDENTICAL) {
        char a[65] = "";
        /* lane CAPI-STATE: served (Python's digest_) or refused in words, as the estimator's conformance case says */
        int served = digest_or_refused(k->est, family, state, a);
        printf("capi_smoke: fam2a digest %s %s\n", k->est, served ? a : "refused");
    }
    OK(mojolearn_member_free(family, state));
}

#define FAM2A_F MOJOLEARN_VALUE_FLOAT
#define FAM2A_I MOJOLEARN_VALUE_INT
#define FAM2A_B MOJOLEARN_VALUE_BOOL
#define FAM2A_T MOJOLEARN_VALUE_TEXT

/* the cases: {class, n, keys, kinds, numbers, texts, fixture, pending}. Each row's refusal (its parameter, value,
   stage and exact text) and its twin-fit digest are member cases of member_cases_csmoke_a.json (fam2a_<class>_refusal,
   fam2a_<class>_digest_twice; lane csmoke2-a, C recoverable at 830ccb6d3b). The walk stays here: FORM W (every method
   by index, every attribute, the score property) is the generic E record's job, not a member case. */
static const fam2a_case FAM2A_CASES[] = {
    /* Logistic (core/schema/logistic.json) */
    {"LogisticRegression", 1, {"C"}, {FAM2A_F}, {10.0}, {NULL}, 0, NULL},
    {"QNRegressor", 1, {"l2_strength"}, {FAM2A_F}, {0.5}, {NULL}, 0, NULL},
    /* LinearSvm (core/schema/linear_svm.json) */
    {"LinearSVC", 1, {"C"}, {FAM2A_F}, {0.5}, {NULL}, 0, NULL},
    {"LinearSVR", 1, {"epsilon"}, {FAM2A_F}, {0.1}, {NULL}, 0, NULL},
    /* Cd (core/schema/cd.json) */
    {"ElasticNet", 1, {"alpha"}, {FAM2A_F}, {0.1}, {NULL}, 0, NULL},
    {"Lasso", 1, {"alpha"}, {FAM2A_F}, {0.1}, {NULL}, 0, NULL},
    /* Sgd (core/schema/sgd.json); loss='log_loss': predict_proba exists for log_loss / modified_huber only (the schema
       lists it; Python raises AttributeError for hinge), and every listed method is called */
    {"SGDClassifier", 2, {"random_state", "loss"}, {FAM2A_I, FAM2A_T}, {0, 0}, {NULL, "log_loss"}, 0, NULL},
    {"SGDRegressor", 1, {"random_state"}, {FAM2A_I}, {0}, {NULL}, 0, NULL},
    {"Perceptron", 1, {"random_state"}, {FAM2A_I}, {1}, {NULL}, 0, NULL},
    {"PassiveAggressiveClassifier", 2, {"C", "random_state"}, {FAM2A_F, FAM2A_I}, {0.5, 0}, {NULL, NULL}, 0, NULL},
    {"PassiveAggressiveRegressor", 2, {"C", "random_state"}, {FAM2A_F, FAM2A_I}, {0.5, 0}, {NULL, NULL}, 0, NULL},
    {"SGDOneClassSVM", 2, {"nu", "random_state"}, {FAM2A_F, FAM2A_I}, {0.3, 0}, {NULL, NULL}, 0, NULL},
    /* XLinear (core/schema/xlinear.json) */
    {"PoissonRegressor", 1, {"alpha"}, {FAM2A_F}, {0.5}, {NULL}, 0, NULL},
    {"GammaRegressor", 1, {"alpha"}, {FAM2A_F}, {0.5}, {NULL}, 2, NULL},
    {"TweedieRegressor", 1, {"alpha"}, {FAM2A_F}, {0.5}, {NULL}, 0, NULL},
    {"HuberRegressor", 1, {"epsilon"}, {FAM2A_F}, {1.5}, {NULL}, 0, NULL},
    {"BayesianRidge", 1, {"max_iter"}, {FAM2A_I}, {50}, {NULL}, 0, NULL},
    {"ARDRegression", 1, {"max_iter"}, {FAM2A_I}, {50}, {NULL}, 0, NULL},
    {"Lars", 1, {"n_nonzero_coefs"}, {FAM2A_I}, {2}, {NULL}, 0, NULL},
    {"LassoLars", 1, {"alpha"}, {FAM2A_F}, {0.1}, {NULL}, 0, NULL},
    {"QuantileRegressor", 1, {"alpha"}, {FAM2A_F}, {0.5}, {NULL}, 0, NULL},
    {"RidgeClassifier", 1, {"alpha"}, {FAM2A_F}, {0.5}, {NULL}, 0, NULL},
    {"RidgeCV", 1, {"store_cv_results"}, {FAM2A_B}, {1.0}, {NULL}, 0, NULL},
    {"LassoCV", 1, {"max_iter"}, {FAM2A_I}, {500}, {NULL}, 0, NULL},
    {"ElasticNetCV", 1, {"max_iter"}, {FAM2A_I}, {500}, {NULL}, 0, NULL},
    {"LogisticRegressionCV", 1, {"Cs"}, {FAM2A_I}, {4}, {NULL}, 0, NULL},
    {"IsotonicRegression", 1, {"out_of_bounds"}, {FAM2A_T}, {0.0}, {"clip"}, 1, NULL},
};

/* THE WEIGHTS ADMISSION of the linear families on the C path (core/linear_models_admit.mojo
 * `linear_models_weights_admit`). The unit weights, the negative weight and the wrong length are the member case
 * fam2a_weights_case; what stays is the C interface's own pointer / length rule. */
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
    /* lane doors-meta D6: a non-NULL weights pointer with weights_len 0 is a GIVEN EMPTY sample_weight, refused in the
     * deleted door's words (check_sample_weight); it was read as "none" and ignored */
    REFUSED(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, n, d, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y,
                                 n, 1, MOJOLEARN_DTYPE_F32, w, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                                 NULL, NULL, NULL, NULL),
            "SGDRegressor.fit with an empty sample_weight");
    EXPECT_TEXT("ValueError: sample_weight.shape == (0,), expected (12,)!");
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

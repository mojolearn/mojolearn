/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_fam2d.h: THE NEIGHBORS AND CLUSTERING FAMILIES THROUGH C (lane fam2-d, 2026-12-06; family wave pass 2).
 * Included by capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and called as
 * `smoke_fam2d();` from main. Every member is made with the library's default device, so the smoke linked against a
 * GPU library runs every case on that GPU (tools/ops/capi_smoke.sh --target --mode).
 *
 * One case per estimator class the C path serves (Neighbors, XNeighbors, KMeans's explicit centres, XCluster,
 * Mixture, Density, Hierarchy, Spectral): constructed BY NAME with non-default parameters, fitted on the conformance
 * fixture (12 rows x 3: two groups of six around 0 and 10; y codes 0 x 6, 1 x 6; y values the row numbers), then
 * EVERY method by index (a fit form with its fit_output; every other over the fixture's X, its output sized by
 * mojolearn_member_outputs, every value finite; a method the C path does not serve yet must be refused in its
 * c_pending words: "... is not served yet"; a method that does not exist under the case's settings or needs a second
 * output is named in the case's skip list), EVERY attribute
 * by index (read as stored; float values finite; a c_pending attribute refused in its words), the fitted digest
 * (identical library: two equal fits, one digest, printed per estimator for the cross-column comparison), and one
 * refusal with its exact text (the schema's text, traced to the Python door by fam1-d / afam1-d: core/schema/*.json).
 * Properties where no stored reference exists: the two groups split (clusterers), the codes come back (classifiers),
 * probabilities sum to one, a KernelDensity score is the sum of its score_samples.
 * Not served: none left. HDBSCAN is served since lane M-HDB (capi/tests/smoke_p3hdb.h, wired by W2-CAPI).
 * LabelPropagation / LabelSpreading are served since lane M-XNB (their cases, with the
 * unlabeled -1, are capi/tests/smoke_p3xnb.h); RadiusNeighbors* and IVFIndex since lane M-NBR (smoke_p3nbr.h). KernelPCA is
 * served since lane afam2-d (its eigensolver route in core/member_route_rows_fam2d.mojo).
 * The refusal texts with a float were traced (lane afam2-d): MeanShift's bandwidth prints format(v, 'f')
 * (bindings/member_xcluster_boundary_door.mojo:222-224; the schema's {fixed6}, core/member_schema.mojo:171
 * `_fixed6`: -1.0 -> "-1.000000"); AffinityPropagation's damping prints str(v) (:388; {str} through
 * core/member_schema_text.mojo `schema_float_repr`: 0.25 -> "0.25").
 */
#ifndef MOJOLEARN_SMOKE_FAM2D_H
#define MOJOLEARN_SMOKE_FAM2D_H

#define FAM2D_ROWS MOJOLEARN_CONFORMANCE_ROWS
#define FAM2D_COLS MOJOLEARN_CONFORMANCE_COLS
#define FAM2D_MAXP 6

typedef struct {
    int n;
    const char *keys[FAM2D_MAXP];
    int64_t kinds[FAM2D_MAXP];
    double numbers[FAM2D_MAXP];
    const char *texts[FAM2D_MAXP];
} fam2d_params;

static int64_t fam2d_mode = -1;

#ifndef MOJOLEARN_SMOKE_NAMES_CALL
#define MOJOLEARN_SMOKE_NAMES_CALL
#include <ctype.h>
#ifndef MOJOLEARN_OP_NAMES
/* the names method's op word (core/member_schema_types.mojo SCHEMA_OP_NAMES; tools/ops/gen_member_schema.py OP_NAMES):
 * mojolearn_estimator_method answers it for get_feature_names_out (decision (a), lane W1C-CORE) */
#define MOJOLEARN_OP_NAMES 64
#endif
/* get_feature_names_out of a fitted state made by name (decision (a); core/member_names.mojo): the names method is
 * called through mojolearn_member_call_named (no X, no keyword, no dst) and answers ONE TEXT field "names" of a RESULT
 * (rows the name count, cols its byte count, the NUL-ended names back to back). Checked here: `want` names (-1: at
 * least one), the first is `<lower-case class name>0` (scikit-learn's ClassNamePrefixFeaturesOutMixin, the Python
 * package's `_prefixed`, bindings/feature_names_pack.mojo:345-363), every name NUL-ended inside the byte count.
 * Returns the name count, or -1 when the call refused (its words in last_error()). Shared by the fam2d / fam2e /
 * p3xdec / p3xcl method loops. */
static int64_t smoke_names_call(const char *est, int64_t family, int64_t state, int64_t want) {
    int64_t result = 0;
    double unused = NAN;
    int64_t rc = mojolearn_member_call_named(family, state, MOJOLEARN_OP_NAMES, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                             0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                             NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0,
                                             &unused, &result);
    if (rc != 0) return -1;
    int64_t rows = -1, bytes = -1, dtype = -1;
    OK(mojolearn_result_get(result, "names", NULL, 0, -1, &rows, &bytes, &dtype));
    CHECK(dtype == MOJOLEARN_DTYPE_TEXT, "%s.get_feature_names_out: names dtype %lld, not TEXT", est, (long long)dtype);
    CHECK(want < 0 ? rows >= 1 : rows == want, "%s.get_feature_names_out: %lld names, want %lld", est, (long long)rows,
          (long long)want);
    char *text = (char *)calloc((size_t)(bytes > 0 ? bytes + 1 : 1), 1);
    if (bytes > 0) OK(mojolearn_result_get(result, "names", text, bytes, -1, &rows, &bytes, &dtype));
    char prefix[80];
    size_t n = strlen(est);
    if (n > sizeof prefix - 2) n = sizeof prefix - 2;
    for (size_t i = 0; i < n; i++) prefix[i] = (char)tolower((unsigned char)est[i]);
    prefix[n] = '0';
    prefix[n + 1] = '\0';
    /* the classes whose first name is not the class prefix (rt-classical; origin/main's Python classes):
       AdditiveChi2Sampler names `<class>_<input>_sqrt` first (python/mojolearn/_neighbors_chi2_samplers.py:118-122,
       scikit-learn's own); KNNImputer keeps the input names, x0 first (_neighbors_knn_imputer.py:146-150) */
    if (strcmp(est, "AdditiveChi2Sampler") == 0) snprintf(prefix, sizeof prefix, "additivechi2sampler_x0_sqrt");
    if (strcmp(est, "KNNImputer") == 0) snprintf(prefix, sizeof prefix, "x0");
    CHECK(bytes > 0 && strcmp(text, prefix) == 0, "%s.get_feature_names_out: first name '%s', want '%s'", est, text,
          prefix);
    int64_t ends = 0;
    for (int64_t i = 0; i < bytes; i++) ends += text[i] == '\0';
    CHECK(ends == rows, "%s.get_feature_names_out: %lld NUL-ended names in %lld bytes, rows %lld", est, (long long)ends,
          (long long)bytes, (long long)rows);
    free(text);
    OK(mojolearn_result_free(result));
    return rows;
}
#endif

/* a refusal the C path gives for a method or attribute it does not serve yet (its c_pending words) */
static int fam2d_pending(const char *text) {
    /* "X is not served yet" and the shared form "X and Y are not served yet" (GaussianMixture bic / aic) */
    return strstr(text, " not served yet") != NULL || strstr(text, "is not available when") != NULL;
}

/* `name` is one of the comma-separated names in `list` (NULL: none) */
static int fam2d_listed(const char *list, const char *name) {
    if (list == NULL) return 0;
    size_t n = strlen(name);
    for (const char *at = strstr(list, name); at != NULL; at = strstr(at + 1, name)) {
        int starts = at == list || at[-1] == ',';
        int ends = at[n] == '\0' || at[n] == ',';
        if (starts && ends) return 1;
    }
    return 0;
}

static int64_t fam2d_new(const char *est, const fam2d_params *p, int64_t *family, int64_t *state) {
    return mojolearn_estimator_new_named(est, p->n, p->keys, p->kinds, p->numbers, NULL, p->texts, NULL, family,
                                         state);
}

/* the fit (y as the estimator's fit takes it, as capi_smoke.c `fixture_digest` gives it); fit_output 0 or the
 * operation whose training-row output goes to dst (FAM2D_ROWS x dst_cols of dst_dtype) */
static int64_t fam2d_fit(const char *est, int64_t family, int64_t state, const float *fx, int64_t fit_output,
                         void *dst, int64_t dst_cols, int64_t dst_dtype) {
    int64_t inputs = 0;
    OK(mojolearn_estimator_method(est, "fit", 0, NULL, 0, NULL, NULL, NULL, &inputs, NULL, NULL, NULL, NULL));
    const void *y = NULL;
    int64_t y_rows = 0, y_dtype = MOJOLEARN_DTYPE_F32, classes = 0;
    if (inputs & MOJOLEARN_INPUT_Y_CODES) {
        y = MOJOLEARN_CONFORMANCE_Y_CODES;
        y_rows = FAM2D_ROWS;
        y_dtype = MOJOLEARN_DTYPE_I32;
        classes = MOJOLEARN_CONFORMANCE_CLASSES;
    } else if (inputs & MOJOLEARN_INPUT_Y) {
        y = MOJOLEARN_CONFORMANCE_Y;
        y_rows = FAM2D_ROWS;
    }
    return mojolearn_member_fit(family, state, fx, FAM2D_ROWS, FAM2D_COLS, MOJOLEARN_DTYPE_F32, y, y_rows,
                                y_rows ? 1 : 0, y_dtype, NULL, 0, MOJOLEARN_DTYPE_F32, classes, 0, fit_output, dst,
                                dst ? FAM2D_ROWS : 0, dst ? dst_cols : 0, dst_dtype, 0, NULL, NULL, NULL, NULL, NULL,
                                NULL);
}

/* every value of a buffer of `dtype` is finite (integers always are) */
static int fam2d_finite(const void *v, int64_t n, int64_t dtype) {
    for (int64_t i = 0; i < n; i++) {
        if (dtype == MOJOLEARN_DTYPE_F32 && !isfinite(((const float *)v)[i])) return 0;
        if (dtype == MOJOLEARN_DTYPE_F64 && !isfinite(((const double *)v)[i])) return 0;
    }
    return 1;
}

/* EVERY method of `est` by index over the fitted state (module note); `skip`: methods whose availability the
 * smoke's settings decide (any refusal accepted and printed) */
static void fam2d_methods(const char *est, int64_t family, int64_t state, const float *fx, const char *skip) {
    int64_t count = 0;
    OK(mojolearn_estimator_method(est, NULL, -1, NULL, 0, &count, NULL, NULL, NULL, NULL, NULL, NULL, NULL));
    for (int64_t m = 0; m < count; m++) {
        char name[64] = "";
        int64_t op = -1, fo = 0, in = 0, out = -1, dt = -1, role = -1, query = -1;
        OK(mojolearn_estimator_method(est, NULL, m, name, sizeof name, NULL, &op, &fo, &in, &out, &dt, &role, &query));
        if (op == MOJOLEARN_OP_FIT && fo == 0) continue; /* fit: the case's own call */
        if (op == MOJOLEARN_OP_NAMES) {
            /* get_feature_names_out (decision (a), W1C-CORE): a RESULT of names through mojolearn_member_call_named */
            if (smoke_names_call(est, family, state, -1) < 0)
                CHECK(fam2d_pending(last_error()) || fam2d_listed(skip, name), "%s.%s refused: %s", est, name,
                      last_error());
            continue;
        }
        if (op == MOJOLEARN_OP_PARTIAL_FIT) {
            /* PARTIAL_FIT is mojolearn_member_fit's flags MOJOLEARN_OP_PARTIAL_FIT (ABI 8, lane PASS2-WIRE); the one
             * partial_fit here (MiniBatchKMeans) is c_pending: not a method-call case */
            printf("capi_smoke: fam2d %s.%s: partial_fit is a fit form, not run by the method loop\n", est, name);
            continue;
        }
        int64_t probe = op == MOJOLEARN_OP_FIT ? fo : op;
        int64_t cols = 1, odt = -1, rc = 0, sized = 1;
        double value = NAN;
        void *dst = NULL;
        char sizing[512] = "";
        if (out == MOJOLEARN_OUTPUT_ROWS) {
            if (mojolearn_member_outputs(family, state, probe, 0, 0, FAM2D_COLS, 0, NULL, &cols, &odt) == 0) {
                if (cols < 1) cols = 1;
                /* the destination in the element type the member answers (int32 class codes and cluster ids, int64
                 * outlier labels, float32 values); a member that does not say (-1) gets float64 (below) */
                dst =calloc((size_t)(FAM2D_ROWS * cols), sizeof(double)); /* 8 bytes per value: room for any dtype */
            } else {
                /* no output size (a method the C path does not serve: its call below must refuse in its words) */
                snprintf(sizing, sizeof sizing, "%s", last_error());
                sized = 0;
                cols = 0;
            }
        }
        if (odt < 0) odt = MOJOLEARN_DTYPE_F64;
        {
            if (op == MOJOLEARN_OP_FIT) {
                rc = fam2d_fit(est, family, state, fx, fo, dst, cols, odt);
            } else {
                const void *y = NULL;
                int64_t y_rows = 0, y_dtype = MOJOLEARN_DTYPE_F32;
                if (op == MOJOLEARN_OP_SCORE && (in & MOJOLEARN_INPUT_Y_CODES)) {
                    y = MOJOLEARN_CONFORMANCE_Y_CODES;
                    y_rows = FAM2D_ROWS;
                    y_dtype = MOJOLEARN_DTYPE_I32;
                } else if (op == MOJOLEARN_OP_SCORE && (in & MOJOLEARN_INPUT_Y)) {
                    y = MOJOLEARN_CONFORMANCE_Y;
                    y_rows = FAM2D_ROWS;
                }
                int no_x = (in & MOJOLEARN_INPUT_NO_X) != 0;
                rc = mojolearn_member_call(family, state, op, no_x ? NULL : (const void *)fx, no_x ? 0 : FAM2D_ROWS,
                                           no_x ? 0 : FAM2D_COLS, MOJOLEARN_DTYPE_F32, y, y_rows, y_rows ? 1 : 0,
                                           y_dtype, NULL, 0, 0, dst, dst ? FAM2D_ROWS : 0, dst ? cols : 0, odt,
                                           query >= 0 ? query + 1 : 0, &value);
            }
        }
        if (rc != 0) {
            const char *text = last_error();
            CHECK(fam2d_pending(text) || fam2d_listed(skip, name), "%s.%s refused: %s (its output size: %s)", est, name,
                  text, sizing);
            printf("capi_smoke: fam2d %s.%s not run: %s\n", est, name, text);
        } else if (!sized) {
            CHECK(0, "%s.%s ran with no output size: %s", est, name, sizing);
        } else if (out == MOJOLEARN_OUTPUT_ROWS) {
            CHECK(fam2d_finite(dst, FAM2D_ROWS * cols, odt), "%s.%s: a non-finite output", est, name);
        } else if (out == MOJOLEARN_OUTPUT_SCALAR) {
            CHECK(isfinite(value), "%s.%s: value %g", est, name, value);
        }
        free(dst);
    }
}

/* EVERY attribute of `est` by index over the fitted state: read as stored; float values finite */
static void fam2d_attributes(const char *est, int64_t state) {
    int64_t count = 0, rank = -1, dt = -1;
    char name[64] = "";
    OK(mojolearn_estimator_attribute_info(est, NULL, 0, name, sizeof name, &count, &rank, &dt));
    for (int64_t a = 0; a < count; a++) {
        OK(mojolearn_estimator_attribute_info(est, NULL, a, name, sizeof name, NULL, &rank, &dt));
        int64_t r = 0, c = 0, t = -1;
        if (mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t) != 0) {
            const char *text = last_error();
            /* classes_ of a classifier fitted on class codes (as fam2d_fit fits it) is the adapter's own: the core's
             * stated refusal (core/member_schema_run.mojo SCHEMA_ATTR_LABELS); the labels case of capi_smoke.c
             * `conformance_case` reads it after a fit on numeric labels */
            int codes_fit = strcmp(name, "classes_") == 0 &&
                            strstr(text, "it was fitted on class codes, so its labels are the adapter's own") != NULL;
            /* an attribute Python sets only for other settings (the schema's when_word, lane M-XCL pass 3:
             * SpectralClustering's affinity_matrix_ / n_iter_assign_, SpectralEmbedding's affinity_matrix_ / gamma_
             * for the case's 'nearest_neighbors'): Python's own AttributeError words */
            char absent[160];
            snprintf(absent, sizeof absent, "AttributeError: '%s' object has no attribute '%s'", est, name);
            int not_set = strcmp(text, absent) == 0;
            CHECK(fam2d_pending(text) || codes_fit || not_set, "%s.%s refused: %s", est, name, text);
            printf("capi_smoke: fam2d %s.%s not read: %s\n", est, name, text);
            continue;
        }
        size_t width = (t == MOJOLEARN_DTYPE_F64 || t == MOJOLEARN_DTYPE_I64) ? 8 : (t == MOJOLEARN_DTYPE_U8 ? 1 : 4);
        size_t bytes = (size_t)(r * c) * width;
        unsigned char *buf = (unsigned char *)calloc(bytes > 0 ? bytes : 1, 1);
        OK(mojolearn_estimator_attribute(est, state, name, buf, (int64_t)bytes, -1, &r, &c, &t));
        /* OPTICS.reachability_ is +inf where no point reached the sample (scikit-learn fills it with np.inf and the
         * first sample of the ordering always keeps it): +inf is its value there, a NaN never is */
        int inf_ok = strcmp(est, "OPTICS") == 0 && strcmp(name, "reachability_") == 0;
        for (int64_t i = 0; i < r * c; i++) {
            double v = t == MOJOLEARN_DTYPE_F32 ? (double)((float *)buf)[i]
                       : (t == MOJOLEARN_DTYPE_F64 ? ((double *)buf)[i] : 0.0);
            CHECK(isfinite(v) || (inf_ok && isinf(v) && v > 0), "%s.%s[%lld] is not finite", est, name, (long long)i);
        }
        free(buf);
    }
}

/* the fitted digest (identical library): 64 hex digits, printed for the cross-column comparison; *text 65 bytes */
static void fam2d_digest(const char *est, int64_t family, int64_t state, char *text) {
    text[0] = '\0';
    if (fam2d_mode != MOJOLEARN_MODE_IDENTICAL) return; /* a fast library's state has no digest (devices_case) */
    /* lane CAPI-STATE: served (Python's digest_, 64 hex digits) or refused in words (text ""), as its case says */
    (void)digest_or_refused(est, family, state, text);
}

/* a case: NEW by name with `p`, fit, every method and attribute, the digest of two equal fits; the first state is
 * left fitted in *family / *state for the caller's own checks (the caller frees it) */
static void fam2d_run(const char *est, const fam2d_params *p, const float *fx, const char *skip, int64_t *family,
                      int64_t *state) {
    int64_t f2 = -1, s2 = 0;
    *state = 0;
    OK(fam2d_new(est, p, family, state));
    if (*state == 0) return;
    OK(fam2d_fit(est, *family, *state, fx, 0, NULL, 0, 0));
    char a[65], b[65];
    fam2d_digest(est, *family, *state, a);
    fam2d_methods(est, *family, *state, fx, skip);
    fam2d_attributes(est, *state);
    OK(fam2d_new(est, p, &f2, &s2));
    OK(fam2d_fit(est, f2, s2, fx, 0, NULL, 0, 0));
    fam2d_digest(est, f2, s2, b);
    OK(mojolearn_member_free(f2, s2));
    CHECK(strcmp(a, b) == 0, "%s: two equal fits gave digests %s and %s", est, a, b);
    if (a[0]) printf("capi_smoke: digest %s %s\n", est, a);
}

/* the one refusal of a case: NEW by name with `p`, then (when NEW takes it) the fit; the text is `want` exactly */
static void fam2d_refusal(const char *est, const fam2d_params *p, const float *fx, const char *want) {
    int64_t family = -1, state = 0;
    char got[2048];
    int64_t rc = fam2d_new(est, p, &family, &state);
    if (rc == 0) rc = fam2d_fit(est, family, state, fx, 0, NULL, 0, 0);
    snprintf(got, sizeof got, "%s", last_error());
    if (state != 0) OK(mojolearn_member_free(family, state));
    CHECK(rc != 0, "%s: not refused (want: %s)", est, want);
    if (rc != 0) {
        CHECK(strcmp(got, want) == 0, "%s refusal text\n  got:  %s\n  want: %s", est, got, want);
        printf("capi_smoke: refused as expected (%s): %s\n", est, got);
    }
}

/* the fixture's two groups split: rows 0-5 one label, rows 6-11 another (labels as int32) */
static void fam2d_two_groups(const char *est, const int32_t *labels) {
    int same0 = 1, same1 = 1;
    for (int i = 1; i < 6; i++) same0 = same0 && labels[i] == labels[0];
    for (int i = 7; i < 12; i++) same1 = same1 && labels[i] == labels[6];
    CHECK(same0 && same1 && labels[0] != labels[6], "%s: the two groups did not split (labels %d .. %d, %d .. %d)",
          est, labels[0], labels[5], labels[6], labels[11]);
}

/* fit_predict's training labels of a fitted state (a refit with the same data) */
static void fam2d_labels(const char *est, int64_t family, int64_t state, const float *fx, int32_t *labels) {
    OK(fam2d_fit(est, family, state, fx, MOJOLEARN_OP_PREDICT, labels, 1, MOJOLEARN_DTYPE_I32));
}

/* predict of a fitted state over the fixture, as int32 */
static void fam2d_predict(int64_t family, int64_t state, const float *fx, int32_t *labels) {
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, fx, FAM2D_ROWS, FAM2D_COLS, MOJOLEARN_DTYPE_F32,
                             NULL, 0, 0, 0, NULL, 0, 0, labels, FAM2D_ROWS, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
}

static void fam2d_codes_back(const char *est, const int32_t *labels) {
    for (int i = 0; i < FAM2D_ROWS; i++)
        CHECK(labels[i] == MOJOLEARN_CONFORMANCE_Y_CODES[i], "%s predicts %d for row %d (code %d)", est, labels[i], i,
              MOJOLEARN_CONFORMANCE_Y_CODES[i]);
}

#define FAM2D_I MOJOLEARN_VALUE_INT
#define FAM2D_F MOJOLEARN_VALUE_FLOAT
#define FAM2D_B MOJOLEARN_VALUE_BOOL
#define FAM2D_T MOJOLEARN_VALUE_TEXT

static void smoke_fam2d_neighbors(const float *fx) {
    int64_t family = -1, state = 0;
    int32_t got[FAM2D_ROWS];
    /* NearestNeighbors(n_neighbors=3): fit and export. kneighbors is served since lane M-NBR with TWO outputs (float32
     * distances, int64 ids: scikit-learn's return_distance=True pair), which this one-output method loop does not give:
     * it is in the skip list here and called with both outputs in capi/tests/smoke_p3nbr.h (nbr_kneighbors_case) */
    fam2d_params nn = {1, {"n_neighbors"}, {FAM2D_I}, {3}, {NULL}};
    fam2d_run("NearestNeighbors", &nn, fx, "kneighbors", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    fam2d_params nnb = {1, {"metric"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("NearestNeighbors", &nnb, fx,
                  "mojolearn NearestNeighbors: unknown metric 'bogus'. Implemented: braycurtis, canberra, chebyshev, "
                  "cityblock, correlation, cosine, euclidean, inner_product, jaccard, jensenshannon, l1, l2, linf, lp, "
                  "manhattan, minkowski, minmax, sqeuclidean, tanimoto, taxicab");
    /* KNeighborsClassifier(n_neighbors=3): each training row's three nearest are its own group's: the codes back */
    fam2d_params kc = {1, {"n_neighbors"}, {FAM2D_I}, {3}, {NULL}};
    fam2d_run("KNeighborsClassifier", &kc, fx, "kneighbors", &family, &state);
    if (state) {
        fam2d_predict(family, state, fx, got);
        fam2d_codes_back("KNeighborsClassifier", got);
        OK(mojolearn_member_free(family, state));
    }
    fam2d_params kcb = {1, {"metric"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("KNeighborsClassifier", &kcb, fx,
                  "mojolearn KNeighborsClassifier: unknown metric 'bogus'. Implemented: braycurtis, canberra, chebyshev, "
                  "cityblock, correlation, cosine, euclidean, inner_product, jaccard, jensenshannon, l1, l2, linf, lp, "
                  "manhattan, minkowski, minmax, sqeuclidean, tanimoto, taxicab");
    /* KNeighborsRegressor(n_neighbors=3, weights='distance'): each row's prediction stays in its group's y range */
    fam2d_params kr = {2, {"n_neighbors", "weights"}, {FAM2D_I, FAM2D_T}, {3, 0}, {NULL, "distance"}};
    fam2d_run("KNeighborsRegressor", &kr, fx, "kneighbors", &family, &state);
    if (state) {
        float pred[FAM2D_ROWS];
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, fx, FAM2D_ROWS, FAM2D_COLS, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, 0, NULL, 0, 0, pred, FAM2D_ROWS, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
        for (int i = 0; i < FAM2D_ROWS; i++)
            CHECK(i < 6 ? (pred[i] >= 0.0f && pred[i] <= 5.0f) : (pred[i] >= 6.0f && pred[i] <= 11.0f),
                  "KNeighborsRegressor predicts %g for row %d", pred[i], i);
        OK(mojolearn_member_free(family, state));
    }
    fam2d_params krb = {1, {"weights"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("KNeighborsRegressor", &krb, fx,
                  "mojolearn KNeighborsRegressor: weights='bogus' is not a weighting; use 'uniform' or 'distance'");
}

static void smoke_fam2d_xneighbors(const float *fx, const float *fpos) {
    int64_t family = -1, state = 0;
    int32_t got[FAM2D_ROWS];
    /* NearestCentroid(metric='manhattan'): the codes back (decision_function and predict_proba exist for
     * metric='euclidean' only, scikit-learn's available_if: refused for these settings, any refusal printed;
     * predict_log_proba, served since lane lack-b, is predict_proba's log and refused with it: rt-classical) */
    fam2d_params nc = {1, {"metric"}, {FAM2D_T}, {0}, {"manhattan"}};
    fam2d_run("NearestCentroid", &nc, fx, "decision_function,predict_proba,predict_log_proba", &family, &state);
    if (state) {
        fam2d_predict(family, state, fx, got);
        fam2d_codes_back("NearestCentroid", got);
        /* the two methods ARE refused for metric='manhattan', in the Python door's words (lane AUDIT-CFIX: the
         * method loop above accepts their refusal; this states it; neighbors/neighbors_local_run.mojo
         * `nc_refuse_decision_metric`, bindings/xneighbors_public_door.mojo the same call) */
        static float ncd[FAM2D_ROWS * 8];
        const int64_t nc_ops[2] = {MOJOLEARN_OP_DECISION, MOJOLEARN_OP_PREDICT_PROBA};
        for (int o = 0; o < 2; o++) {
            REFUSED(mojolearn_member_call(family, state, nc_ops[o], fx, FAM2D_ROWS, FAM2D_COLS, MOJOLEARN_DTYPE_F32,
                                          NULL, 0, 0, 0, NULL, 0, 0, ncd, FAM2D_ROWS, 1, MOJOLEARN_DTYPE_F32, 0, NULL),
                    "NearestCentroid(metric='manhattan') decision_function / predict_proba");
            EXPECT_TEXT("AttributeError: decision_function is available for metric='euclidean' only");
        }
        OK(mojolearn_member_free(family, state));
    }
    fam2d_params ncb = {1, {"metric"}, {FAM2D_T}, {0}, {"cosine"}};
    fam2d_refusal("NearestCentroid", &ncb, fx, "NearestCentroid: metric must be 'euclidean' or 'manhattan'");
    /* LocalOutlierFactor(n_neighbors=3): fit, fit_predict (novelty=False); predict, decision_function and
     * score_samples exist only with novelty=True (scikit-learn's available_if: refused in Python's AttributeError
     * words, lane M-XNB; their novelty=True case is capi/tests/smoke_p3xnb.h) */
    fam2d_params lof = {1, {"n_neighbors"}, {FAM2D_I}, {3}, {NULL}};
    fam2d_run("LocalOutlierFactor", &lof, fx, "predict,decision_function,score_samples", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    fam2d_params lofb = {1, {"n_neighbors"}, {FAM2D_I}, {0}, {NULL}};
    fam2d_refusal("LocalOutlierFactor", &lofb, fx, "n_neighbors must be >= 1");
    /* OneClassSVM(nu=0.25, gamma=0.5): predict answers +1 / -1, as int64 labels (the member's predict dtype,
     * core/xneighbors_member.mojo `_out_dtype`; core/schema/xneighbors.json I64[n]) */
    fam2d_params oc = {2, {"nu", "gamma"}, {FAM2D_F, FAM2D_F}, {0.25, 0.5}, {NULL, NULL}};
    fam2d_run("OneClassSVM", &oc, fx, NULL, &family, &state);
    if (state) {
        int64_t ocl[FAM2D_ROWS];
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, fx, FAM2D_ROWS, FAM2D_COLS, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, 0, NULL, 0, 0, ocl, FAM2D_ROWS, 1, MOJOLEARN_DTYPE_I64, 0, NULL));
        for (int i = 0; i < FAM2D_ROWS; i++)
            CHECK(ocl[i] == 1 || ocl[i] == -1, "OneClassSVM predicts %lld for row %d", (long long)ocl[i], i);
        OK(mojolearn_member_free(family, state));
    }
    fam2d_params ocb = {1, {"nu"}, {FAM2D_F}, {0.0}, {NULL}};
    fam2d_refusal("OneClassSVM", &ocb, fx, "nu must be in (0, 1]");
    /* PolynomialCountSketch(n_components=8, random_state=0) */
    fam2d_params pcs = {2, {"n_components", "random_state"}, {FAM2D_I, FAM2D_I}, {8, 0}, {NULL, NULL}};
    fam2d_run("PolynomialCountSketch", &pcs, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    fam2d_params pcsb = {1, {"n_components"}, {FAM2D_T}, {0}, {"x"}};
    fam2d_refusal("PolynomialCountSketch", &pcsb, fx, "ValueError: invalid literal for int() with base 10: 'x'");
    /* AdditiveChi2Sampler(sample_steps=3) on the shifted fixture (its X must be non-negative) */
    fam2d_params ac = {1, {"sample_steps"}, {FAM2D_I}, {3}, {NULL}};
    fam2d_run("AdditiveChi2Sampler", &ac, fpos, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    fam2d_params acb = {1, {"sample_steps"}, {FAM2D_T}, {0}, {"x"}};
    fam2d_refusal("AdditiveChi2Sampler", &acb, fpos, "ValueError: invalid literal for int() with base 10: 'x'");
    /* SkewedChi2Sampler(n_components=8, random_state=0) (X > -skewedness = -1 holds on the fixture) */
    fam2d_params sc = {2, {"n_components", "random_state"}, {FAM2D_I, FAM2D_I}, {8, 0}, {NULL, NULL}};
    fam2d_run("SkewedChi2Sampler", &sc, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    fam2d_params scb = {1, {"n_components"}, {FAM2D_T}, {0}, {"x"}};
    fam2d_refusal("SkewedChi2Sampler", &scb, fx, "ValueError: invalid literal for int() with base 10: 'x'");
    /* KNNImputer(n_neighbors=2): a complete X transforms to itself */
    fam2d_params im = {1, {"n_neighbors"}, {FAM2D_I}, {2}, {NULL}};
    fam2d_run("KNNImputer", &im, fx, NULL, &family, &state);
    if (state) {
        float z[FAM2D_ROWS * FAM2D_COLS];
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, fx, FAM2D_ROWS, FAM2D_COLS, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, 0, NULL, 0, 0, z, FAM2D_ROWS, FAM2D_COLS, MOJOLEARN_DTYPE_F32, 0, NULL));
        for (int i = 0; i < FAM2D_ROWS * FAM2D_COLS; i++)
            CHECK(z[i] == fx[i], "KNNImputer changed a present value: %g -> %g (cell %d)", fx[i], z[i], i);
        OK(mojolearn_member_free(family, state));
    }
    fam2d_params imb = {1, {"weights"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("KNNImputer", &imb, fx, "NotImplementedError: KNNImputer: weights must be 'uniform' or 'distance'");
    /* SVGP(n_inducing=4) on y = the row numbers (predict_f / predict_y write two outputs, the mean and the variance:
     * mojolearn_member_call_named's, run by capi/tests/smoke_p3xnb.h; the method loop's one dst is refused by the
     * member's variance-buffer check) */
    fam2d_params sv = {1, {"n_inducing"}, {FAM2D_I}, {4}, {NULL}};
    fam2d_run("SVGP", &sv, fx, "predict_f,predict_y", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    fam2d_params svb = {1, {"n_inducing"}, {FAM2D_T}, {0}, {"x"}};
    fam2d_refusal("SVGP", &svb, fx, "ValueError: invalid literal for int() with base 10: 'x'");
    /* KernelPCA(n_components=2, kernel='rbf', gamma=0.1) (lane afam2-d: routed on the x_decomp image's eigensolver):
     * transform writes rows x 2, every value finite; the eigenvalues come in decreasing order (the attribute's doc,
     * core/schema/xneighbors.json) */
    fam2d_params kp = {3, {"n_components", "kernel", "gamma"}, {FAM2D_I, FAM2D_T, FAM2D_F}, {2, 0, 0.1},
                       {NULL, "rbf", NULL}};
    fam2d_run("KernelPCA", &kp, fx, NULL, &family, &state);
    if (state) {
        float z[FAM2D_ROWS * 2];
        float lam[2];
        int64_t r = 0, c = 0, t = -1;
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, fx, FAM2D_ROWS, FAM2D_COLS, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, 0, NULL, 0, 0, z, FAM2D_ROWS, 2, MOJOLEARN_DTYPE_F32, 0, NULL));
        for (int i = 0; i < FAM2D_ROWS * 2; i++) CHECK(isfinite(z[i]), "KernelPCA.transform cell %d is %g", i, z[i]);
        OK(mojolearn_estimator_attribute("KernelPCA", state, "eigenvalues_", lam, (int64_t)sizeof lam, -1, &r, &c, &t));
        CHECK(r * c == 2 && lam[0] >= lam[1], "KernelPCA eigenvalues_ (%lld values) %g, %g not decreasing",
              (long long)(r * c), lam[0], lam[1]);
        OK(mojolearn_member_free(family, state));
    }
    /* the kernel admission of the door (bindings/kpca_native_door.mojo:219, the schema's enum_text) */
    fam2d_params kpb = {1, {"kernel"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("KernelPCA", &kpb, fx, "NotImplementedError: KernelPCA: kernel='bogus' is not implemented");
}

static void smoke_fam2d_kmeans(const float *fx) {
    /* KMeans's explicit centres (fam1-d, core/schema/kmeans.json): init='array' with init_centroids [[0,0,0],
     * [10,10,10]] keeps their order: the centres are the two group means (0 and 10) */
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    static const double centroids[6] = {0, 0, 0, 10, 10, 10};
    const char *keys[3] = {"n_clusters", "init", "init_centroids"};
    int64_t kinds[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_ARRAY};
    double numbers[3] = {2, 0, 3};
    int64_t integers[3] = {2, 0, 6};
    const char *texts[3] = {NULL, "array", NULL};
    const double *tuples[3] = {NULL, NULL, centroids};
    OK(mojolearn_estimator_new_named("KMeans", 3, keys, kinds, numbers, integers, texts, tuples, &family, &state));
    if (state) {
        float centers[6];
        OK(fam2d_fit("KMeans", family, state, fx, 0, NULL, 0, 0));
        OK(mojolearn_estimator_attribute("KMeans", state, "cluster_centers_", centers, (int64_t)sizeof centers, -1,
                                         &r, &c, &t));
        for (int j = 0; j < 3; j++)
            CHECK(fabsf(centers[j]) < 0.5f && fabsf(centers[3 + j] - 10.0f) < 0.5f,
                  "KMeans(init=array) centres [%d]: %g, %g", j, centers[j], centers[3 + j]);
        OK(mojolearn_member_free(family, state));
    }
    /* init='array' without init_centroids: the member's own refusal at fit (core/kmeans_member.mojo:435) */
    fam2d_params kb = {1, {"init"}, {FAM2D_T}, {0}, {"array"}};
    fam2d_refusal("KMeans", &kb, fx, "mojolearn: init='array' needs init_centroids");
}

static void smoke_fam2d_clusters(const float *fx) {
    int64_t family = -1, state = 0;
    int32_t labels[FAM2D_ROWS];
    /* MiniBatchKMeans(n_clusters=2, random_state=0, batch_size=6) */
    fam2d_params mb = {3, {"n_clusters", "random_state", "batch_size"}, {FAM2D_I, FAM2D_I, FAM2D_I}, {2, 0, 6},
                       {NULL, NULL, NULL}};
    fam2d_run("MiniBatchKMeans", &mb, fx, NULL, &family, &state);
    if (state) {
        fam2d_labels("MiniBatchKMeans", family, state, fx, labels);
        fam2d_two_groups("MiniBatchKMeans", labels);
        OK(mojolearn_member_free(family, state));
    }
    fam2d_params mbb = {1, {"init"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("MiniBatchKMeans", &mbb, fx, "init must be 'k-means++', 'random' or an array, got 'bogus'");
    /* BisectingKMeans(n_clusters=2, random_state=0) */
    fam2d_params bk = {2, {"n_clusters", "random_state"}, {FAM2D_I, FAM2D_I}, {2, 0}, {NULL, NULL}};
    fam2d_run("BisectingKMeans", &bk, fx, NULL, &family, &state);
    if (state) {
        fam2d_labels("BisectingKMeans", family, state, fx, labels);
        fam2d_two_groups("BisectingKMeans", labels);
        OK(mojolearn_member_free(family, state));
    }
    fam2d_params bkb = {1, {"bisecting_strategy"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("BisectingKMeans", &bkb, fx,
                  "bisecting_strategy must be 'biggest_inertia' or 'largest_cluster', got 'bogus'");
    /* MeanShift(bandwidth=2.0): the groups are 10 apart */
    fam2d_params ms = {1, {"bandwidth"}, {FAM2D_F}, {2.0}, {NULL}};
    fam2d_run("MeanShift", &ms, fx, NULL, &family, &state);
    if (state) {
        fam2d_labels("MeanShift", family, state, fx, labels);
        fam2d_two_groups("MeanShift", labels);
        OK(mojolearn_member_free(family, state));
    }
    fam2d_params msb = {1, {"bandwidth"}, {FAM2D_F}, {-1.0}, {NULL}};
    fam2d_refusal("MeanShift", &msb, fx, "bandwidth needs to be greater than zero or None, got -1.000000");
    /* OPTICS(min_samples=3) */
    fam2d_params op = {1, {"min_samples"}, {FAM2D_I}, {3}, {NULL}};
    fam2d_run("OPTICS", &op, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    fam2d_params opb = {1, {"cluster_method"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("OPTICS", &opb, fx, "cluster_method must be 'xi' or 'dbscan', got 'bogus'");
    /* AffinityPropagation(damping=0.6, random_state=0) */
    fam2d_params ap = {2, {"damping", "random_state"}, {FAM2D_F, FAM2D_I}, {0.6, 0}, {NULL, NULL}};
    fam2d_run("AffinityPropagation", &ap, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    fam2d_params apb = {1, {"damping"}, {FAM2D_F}, {0.25}, {NULL}};
    fam2d_refusal("AffinityPropagation", &apb, fx, "damping must be in [0.5, 1), got 0.25");
    /* BayesianGaussianMixture(n_components=2, random_state=0) */
    fam2d_params bg = {2, {"n_components", "random_state"}, {FAM2D_I, FAM2D_I}, {2, 0}, {NULL, NULL}};
    fam2d_run("BayesianGaussianMixture", &bg, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    fam2d_params bgb = {1, {"weight_concentration_prior_type"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("BayesianGaussianMixture", &bgb, fx,
                  "weight_concentration_prior_type must be 'dirichlet_process' or 'dirichlet_distribution'");
}

static void smoke_fam2d_mixture_density(const float *fx) {
    int64_t family = -1, state = 0;
    int32_t labels[FAM2D_ROWS];
    /* GaussianMixture(n_components=2, random_state=0): the groups split; predict_proba rows sum to one */
    /* sample: X-less with its n_samples keyword and two outputs, which this loop does not size (lane P3-M-MIX:
     * capi/tests/smoke_p3mix.h runs it); bic / aic run here as SCORE queries */
    fam2d_params gm = {2, {"n_components", "random_state"}, {FAM2D_I, FAM2D_I}, {2, 0}, {NULL, NULL}};
    fam2d_run("GaussianMixture", &gm, fx, "sample", &family, &state);
    if (state) {
        fam2d_predict(family, state, fx, labels);
        fam2d_two_groups("GaussianMixture", labels);
        float proba[FAM2D_ROWS * 2];
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, fx, FAM2D_ROWS, FAM2D_COLS,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, proba, FAM2D_ROWS, 2, MOJOLEARN_DTYPE_F32, 0,
                                 NULL));
        for (int i = 0; i < FAM2D_ROWS; i++)
            CHECK(fabsf(proba[2 * i] + proba[2 * i + 1] - 1.0f) <= 1e-4f, "GaussianMixture.predict_proba row %d sums %g",
                  i, proba[2 * i] + proba[2 * i + 1]);
        OK(mojolearn_member_free(family, state));
    }
    fam2d_params gmb = {1, {"init_params"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("GaussianMixture", &gmb, fx,
                  "init_params must be one of ['k-means++', 'kmeans', 'random', 'random_from_data'], got 'bogus'");
    /* the option route's settings (lane P3-M-MIX: served, was refused in words): covariance_type='diag' fits on the
     * x_cluster member's kind 5 inside the mixture member; every method and attribute (sample: the default fit's,
     * refused in the Python door's words, run by capi/tests/smoke_p3mix.h) */
    fam2d_params gmd = {3, {"n_components", "covariance_type", "random_state"}, {FAM2D_I, FAM2D_T, FAM2D_I}, {2, 0, 0},
                        {NULL, "diag", NULL}};
    fam2d_run("GaussianMixture", &gmd, fx, "sample", &family, &state);
    if (state) {
        fam2d_predict(family, state, fx, labels);
        fam2d_two_groups("GaussianMixture(covariance_type='diag')", labels);
        OK(mojolearn_member_free(family, state));
    }
    /* KernelDensity(bandwidth=0.5): score is the sum of score_samples (sample: refused in the class's words, lane
     * P3-M-MIX, run by capi/tests/smoke_p3mix.h) */
    fam2d_params kd = {1, {"bandwidth"}, {FAM2D_F}, {0.5}, {NULL}};
    fam2d_run("KernelDensity", &kd, fx, "sample", &family, &state);
    if (state) {
        float dens[FAM2D_ROWS];
        double score = NAN, sum = 0.0;
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE_SAMPLES, fx, FAM2D_ROWS, FAM2D_COLS,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, dens, FAM2D_ROWS, 1, MOJOLEARN_DTYPE_F32, 0,
                                 NULL));
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, fx, FAM2D_ROWS, FAM2D_COLS, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, 0, NULL, 0, 0, NULL, 0, 0, 0, 0, &score));
        for (int i = 0; i < FAM2D_ROWS; i++) sum += dens[i];
        CHECK(fabs(score - sum) <= 1e-3 * (1.0 + fabs(sum)), "KernelDensity.score %g, sum of score_samples %g", score,
              sum);
        OK(mojolearn_member_free(family, state));
    }
    fam2d_params kdb = {1, {"algorithm"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("KernelDensity", &kdb, fx,
                  "mojolearn KernelDensity: algorithm='bogus' is refused; this is cuML's brute-force KDE, there is no "
                  "tree to choose");
    /* DBSCAN(eps=1.0, min_samples=2, prediction_data=True): two clusters, no noise; predict serves the fit */
    fam2d_params db = {3, {"eps", "min_samples", "prediction_data"}, {FAM2D_F, FAM2D_I, FAM2D_B}, {1.0, 2, 1},
                       {NULL, NULL, NULL}};
    fam2d_run("DBSCAN", &db, fx, NULL, &family, &state);
    if (state) {
        fam2d_labels("DBSCAN", family, state, fx, labels);
        fam2d_two_groups("DBSCAN", labels);
        CHECK(labels[0] >= 0 && labels[6] >= 0, "DBSCAN marked a group as noise (%d, %d)", labels[0], labels[6]);
        OK(mojolearn_member_free(family, state));
    }
    fam2d_params dbb = {1, {"eps"}, {FAM2D_F}, {0.0}, {NULL}};
    fam2d_refusal("DBSCAN", &dbb, fx, "mojolearn DBSCAN eps must be positive");
}

static void smoke_fam2d_hierarchy_spectral(const float *fx) {
    int64_t family = -1, state = 0;
    int32_t labels[FAM2D_ROWS];
    /* AgglomerativeClustering(n_clusters=2, linkage='single', prediction_data=True): the solver route (single +
     * euclidean, the only settings predict serves) */
    fam2d_params ag = {3, {"n_clusters", "linkage", "prediction_data"}, {FAM2D_I, FAM2D_T, FAM2D_B}, {2, 0, 1},
                       {NULL, "single", NULL}};
    fam2d_run("AgglomerativeClustering", &ag, fx, NULL, &family, &state);
    if (state) {
        fam2d_labels("AgglomerativeClustering", family, state, fx, labels);
        fam2d_two_groups("AgglomerativeClustering", labels);
        OK(mojolearn_member_free(family, state));
    }
    /* AgglomerativeClustering() with every default (lane LINKAGE-WARD, Andrew 2026-12-06): the default linkage is
     * 'ward', scikit-learn's (core/schema/hierarchy.json). The schema's default reads 'ward'; the default fit (the
     * x_cluster tree route, n_clusters=2) splits the two groups; predict on it is refused in core's words
     * (cluster/cfb_agglo_run.mojo AGGLO_PREDICT_RULE_TEXT: ward has no predict rule). Lane AUDIT-WARD: with
     * prediction_data=True the FIT is refused (prediction_data's refuse_when, AGGLO_PREDICTION_DATA_RULE_TEXT), and
     * past 46,340 rows the tree route's dense n x n bound refuses before any allocation (agglo_check_tree_rows).
     * Texts read from the core path: the member's Error text reaches mojolearn_core_last_error unchanged
     * (capi/mojolearn_core_capi.mojo `_refused`), "NotImplementedError: " prefix included, as KNNImputer's above;
     * mojolearn_estimator_param writes an enum default's text with kind SCHEMA_VALUE_TEXT == MOJOLEARN_VALUE_TEXT (3) */
    {
        int64_t afam = -1, akind = -1, an = 0, reads = -1, dkind = -1;
        double dnum = 0;
        char pname[64], dtext[64];
        int found = 0;
        OK(mojolearn_estimator_describe("AgglomerativeClustering", &afam, &akind, &an));
        for (int64_t i = 0; i < an; i++) {
            OK(mojolearn_estimator_param("AgglomerativeClustering", i, pname, sizeof pname, &reads, &dkind, &dnum, dtext,
                                         sizeof dtext));
            if (strcmp(pname, "linkage") != 0) continue;
            found = 1;
            CHECK(dkind == MOJOLEARN_VALUE_TEXT && strcmp(dtext, "ward") == 0,
                  "AgglomerativeClustering linkage default '%s' (kind %lld), want 'ward'", dtext, (long long)dkind);
        }
        CHECK(found, "AgglomerativeClustering lists no linkage parameter");
    }
    fam2d_params agd = {0, {NULL}, {0}, {0}, {NULL}};
    fam2d_run("AgglomerativeClustering", &agd, fx, "predict", &family, &state);
    if (state) {
        fam2d_labels("AgglomerativeClustering", family, state, fx, labels);  /* est is the NAME (it reads the fit method) */
        fam2d_two_groups("AgglomerativeClustering() (ward)", labels);
        REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, fx, FAM2D_ROWS, FAM2D_COLS, MOJOLEARN_DTYPE_F32,
                                      NULL, 0, 0, 0, NULL, 0, 0, labels, FAM2D_ROWS, 1, MOJOLEARN_DTYPE_I32, 0, NULL),
                "AgglomerativeClustering() predict with the default linkage 'ward'");
        EXPECT_TEXT("NotImplementedError: mojolearn AgglomerativeClustering.predict: only linkage='single' with "
                    "metric='euclidean' or 'l2' has a predict rule (the cluster of the nearest training row, DEVIATION "
                    "2740); fit with AgglomerativeClustering(linkage='single', prediction_data=True) to predict");
        OK(mojolearn_member_free(family, state));
    }
    /* prediction_data=True with the default linkage: NEW takes it (its stage is fit_xy), the fit refuses */
    fam2d_params agp = {1, {"prediction_data"}, {FAM2D_B}, {1}, {NULL}};
    fam2d_refusal("AgglomerativeClustering", &agp, fx,
                  "NotImplementedError: mojolearn AgglomerativeClustering: prediction_data=True needs linkage='single' "
                  "with metric='euclidean' or 'l2', the only settings with a predict rule (the cluster of the nearest "
                  "training row, DEVIATION 2740); fit with AgglomerativeClustering(linkage='single', "
                  "prediction_data=True), or leave prediction_data=False");
    /* the tree route's dense bound: 46,341 rows x 1 (zeros, 185 KB) refused before the 8.0 GiB matrix is allocated */
    {
        static float big[46341];
        int64_t bfam = -1, bstate = 0;
        OK(fam2d_new("AgglomerativeClustering", &agd, &bfam, &bstate));
        if (bstate) {
            REFUSED(mojolearn_member_fit(bfam, bstate, big, 46341, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                         MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0,
                                         NULL, NULL, NULL, NULL, NULL, NULL),
                    "AgglomerativeClustering() fit of 46,341 rows (the tree route's dense bound)");
            EXPECT_TEXT("mojolearn AgglomerativeClustering: n_rows=46341 > 46340; linkage='ward' builds its tree from "
                        "the dense n x n float32 dissimilarity matrix (8.0 GiB at this n), whose 32-bit index "
                        "overflows past that (x_cluster/device_ops.mojo agglo_merge refuses it by name too). Fit at "
                        "most 46340 rows (a sample of X), or use a clustering that keeps no n x n matrix (KMeans, "
                        "MiniBatchKMeans, BisectingKMeans or HDBSCAN)");
            OK(mojolearn_member_free(bfam, bstate));
        }
    }
    fam2d_params agb = {1, {"linkage"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("AgglomerativeClustering", &agb, fx,
                  "linkage must be one of ['average', 'complete', 'single', 'ward'], got 'bogus'");
    /* SpectralClustering(n_clusters=2, affinity='nearest_neighbors', n_neighbors=3, random_state=0): the groups
     * split (predict needs prediction data, which these settings do not ask for: any refusal is printed) */
    fam2d_params sc = {4, {"n_clusters", "affinity", "n_neighbors", "random_state"}, {FAM2D_I, FAM2D_T, FAM2D_I, FAM2D_I},
                       {2, 0, 3, 0}, {NULL, "nearest_neighbors", NULL, NULL}};
    fam2d_run("SpectralClustering", &sc, fx, "predict", &family, &state);
    if (state) {
        fam2d_labels("SpectralClustering", family, state, fx, labels);
        fam2d_two_groups("SpectralClustering", labels);
        OK(mojolearn_member_free(family, state));
    }
    fam2d_params scb = {1, {"assign_labels"}, {FAM2D_T}, {0}, {"bogus"}};
    fam2d_refusal("SpectralClustering", &scb, fx,
                  "mojolearn SpectralClustering: assign_labels='bogus' must be one of ['kmeans', 'discretize', "
                  "'cluster_qr']");
    /* SpectralEmbedding(n_components=2, n_neighbors=3, random_state=0) */
    fam2d_params se = {3, {"n_components", "n_neighbors", "random_state"}, {FAM2D_I, FAM2D_I, FAM2D_I}, {2, 3, 0},
                       {NULL, NULL, NULL}};
    fam2d_run("SpectralEmbedding", &se, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    fam2d_params seb = {1, {"n_components"}, {FAM2D_I}, {0}, {NULL}};
    fam2d_refusal("SpectralEmbedding", &seb, fx, "mojolearn SpectralEmbedding: n_components must be at least 1");
}

static void smoke_fam2d(void) {
    int64_t device = -1, vendor = -1;
    OK(mojolearn_core_column(&device, &vendor, &fam2d_mode));
    const float *fx = MOJOLEARN_CONFORMANCE_X;
    float fpos[FAM2D_ROWS * FAM2D_COLS]; /* the fixture shifted by +1: non-negative (AdditiveChi2Sampler) */
    for (int i = 0; i < FAM2D_ROWS * FAM2D_COLS; i++) fpos[i] = fx[i] + 1.0f;
    smoke_fam2d_neighbors(fx);
    smoke_fam2d_xneighbors(fx, fpos);
    smoke_fam2d_kmeans(fx);
    smoke_fam2d_clusters(fx);
    smoke_fam2d_mixture_density(fx);
    smoke_fam2d_hierarchy_spectral(fx);
    /* No c_pending class is left in these families (lane W2-CAPI, 2026-12-06): LabelPropagation / LabelSpreading are
       smoke_p3xnb.h's, RadiusNeighbors* and IVFIndex smoke_p3nbr.h's (lane M-NBR), HDBSCAN smoke_p3hdb.h's (lane M-HDB,
       wired by W2-CAPI; audit-p3-m-hdb's SHARED NEED 4). HDBSCAN constructs here: a served class, not a refusal. */
    int64_t hdb_family = -1, hdb_state = 0;
    OK(mojolearn_estimator_new_named("HDBSCAN", 0, NULL, NULL, NULL, NULL, NULL, NULL, &hdb_family, &hdb_state));
    if (hdb_state != 0) OK(mojolearn_member_free(hdb_family, hdb_state));
}

#endif /* MOJOLEARN_SMOKE_FAM2D_H */

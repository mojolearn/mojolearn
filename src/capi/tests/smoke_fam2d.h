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
 * Lane csmoke2-a (2026-12-09): the two equal fits' one digest, every class's refusal and the expressible properties
 * (codes back, a +1 / -1 predict, KNNImputer's identity, KernelPCA's transform and eigenvalue order, KMeans's explicit
 * centres, GaussianMixture's probability rows, DBSCAN's no-noise labels, the ward predict refusal) moved to
 * member_cases_csmoke_a.json (fam2d_*; C recoverable at 830ccb6d3b). Here stay the walk (FORM W, the generic E
 * record's job) and the describe / param entries (C interface). Lane conv-a (2026-12-09): the checks that waited on
 * version 2 (the two groups split, KNeighborsRegressor's range per row group, KernelDensity's score = the sum of
 * score_samples, the 46,341-row refusal by a fill rule, HDBSCAN's bare make) moved to member_cases_conv_a.json
 * (fam2d_*; C recoverable at 5962180d95).
 * Not served: none left. HDBSCAN is served since lane M-HDB (capi/tests/smoke_p3hdb.h, wired by W2-CAPI).
 * LabelPropagation / LabelSpreading are served since lane M-XNB (their cases, with the
 * unlabeled -1, are member cases p3xnb_*); RadiusNeighbors* and IVFIndex since lane M-NBR (smoke_p3nbr.h). KernelPCA is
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
            if (state_attribute(state, name)) continue;
            const char *text = last_error();
            /* (lane fix-round2: classes_ of a classifier fitted on class codes, as fam2d_fit fits it, is served: the
             * codes 0 .. k-1, core/member_schema_run.mojo SCHEMA_ATTR_LABELS; its refusal is no longer allowed here) */
            /* an attribute Python sets only for other settings (the schema's when_word, lane M-XCL pass 3:
             * SpectralClustering's affinity_matrix_ / n_iter_assign_, SpectralEmbedding's affinity_matrix_ / gamma_
             * for the case's 'nearest_neighbors'): Python's own AttributeError words */
            char absent[160];
            snprintf(absent, sizeof absent, "AttributeError: '%s' object has no attribute '%s'", est, name);
            /* lane w694: or the reference's own words for an attribute served only under another setting, which name
               the attribute and say which setting (scikit-learn's "AttributeError: coef_ is only available when using
               a linear kernel" for OneClassSVM's default RBF kernel, lane w520-s2 f858f52f22; AgglomerativeClustering's
               linkage_matrix_ "... (it needs the merge distances: fit with compute_distances=True or a
               distance_threshold)", lane w530-t9 c694ba722a): an AttributeError naming the attribute, no other
               error */
            int not_set = strcmp(text, absent) == 0
                          || (strncmp(text, "AttributeError: ", 16) == 0 && strstr(text, name) != NULL);
            CHECK(fam2d_pending(text) || not_set, "%s.%s refused: %s", est, name, text);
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

/* a case: NEW by name with `p`, fit, every method and attribute (FORM W: the walk stays here), the digest printed; the
 * state is left fitted in *family / *state for the caller's own checks (the caller frees it). The two equal fits' one
 * digest and each class's refusal are member cases (member_cases_csmoke_a.json fam2d_*, lane csmoke2-a) */
static void fam2d_run(const char *est, const fam2d_params *p, const float *fx, const char *skip, int64_t *family,
                      int64_t *state) {
    *state = 0;
    OK(fam2d_new(est, p, family, state));
    if (*state == 0) return;
    OK(fam2d_fit(est, *family, *state, fx, 0, NULL, 0, 0));
    char a[65];
    fam2d_digest(est, *family, *state, a);
    fam2d_methods(est, *family, *state, fx, skip);
    fam2d_attributes(est, *state);
    if (a[0]) printf("capi_smoke: digest %s %s\n", est, a);
}

/* (the two groups split, KNeighborsRegressor's per-group ranges, KernelDensity's score = the sum of score_samples,
   the 46,341-row refusal and HDBSCAN's bare make: member cases fam2d_* in member_cases_conv_a.json, lane conv-a) */

#define FAM2D_I MOJOLEARN_VALUE_INT
#define FAM2D_F MOJOLEARN_VALUE_FLOAT
#define FAM2D_B MOJOLEARN_VALUE_BOOL
#define FAM2D_T MOJOLEARN_VALUE_TEXT

static void smoke_fam2d_neighbors(const float *fx) {
    int64_t family = -1, state = 0;
    /* NearestNeighbors(n_neighbors=3): fit and export. kneighbors is served since lane M-NBR with TWO outputs (float32
     * distances, int64 ids: scikit-learn's return_distance=True pair), which this one-output method loop does not give:
     * it is in the skip list here and called with both outputs in capi/tests/smoke_p3nbr.h (nbr_kneighbors_case) */
    fam2d_params nn = {1, {"n_neighbors"}, {FAM2D_I}, {3}, {NULL}};
    fam2d_run("NearestNeighbors", &nn, fx, "kneighbors", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* KNeighborsClassifier(n_neighbors=3) (its codes back: member case fam2d_neighbors_kneighborsclassifier) */
    fam2d_params kc = {1, {"n_neighbors"}, {FAM2D_I}, {3}, {NULL}};
    fam2d_run("KNeighborsClassifier", &kc, fx, "kneighbors", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* KNeighborsRegressor(n_neighbors=3, weights='distance') (its per-group ranges: member case
     * fam2d_neighbors_kneighborsregressor_group_ranges) */
    fam2d_params kr = {2, {"n_neighbors", "weights"}, {FAM2D_I, FAM2D_T}, {3, 0}, {NULL, "distance"}};
    fam2d_run("KNeighborsRegressor", &kr, fx, "kneighbors", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
}

static void smoke_fam2d_xneighbors(const float *fx, const float *fpos) {
    int64_t family = -1, state = 0;
    /* NearestCentroid(metric='manhattan'): decision_function and predict_proba exist for metric='euclidean' only
     * (scikit-learn's available_if: refused for these settings, any refusal printed; predict_log_proba, served since
     * lane lack-b, is predict_proba's log and refused with it: rt-classical). The codes back and the two refusals'
     * exact words: member case fam2d_xneighbors_nearestcentroid */
    fam2d_params nc = {1, {"metric"}, {FAM2D_T}, {0}, {"manhattan"}};
    fam2d_run("NearestCentroid", &nc, fx, "decision_function,predict_proba,predict_log_proba", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* LocalOutlierFactor(n_neighbors=3): fit, fit_predict (novelty=False); predict, decision_function and
     * score_samples exist only with novelty=True (scikit-learn's available_if: refused in Python's AttributeError
     * words, lane M-XNB; their novelty=True case is member case p3xnb_*). kneighbors (lane w520-s2) answers TWO
     * outputs, distances and indices, which this one-output loop does not give (as NearestNeighbors' above): skipped
     * here, judged with both outputs in member case csmoke_b.p3nbr_kneighbors_local_outlier_factor (lane w694) */
    fam2d_params lof = {1, {"n_neighbors"}, {FAM2D_I}, {3}, {NULL}};
    fam2d_run("LocalOutlierFactor", &lof, fx, "predict,decision_function,score_samples,kneighbors", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* OneClassSVM(nu=0.25, gamma=0.5) (predict in {+1, -1}: member case fam2d_xneighbors_oneclasssvm) */
    fam2d_params oc = {2, {"nu", "gamma"}, {FAM2D_F, FAM2D_F}, {0.25, 0.5}, {NULL, NULL}};
    fam2d_run("OneClassSVM", &oc, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* PolynomialCountSketch(n_components=8, random_state=0) */
    fam2d_params pcs = {2, {"n_components", "random_state"}, {FAM2D_I, FAM2D_I}, {8, 0}, {NULL, NULL}};
    fam2d_run("PolynomialCountSketch", &pcs, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* AdditiveChi2Sampler(sample_steps=3) on the shifted fixture (its X must be non-negative) */
    fam2d_params ac = {1, {"sample_steps"}, {FAM2D_I}, {3}, {NULL}};
    fam2d_run("AdditiveChi2Sampler", &ac, fpos, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* SkewedChi2Sampler(n_components=8, random_state=0) (X > -skewedness = -1 holds on the fixture) */
    fam2d_params sc = {2, {"n_components", "random_state"}, {FAM2D_I, FAM2D_I}, {8, 0}, {NULL, NULL}};
    fam2d_run("SkewedChi2Sampler", &sc, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* KNNImputer(n_neighbors=2) (a complete X transforms to itself: member case fam2d_xneighbors_knnimputer) */
    fam2d_params im = {1, {"n_neighbors"}, {FAM2D_I}, {2}, {NULL}};
    fam2d_run("KNNImputer", &im, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* SVGP(n_inducing=4) on y = the row numbers (predict_f / predict_y write two outputs, the mean and the variance:
     * mojolearn_member_call_named's, run by capi/tests/smoke_p3xnb.h; the method loop's one dst is refused by the
     * member's variance-buffer check) */
    fam2d_params sv = {1, {"n_inducing"}, {FAM2D_I}, {4}, {NULL}};
    fam2d_run("SVGP", &sv, fx, "predict_f,predict_y", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* KernelPCA(n_components=2, kernel='rbf', gamma=0.1) (lane afam2-d: routed on the x_decomp image's eigensolver;
     * transform 12 x 2 finite, eigenvalues_ decreasing: member case fam2d_xneighbors_kernelpca). Lane w17-core:
     * fit_inverse_transform=True, so the method loop's inverse_transform runs (lane w7-core serves the pre-image map);
     * without it the core refuses as scikit-learn does ("The fit_inverse_transform parameter was not set to True ...",
     * cpc1-0092 c.log); n_components FAM2D_COLS, so the loop's one X (rows x FAM2D_COLS) is also a transformed X of
     * the width inverse_transform takes */
    fam2d_params kp = {4, {"n_components", "kernel", "gamma", "fit_inverse_transform"},
                       {FAM2D_I, FAM2D_T, FAM2D_F, FAM2D_B}, {FAM2D_COLS, 0, 0.1, 1}, {NULL, "rbf", NULL, NULL}};
    fam2d_run("KernelPCA", &kp, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
}

/* (KMeans's explicit centres and its init='array' refusal: member cases fam2d_kmeans_explicit_centres /
   fam2d_kmeans_array_without_centroids, lane csmoke2-a) */

static void smoke_fam2d_clusters(const float *fx) {
    int64_t family = -1, state = 0;
    /* MiniBatchKMeans(n_clusters=2, random_state=0, batch_size=6) (the two groups split: member case
     * fam2d_two_groups_minibatchkmeans) */
    fam2d_params mb = {3, {"n_clusters", "random_state", "batch_size"}, {FAM2D_I, FAM2D_I, FAM2D_I}, {2, 0, 6},
                       {NULL, NULL, NULL}};
    fam2d_run("MiniBatchKMeans", &mb, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* BisectingKMeans(n_clusters=2, random_state=0) (fam2d_two_groups_bisectingkmeans) */
    fam2d_params bk = {2, {"n_clusters", "random_state"}, {FAM2D_I, FAM2D_I}, {2, 0}, {NULL, NULL}};
    fam2d_run("BisectingKMeans", &bk, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* MeanShift(bandwidth=2.0): the groups are 10 apart (fam2d_two_groups_meanshift) */
    fam2d_params ms = {1, {"bandwidth"}, {FAM2D_F}, {2.0}, {NULL}};
    fam2d_run("MeanShift", &ms, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* OPTICS(min_samples=3) */
    fam2d_params op = {1, {"min_samples"}, {FAM2D_I}, {3}, {NULL}};
    fam2d_run("OPTICS", &op, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* AffinityPropagation(damping=0.6, random_state=0) */
    fam2d_params ap = {2, {"damping", "random_state"}, {FAM2D_F, FAM2D_I}, {0.6, 0}, {NULL, NULL}};
    fam2d_run("AffinityPropagation", &ap, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* BayesianGaussianMixture(n_components=2, random_state=0) */
    fam2d_params bg = {2, {"n_components", "random_state"}, {FAM2D_I, FAM2D_I}, {2, 0}, {NULL, NULL}};
    fam2d_run("BayesianGaussianMixture", &bg, fx, "sample", &family, &state); /* as GaussianMixture: two outputs by name */
    if (state) OK(mojolearn_member_free(family, state));
}

static void smoke_fam2d_mixture_density(const float *fx) {
    int64_t family = -1, state = 0;
    /* GaussianMixture(n_components=2, random_state=0): the groups split (fam2d_two_groups_gaussianmixture) */
    /* sample: X-less with its n_samples keyword and two outputs, which this loop does not size (lane P3-M-MIX:
     * capi/tests/smoke_p3mix.h runs it); bic / aic run here as SCORE queries */
    fam2d_params gm = {2, {"n_components", "random_state"}, {FAM2D_I, FAM2D_I}, {2, 0}, {NULL, NULL}};
    fam2d_run("GaussianMixture", &gm, fx, "sample", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* the option route's settings (lane P3-M-MIX: served, was refused in words): covariance_type='diag' fits on the
     * x_cluster member's kind 5 inside the mixture member; every method and attribute (sample: the default fit's,
     * refused in the Python door's words, run by capi/tests/smoke_p3mix.h) */
    fam2d_params gmd = {3, {"n_components", "covariance_type", "random_state"}, {FAM2D_I, FAM2D_T, FAM2D_I}, {2, 0, 0},
                        {NULL, "diag", NULL}};
    fam2d_run("GaussianMixture", &gmd, fx, "sample", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* KernelDensity(bandwidth=0.5) (score = the sum of score_samples: member case fam2d_mixture_density_kde_score_sum;
     * sample: refused in the class's words, lane P3-M-MIX, run by capi/tests/smoke_p3mix.h) */
    fam2d_params kd = {1, {"bandwidth"}, {FAM2D_F}, {0.5}, {NULL}};
    fam2d_run("KernelDensity", &kd, fx, "sample", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* DBSCAN(eps=1.0, min_samples=2, prediction_data=True): two clusters (no noise: member case
     * fam2d_mixture_density_dbscan; the split: fam2d_two_groups_dbscan); predict serves the fit */
    fam2d_params db = {3, {"eps", "min_samples", "prediction_data"}, {FAM2D_F, FAM2D_I, FAM2D_B}, {1.0, 2, 1},
                       {NULL, NULL, NULL}};
    fam2d_run("DBSCAN", &db, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
}

static void smoke_fam2d_hierarchy_spectral(const float *fx) {
    int64_t family = -1, state = 0;
    /* AgglomerativeClustering(n_clusters=2, linkage='single', prediction_data=True): the solver route (single +
     * euclidean, the only settings predict serves) (the split: fam2d_two_groups_agglomerative_single) */
    fam2d_params ag = {3, {"n_clusters", "linkage", "prediction_data"}, {FAM2D_I, FAM2D_T, FAM2D_B}, {2, 0, 1},
                       {NULL, "single", NULL}};
    fam2d_run("AgglomerativeClustering", &ag, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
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
    /* (the split: fam2d_two_groups_agglomerative_ward; predict on it refused in Python's AttributeError words: member
     * case fam2d_hierarchy_agglomerative_ward; the 46,341-row dense bound: fam2d_hierarchy_ward_dense_bound) */
    if (state) OK(mojolearn_member_free(family, state));
    /* SpectralClustering(n_clusters=2, affinity='nearest_neighbors', n_neighbors=3, random_state=0) (the split:
     * fam2d_two_groups_spectralclustering; predict needs prediction data, which these settings do not ask for: any
     * refusal is printed) */
    fam2d_params sc = {4, {"n_clusters", "affinity", "n_neighbors", "random_state"}, {FAM2D_I, FAM2D_T, FAM2D_I, FAM2D_I},
                       {2, 0, 3, 0}, {NULL, "nearest_neighbors", NULL, NULL}};
    fam2d_run("SpectralClustering", &sc, fx, "predict", &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
    /* SpectralEmbedding(n_components=2, n_neighbors=3, random_state=0) */
    fam2d_params se = {3, {"n_components", "n_neighbors", "random_state"}, {FAM2D_I, FAM2D_I, FAM2D_I}, {2, 3, 0},
                       {NULL, NULL, NULL}};
    fam2d_run("SpectralEmbedding", &se, fx, NULL, &family, &state);
    if (state) OK(mojolearn_member_free(family, state));
}

static void smoke_fam2d(void) {
    int64_t device = -1, vendor = -1;
    OK(mojolearn_core_column(&device, &vendor, &fam2d_mode));
    const float *fx = MOJOLEARN_CONFORMANCE_X;
    float fpos[FAM2D_ROWS * FAM2D_COLS]; /* the fixture shifted by +1: non-negative (AdditiveChi2Sampler) */
    for (int i = 0; i < FAM2D_ROWS * FAM2D_COLS; i++) fpos[i] = fx[i] + 1.0f;
    smoke_fam2d_neighbors(fx);
    smoke_fam2d_xneighbors(fx, fpos);
    smoke_fam2d_clusters(fx);
    smoke_fam2d_mixture_density(fx);
    smoke_fam2d_hierarchy_spectral(fx);
    /* No c_pending class is left in these families (lane W2-CAPI, 2026-12-06): LabelPropagation / LabelSpreading are
       member cases p3xnb_*, RadiusNeighbors* and IVFIndex smoke_p3nbr.h's (lane M-NBR), HDBSCAN smoke_p3hdb.h's (lane M-HDB,
       wired by W2-CAPI). HDBSCAN's bare make: member case fam2d_hdbscan_bare_make (lane conv-a). */
}

#endif /* MOJOLEARN_SMOKE_FAM2D_H */

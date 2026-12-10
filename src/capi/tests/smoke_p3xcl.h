/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3xcl.h: lane M-XCL (pass 3, wave 1) THROUGH C. Included by capi/tests/capi_smoke.c AFTER its macros
 * (CHECK, OK, EXPECT_TEXT, last_error, digest_or_refused) and called as `smoke_p3xcl();` from main (W1's wiring
 * line). Every member is made with the library's default device, so the smoke linked against a GPU library runs
 * every case on that GPU.
 *
 * The fixture is the conformance one (12 rows x 3: two groups of six around 0 and 10; y codes 0 x 6, 1 x 6).
 * Expectations are PROPERTIES of the fixture (the two groups split, a count, a shape) or the exact refusal texts of
 * the Python doors (file:line beside each); no number is invented.
 *
 * Lane conv-b (2026-12-09) moved the partial_fit, array-parameter, new-kind and parity checks to member cases
 * conv_b.p3xcl_* of capi/tests/member_cases_conv_b.json (recoverable at 5962180d95). What stays here:
 *   - every attribute walk by index (mojolearn_estimator_attribute_info: the C interface itself) of Harmony,
 *     SelfOrganizingMap, FlowSOM and BayesianGaussianMixture;
 *   - BayesianGaussianMixture's covariance_type-shaped attributes as rows x cols the attribute entry answers (a 1-D
 *     (k,) attribute read as 1 x k: no case form names that view), with its warm_start fits;
 *   - Harmony over two TEXT covariates (a TEXT y of two columns: no case form).
 */
#ifndef MOJOLEARN_SMOKE_P3XCL_H
#define MOJOLEARN_SMOKE_P3XCL_H

#define P3XCL_ROWS MOJOLEARN_CONFORMANCE_ROWS
#define P3XCL_COLS MOJOLEARN_CONFORMANCE_COLS
#define P3XCL_MAXP 6
#define P3XCL_I MOJOLEARN_VALUE_INT
#define P3XCL_F MOJOLEARN_VALUE_FLOAT
#define P3XCL_B MOJOLEARN_VALUE_BOOL
#define P3XCL_T MOJOLEARN_VALUE_TEXT
#define P3XCL_A MOJOLEARN_VALUE_ARRAY

typedef struct {
    int n;
    const char *keys[P3XCL_MAXP];
    int64_t kinds[P3XCL_MAXP];
    double numbers[P3XCL_MAXP];     /* a FLOAT / BOOL value; an ARRAY's columns (0: a vector) */
    int64_t integers[P3XCL_MAXP];   /* an INT value; an ARRAY's element count */
    const char *texts[P3XCL_MAXP];
    const double *tuples[P3XCL_MAXP]; /* an ARRAY's elements, row-major */
} p3xcl_params;

static int64_t p3xcl_new(const char *est, const p3xcl_params *p, int64_t *family, int64_t *state) {
    *state = 0;
    return mojolearn_estimator_new_named(est, p->n, p->keys, p->kinds, p->numbers, p->integers, p->texts, p->tuples,
                                         family, state);
}

/* a fit (flags 0) or a partial_fit step (MOJOLEARN_OP_PARTIAL_FIT) on `rows` x `cols` X; y as given */
static int64_t p3xcl_fit(int64_t family, int64_t state, const float *x, int64_t rows, int64_t cols, int64_t flags,
                         const void *y, int64_t y_rows, int64_t y_cols, int64_t y_dtype, int64_t classes,
                         int64_t fit_output, void *dst, int64_t dst_cols, int64_t dst_dtype) {
    return mojolearn_member_fit(family, state, x, rows, cols, MOJOLEARN_DTYPE_F32, y, y_rows, y_cols, y_dtype, NULL, 0,
                                MOJOLEARN_DTYPE_F32, classes, flags, fit_output, dst, dst ? rows : 0,
                                dst ? dst_cols : 0, dst_dtype, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* a scalar attribute (float64 or int64 as stored) as a double; NAN when refused (the refusal is counted) */
static double p3xcl_scalar(const char *est, int64_t state, const char *name) {
    int64_t r = 0, c = 0, t = -1;
    unsigned char buf[8] = {0};
    int64_t rc = mojolearn_estimator_attribute(est, state, name, buf, 8, -1, &r, &c, &t);
    CHECK(rc == 0, "%s.%s refused: %s", est, name, last_error());
    if (rc != 0) return NAN;
    CHECK(r * c == 1, "%s.%s is %lld x %lld, not a scalar", est, name, (long long)r, (long long)c);
    if (t == MOJOLEARN_DTYPE_I64) return (double)*(int64_t *)buf;
    if (t == MOJOLEARN_DTYPE_U8) return (double)buf[0];
    return *(double *)buf;
}

/* an array attribute's shape (rows x cols as read; -1 when refused, the refusal counted) and its values finite */
static void p3xcl_shape(const char *est, int64_t state, const char *name, int64_t *rows, int64_t *cols) {
    int64_t r = 0, c = 0, t = -1;
    *rows = -1;
    *cols = -1;
    if (mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t) != 0) {
        CHECK(0, "%s.%s refused: %s", est, name, last_error());
        return;
    }
    size_t width = (t == MOJOLEARN_DTYPE_F64 || t == MOJOLEARN_DTYPE_I64) ? 8 : (t == MOJOLEARN_DTYPE_U8 ? 1 : 4);
    size_t bytes = (size_t)(r * c) * width;
    unsigned char *buf = (unsigned char *)calloc(bytes > 0 ? bytes : 1, 1);
    OK(mojolearn_estimator_attribute(est, state, name, buf, (int64_t)bytes, -1, &r, &c, &t));
    for (int64_t i = 0; i < r * c; i++) {
        double v = t == MOJOLEARN_DTYPE_F32 ? (double)((float *)buf)[i] : (t == MOJOLEARN_DTYPE_F64 ? ((double *)buf)[i] : 0.0);
        CHECK(isfinite(v), "%s.%s[%lld] is not finite", est, name, (long long)i);
    }
    free(buf);
    *rows = r;
    *cols = c;
}

/* every attribute of `est` by index: read (finite), or refused in a c_pending's / Python's AttributeError words */
static void p3xcl_attributes(const char *est, int64_t state) {
    int64_t count = 0, rank = -1, dt = -1;
    char name[64] = "";
    OK(mojolearn_estimator_attribute_info(est, NULL, 0, name, sizeof name, &count, &rank, &dt));
    for (int64_t a = 0; a < count; a++) {
        OK(mojolearn_estimator_attribute_info(est, NULL, a, name, sizeof name, NULL, &rank, &dt));
        int64_t r = 0, c = 0, t = -1;
        if (mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t) != 0) {
            const char *text = last_error();
            char absent[160];
            snprintf(absent, sizeof absent, "AttributeError: '%s' object has no attribute '%s'", est, name);
            CHECK(strstr(text, " not served yet") != NULL || strcmp(text, absent) == 0, "%s.%s refused: %s", est, name,
                  text);
            printf("capi_smoke: p3xcl %s.%s not read: %s\n", est, name, text);
            continue;
        }
        int64_t rr = 0, cc = 0;
        p3xcl_shape(est, state, name, &rr, &cc);
    }
}

/* audit M-XCL: rows x cols of BayesianGaussianMixture's covariance_type-shaped attributes, as the door's PACK shapes
 * them (bindings/member_xcluster_public_door.mojo:1283-1310, mixture/mixture_door_run.mojo `mixture_by_type_shape`):
 * covariances_ and precisions_cholesky_ (cov_r x cov_c), covariance_prior_, degrees_of_freedom_,
 * weight_concentration_ */
static void p3xcl_bgmm_shapes(int64_t state, int64_t cov_r, int64_t cov_c, int64_t prior_r, int64_t prior_c,
                              int64_t dof_r, int64_t dof_c, int64_t wc_r, int64_t wc_c) {
    const char *est = "BayesianGaussianMixture";
    int64_t r = 0, c = 0;
    p3xcl_shape(est, state, "covariances_", &r, &c);
    CHECK(r == cov_r && c == cov_c, "%s.covariances_ is %lld x %lld, want %lld x %lld", est, (long long)r,
          (long long)c, (long long)cov_r, (long long)cov_c);
    p3xcl_shape(est, state, "precisions_cholesky_", &r, &c);
    CHECK(r == cov_r && c == cov_c, "%s.precisions_cholesky_ is %lld x %lld, want %lld x %lld", est, (long long)r,
          (long long)c, (long long)cov_r, (long long)cov_c);
    p3xcl_shape(est, state, "covariance_prior_", &r, &c);
    CHECK(r == prior_r && c == prior_c, "%s.covariance_prior_ is %lld x %lld, want %lld x %lld", est, (long long)r,
          (long long)c, (long long)prior_r, (long long)prior_c);
    p3xcl_shape(est, state, "degrees_of_freedom_", &r, &c);
    CHECK(r == dof_r && c == dof_c, "%s.degrees_of_freedom_ is %lld x %lld, want %lld x %lld", est, (long long)r,
          (long long)c, (long long)dof_r, (long long)dof_c);
    p3xcl_shape(est, state, "weight_concentration_", &r, &c);
    CHECK(r == wc_r && c == wc_c, "%s.weight_concentration_ is %lld x %lld, want %lld x %lld", est, (long long)r,
          (long long)c, (long long)wc_r, (long long)wc_c);
}

/* ---- BayesianGaussianMixture (the array parameters as the member's data words: core/xcluster_schema.mojo hooks) */
static void p3xcl_bgmm(const float *fx) {
    int64_t family = -1, state = 0;
    /* BayesianGaussianMixture(n_components=2, mean_prior=[5,5,5], covariance_prior=I, warm_start=True): two fits of
     * one state (the second resumes from the first), every attribute */
    static const double mean[3] = {5.0, 5.0, 5.0};
    static const double eye[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    p3xcl_params bg = {5, {"n_components", "mean_prior", "covariance_prior", "warm_start", "random_state"},
                       {P3XCL_I, P3XCL_A, P3XCL_A, P3XCL_B, P3XCL_I}, {0, 0, 3, 1.0, 0}, {2, 3, 9, 0, 0},
                       {NULL, NULL, NULL, NULL, NULL}, {NULL, mean, eye, NULL, NULL}};
    OK(p3xcl_new("BayesianGaussianMixture", &bg, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
        double first = p3xcl_scalar("BayesianGaussianMixture", state, "n_iter_");
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
        double second = p3xcl_scalar("BayesianGaussianMixture", state, "n_iter_");
        printf("capi_smoke: p3xcl BayesianGaussianMixture warm_start: n_iter_ %g, then %g resumed\n", first, second);
        int64_t r = 0, c = 0;
        p3xcl_shape("BayesianGaussianMixture", state, "mean_prior_", &r, &c);
        CHECK(r * c == 3, "BayesianGaussianMixture.mean_prior_ holds %lld values", (long long)(r * c));
        /* audit M-XCL: the five covariance_type-shaped attributes, SERVED in the door's PACK shapes
         * (bindings/member_xcluster_public_door.mojo:1283-1310): 'full' and 'dirichlet_process' (the defaults) */
        p3xcl_bgmm_shapes(state, 2, 9, 3, 3, 1, 2, 2, 2);
        p3xcl_attributes("BayesianGaussianMixture", state);
        OK(mojolearn_member_free(family, state));
    }
    /* audit M-XCL: 'tied' (degrees_of_freedom_ a float, the covariances d x d) and 'spherical' with
     * 'dirichlet_distribution' (one concentration row, the covariance prior a float, the covariances (k,)) */
    p3xcl_params bt = {2, {"n_components", "covariance_type"}, {P3XCL_I, P3XCL_T}, {0, 0}, {2, 0}, {NULL, "tied"},
                       {NULL, NULL}};
    OK(p3xcl_new("BayesianGaussianMixture", &bt, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
        p3xcl_bgmm_shapes(state, 3, 3, 3, 3, 1, 1, 2, 2);
        OK(mojolearn_member_free(family, state));
    }
    p3xcl_params bs = {3, {"n_components", "covariance_type", "weight_concentration_prior_type"},
                       {P3XCL_I, P3XCL_T, P3XCL_T}, {0, 0, 0}, {2, 0, 0}, {NULL, "spherical", "dirichlet_distribution"},
                       {NULL, NULL, NULL}};
    OK(p3xcl_new("BayesianGaussianMixture", &bs, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
        p3xcl_bgmm_shapes(state, 1, 2, 1, 1, 1, 2, 1, 2);
        OK(mojolearn_member_free(family, state));
    }
}

/* ---- Harmony, SelfOrganizingMap, FlowSOM (x_cluster kinds 6, 7, 8): the attribute walks; Harmony's two TEXT
 * covariates */
static void p3xcl_new_kinds(const float *fx) {
    int64_t family = -1, state = 0;
    int32_t labels[P3XCL_ROWS];
    p3xcl_params hm = {2, {"n_clusters", "random_state"}, {P3XCL_I, P3XCL_I}, {0, 0}, {2, 0}, {NULL, NULL}, {NULL, NULL}};
    OK(p3xcl_new("Harmony", &hm, &family, &state));
    if (state) {
        float z[P3XCL_ROWS * P3XCL_COLS];
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, MOJOLEARN_CONFORMANCE_Y_CODES, P3XCL_ROWS, 1,
                     MOJOLEARN_DTYPE_I32, MOJOLEARN_CONFORMANCE_CLASSES, MOJOLEARN_OP_TRANSFORM, z, P3XCL_COLS,
                     MOJOLEARN_DTYPE_F32));
        p3xcl_attributes("Harmony", state);
        OK(mojolearn_member_free(family, state));
    }
    /* audit M-XCL: TEXT batches (W1b's form: NUL-ended values packed in one buffer, row-major), classes 0: two text
     * covariates (refused before) */
    {
        static char two_text[P3XCL_ROWS * 2 * 3];
        int at2 = 0;
        for (int i = 0; i < P3XCL_ROWS; i++) {
            two_text[at2++] = 'g';
            two_text[at2++] = (char)('0' + MOJOLEARN_CONFORMANCE_Y_CODES[i]);
            two_text[at2++] = '\0';
            two_text[at2++] = 't';
            two_text[at2++] = (char)('0' + (i % 2));
            two_text[at2++] = '\0';
        }
        p3xcl_params h2t = {2, {"n_clusters", "random_state"}, {P3XCL_I, P3XCL_I}, {0, 0}, {2, 0}, {NULL, NULL},
                            {NULL, NULL}};
        OK(p3xcl_new("Harmony", &h2t, &family, &state));
        if (state) {
            OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, two_text, P3XCL_ROWS, 2, MOJOLEARN_DTYPE_TEXT,
                         MOJOLEARN_CLASSES_LABELS, 0, NULL, 0, 0));
            int64_t r = 0, c = 0;
            p3xcl_shape("Harmony", state, "R_", &r, &c);
            CHECK(r == P3XCL_ROWS && c == 2, "Harmony(two text covariates).R_ is %lld x %lld", (long long)r,
                  (long long)c);
            OK(mojolearn_member_free(family, state));
        }
    }
    p3xcl_params so = {3, {"xdim", "ydim", "seed"}, {P3XCL_I, P3XCL_I, P3XCL_I}, {0, 0, 0}, {2, 2, 1},
                       {NULL, NULL, NULL}, {NULL, NULL, NULL}};
    OK(p3xcl_new("SelfOrganizingMap", &so, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, MOJOLEARN_OP_PREDICT, labels, 1,
                     MOJOLEARN_DTYPE_I32));
        p3xcl_attributes("SelfOrganizingMap", state);
        OK(mojolearn_member_free(family, state));
    }
    p3xcl_params fs = {4, {"n_clusters", "xdim", "ydim", "seed"}, {P3XCL_I, P3XCL_I, P3XCL_I, P3XCL_I}, {0, 0, 0, 0},
                       {2, 2, 2, 1}, {NULL, NULL, NULL, NULL}, {NULL, NULL, NULL, NULL}};
    OK(p3xcl_new("FlowSOM", &fs, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, MOJOLEARN_OP_PREDICT, labels, 1,
                     MOJOLEARN_DTYPE_I32));
        p3xcl_attributes("FlowSOM", state);
        OK(mojolearn_member_free(family, state));
    }
}

static void smoke_p3xcl(void) {
    const float *fx = MOJOLEARN_CONFORMANCE_X;
    p3xcl_bgmm(fx);
    p3xcl_new_kinds(fx);
}

#endif

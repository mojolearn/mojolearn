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
 *   1. MiniBatchKMeans.partial_fit: the state keeps the stream (n_steps_ counts the steps, a fit then a step adds
 *      one; two equal step sequences give the same centres; a step of another width is refused in the door's words).
 *   2. The array parameters as data words: MiniBatchKMeans init=<array>, MeanShift seeds, AffinityPropagation
 *      preference=<array>, BayesianGaussianMixture mean_prior / covariance_prior and warm_start; each with its
 *      refusal at fit in the door's words.
 *   3. Harmony, SelfOrganizingMap, FlowSOM as x_cluster kinds 6, 7, 8: fit / fit_transform / fit_predict / predict,
 *      every attribute, one refusal each.
 *   4. The parity attributes of KMeans, DBSCAN, AgglomerativeClustering, SpectralClustering, SpectralEmbedding,
 *      BisectingKMeans, MeanShift, AffinityPropagation, BayesianGaussianMixture: read, with their properties.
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

/* the one refusal of a case: NEW by name, then the fit on the fixture (y codes when `codes`); the text is `want` */
static void p3xcl_refusal(const char *est, const p3xcl_params *p, const float *fx, int codes, const char *want) {
    int64_t family = -1, state = 0;
    char got[2048];
    int64_t rc = p3xcl_new(est, p, &family, &state);
    if (rc == 0)
        rc = p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, codes ? (const void *)MOJOLEARN_CONFORMANCE_Y_CODES : NULL,
                       codes ? P3XCL_ROWS : 0, codes ? 1 : 0, MOJOLEARN_DTYPE_I32, codes ? MOJOLEARN_CONFORMANCE_CLASSES : 0,
                       0, NULL, 0, 0);
    snprintf(got, sizeof got, "%s", last_error());
    if (state != 0) OK(mojolearn_member_free(family, state));
    CHECK(rc != 0, "%s: not refused (want: %s)", est, want);
    if (rc != 0) {
        CHECK(strcmp(got, want) == 0, "%s refusal text\n  got:  %s\n  want: %s", est, got, want);
        printf("capi_smoke: refused as expected (%s): %s\n", est, got);
    }
}

/* rows 0-5 one label, rows 6-11 another */
static void p3xcl_two_groups(const char *est, const int32_t *labels) {
    int same0 = 1, same1 = 1;
    for (int i = 1; i < 6; i++) same0 = same0 && labels[i] == labels[0];
    for (int i = 7; i < 12; i++) same1 = same1 && labels[i] == labels[6];
    CHECK(same0 && same1 && labels[0] != labels[6], "%s: the two groups did not split (labels %d .. %d, %d .. %d)",
          est, labels[0], labels[5], labels[6], labels[11]);
}

static void p3xcl_predict(int64_t family, int64_t state, const float *fx, int32_t *labels) {
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, fx, P3XCL_ROWS, P3XCL_COLS, MOJOLEARN_DTYPE_F32,
                             NULL, 0, 0, 0, NULL, 0, 0, labels, P3XCL_ROWS, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
}

/* ---- 1. MiniBatchKMeans.partial_fit (x_cluster/xcluster_member.mojo `_minibatch_partial_kept`) */
static void p3xcl_partial(const float *fx) {
    int64_t f1 = -1, s1 = 0, f2 = -1, s2 = 0;
    p3xcl_params p = {3, {"n_clusters", "random_state", "batch_size"}, {P3XCL_I, P3XCL_I, P3XCL_I}, {0, 0, 0},
                      {2, 0, 6}, {NULL, NULL, NULL}, {NULL, NULL, NULL}};
    OK(p3xcl_new("MiniBatchKMeans", &p, &f1, &s1));
    OK(p3xcl_new("MiniBatchKMeans", &p, &f2, &s2));
    if (s1 == 0 || s2 == 0) return;
    for (int step = 0; step < 2; step++) {
        OK(p3xcl_fit(f1, s1, fx, P3XCL_ROWS, P3XCL_COLS, MOJOLEARN_OP_PARTIAL_FIT, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
        OK(p3xcl_fit(f2, s2, fx, P3XCL_ROWS, P3XCL_COLS, MOJOLEARN_OP_PARTIAL_FIT, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
    }
    /* the door's n_steps_: 0 written by the first step, then one more per step (member_xcluster_public_door.mojo
     * :781, :604-606) */
    double steps = p3xcl_scalar("MiniBatchKMeans", s1, "n_steps_");
    CHECK(steps == 2.0, "MiniBatchKMeans: n_steps_ after two partial_fit steps is %g", steps);
    float c1[6] = {0}, c2[6] = {0};
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("MiniBatchKMeans", s1, "cluster_centers_", c1, sizeof c1, -1, &r, &c, &t));
    CHECK(r == 2 && c == 3, "MiniBatchKMeans.cluster_centers_ is %lld x %lld after partial_fit", (long long)r,
          (long long)c);
    OK(mojolearn_estimator_attribute("MiniBatchKMeans", s2, "cluster_centers_", c2, sizeof c2, -1, &r, &c, &t));
    CHECK(memcmp(c1, c2, sizeof c1) == 0, "MiniBatchKMeans: two equal partial_fit sequences gave other centres");
    int64_t cr = 0, cc = 0;
    p3xcl_shape("MiniBatchKMeans", s1, "counts_", &cr, &cc);
    p3xcl_shape("MiniBatchKMeans", s1, "labels_", &cr, &cc);
    CHECK(cr * cc == P3XCL_ROWS, "MiniBatchKMeans.labels_ after a step holds %lld labels", (long long)(cr * cc));
    /* a step of another width: the door's words (bindings/member_xcluster_public_door.mojo:746-748) */
    float narrow[P3XCL_ROWS * 2];
    for (int i = 0; i < P3XCL_ROWS; i++) {
        narrow[2 * i] = fx[3 * i];
        narrow[2 * i + 1] = fx[3 * i + 1];
    }
    int64_t rc = p3xcl_fit(f1, s1, narrow, P3XCL_ROWS, 2, MOJOLEARN_OP_PARTIAL_FIT, NULL, 0, 0, 0, 0, 0, NULL, 0, 0);
    CHECK(rc != 0, "MiniBatchKMeans: a partial_fit step of 2 features after 3 was not refused");
    if (rc != 0) EXPECT_TEXT("X has 2 features, MiniBatchKMeans was fitted with 3");
    /* a fit, then a step: n_steps_ is the fit's plus one (the door continues from the fit's centres and counts) */
    OK(p3xcl_fit(f2, s2, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
    double fitted = p3xcl_scalar("MiniBatchKMeans", s2, "n_steps_");
    int64_t lr = 0, lc = 0;
    p3xcl_shape("MiniBatchKMeans", s2, "fit_loop_", &lr, &lc);
    CHECK(lr * lc == 2, "MiniBatchKMeans.fit_loop_ holds %lld values", (long long)(lr * lc));
    OK(p3xcl_fit(f2, s2, fx, P3XCL_ROWS, P3XCL_COLS, MOJOLEARN_OP_PARTIAL_FIT, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
    double after = p3xcl_scalar("MiniBatchKMeans", s2, "n_steps_");
    CHECK(after == fitted + 1.0, "MiniBatchKMeans: n_steps_ %g after a fit of %g steps and one partial_fit", after,
          fitted);
    p3xcl_shape("MiniBatchKMeans", s2, "fit_loop_", &lr, &lc);
    CHECK(lr * lc == 2, "MiniBatchKMeans.fit_loop_ was not kept across a partial_fit step");
    OK(mojolearn_member_free(f1, s1));
    OK(mojolearn_member_free(f2, s2));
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

/* ---- 2. the array parameters as the member's data words (core/xcluster_schema.mojo hooks) */
static const double p3xcl_starts[6] = {0.0, 0.0, 0.0, 10.0, 10.0, 10.0};

static void p3xcl_arrays(const float *fx) {
    int64_t family = -1, state = 0;
    int32_t labels[P3XCL_ROWS];
    /* MiniBatchKMeans(n_clusters=2, init=<the two group centres>, random_state=0): the groups split */
    p3xcl_params mb = {3, {"n_clusters", "init", "random_state"}, {P3XCL_I, P3XCL_A, P3XCL_I}, {0, 3, 0}, {2, 6, 0},
                       {NULL, NULL, NULL}, {NULL, p3xcl_starts, NULL}};
    OK(p3xcl_new("MiniBatchKMeans", &mb, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, MOJOLEARN_OP_PREDICT, labels, 1,
                     MOJOLEARN_DTYPE_I32));
        p3xcl_two_groups("MiniBatchKMeans(init=array)", labels);
        OK(mojolearn_member_free(family, state));
    }
    /* init of the wrong width: the member's words at fit (x_cluster/xcluster_member.mojo `_minibatch_fit`, the door's
     * `_init_array` shape refusal) */
    static const double two_cols[4] = {0.0, 0.0, 10.0, 10.0};
    p3xcl_params mbw = {2, {"n_clusters", "init"}, {P3XCL_I, P3XCL_A}, {0, 2}, {2, 4}, {NULL, NULL}, {NULL, two_cols}};
    p3xcl_refusal("MiniBatchKMeans", &mbw, fx, 0,
                  "The shape of the initial centers (2, 2) does not match the number of clusters 2 and features 3.");
    /* a 1-D init: the admission's rank refusal (bindings/admitted_family_door.mojo:167-172) */
    p3xcl_params mbv = {2, {"n_clusters", "init"}, {P3XCL_I, P3XCL_A}, {0, 0}, {2, 3}, {NULL, NULL}, {NULL, p3xcl_starts}};
    p3xcl_refusal("MiniBatchKMeans", &mbv, fx, 0,
                  "mojolearn: init must be 2-D, got 1-D shape (3,). Reshape your data either using array.reshape(-1, 1) "
                  "if your data has a single feature or array.reshape(1, -1) if it contains a single sample.");
    /* MeanShift(bandwidth=2.0, seeds=<the two group centres>): the groups split */
    p3xcl_params ms = {2, {"bandwidth", "seeds"}, {P3XCL_F, P3XCL_A}, {2.0, 3}, {0, 6}, {NULL, NULL}, {NULL, p3xcl_starts}};
    OK(p3xcl_new("MeanShift", &ms, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, MOJOLEARN_OP_PREDICT, labels, 1,
                     MOJOLEARN_DTYPE_I32));
        p3xcl_two_groups("MeanShift(seeds)", labels);
        double bw = p3xcl_scalar("MeanShift", state, "bandwidth_");
        CHECK(bw == 2.0, "MeanShift.bandwidth_ is %g, given 2.0", bw);
        OK(mojolearn_member_free(family, state));
    }
    /* seeds of another width: cluster/cluster_fit_door_run.mojo `meanshift_seed_features` */
    p3xcl_params msw = {2, {"bandwidth", "seeds"}, {P3XCL_F, P3XCL_A}, {2.0, 2}, {0, 4}, {NULL, NULL}, {NULL, two_cols}};
    p3xcl_refusal("MeanShift", &msw, fx, 0, "seeds have 2 features, X has 3");
    static const double nan_seed[3] = {0.0, NAN, 0.0};
    p3xcl_params msn = {2, {"bandwidth", "seeds"}, {P3XCL_F, P3XCL_A}, {2.0, 3}, {0, 3}, {NULL, NULL}, {NULL, nan_seed}};
    p3xcl_refusal("MeanShift", &msn, fx, 0, "mojolearn: seeds contains NaN or infinity");
    /* AffinityPropagation(preference=<one per row>, random_state=0): fits; one value per row or refused */
    double pref[P3XCL_ROWS];
    for (int i = 0; i < P3XCL_ROWS; i++) pref[i] = -50.0;
    p3xcl_params ap = {2, {"preference", "random_state"}, {P3XCL_A, P3XCL_I}, {0, 0}, {P3XCL_ROWS, 0}, {NULL, NULL},
                       {pref, NULL}};
    OK(p3xcl_new("AffinityPropagation", &ap, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
        int64_t r = 0, c = 0;
        p3xcl_shape("AffinityPropagation", state, "message_diag_", &r, &c);
        CHECK(r * c == 2 * P3XCL_ROWS, "AffinityPropagation.message_diag_ holds %lld values, not 2 n", (long long)(r * c));
        OK(mojolearn_member_free(family, state));
    }
    p3xcl_params apw = {1, {"preference"}, {P3XCL_A}, {0}, {5}, {NULL}, {pref}};
    p3xcl_refusal("AffinityPropagation", &apw, fx, 0, "preference must be a scalar or have one value per sample");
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
    /* a mean prior of another size: mixture/mixture_door_run.mojo `mixture_mean_prior_size` */
    p3xcl_params bgw = {2, {"n_components", "mean_prior"}, {P3XCL_I, P3XCL_A}, {0, 0}, {2, 2}, {NULL, NULL}, {NULL, mean}};
    p3xcl_refusal("BayesianGaussianMixture", &bgw, fx, 0, "The parameter 'means' should have the shape of (3,)");
    /* a full covariance prior that is not finite: the door's `_x_finite` words (mixture/mixture_door_run.mojo:84-87) */
    static const double bad[9] = {1.0, 0.0, 0.0, 0.0, INFINITY, 0.0, 0.0, 0.0, 1.0};
    p3xcl_params bgn = {2, {"n_components", "covariance_prior"}, {P3XCL_I, P3XCL_A}, {0, 3}, {2, 9}, {NULL, NULL},
                        {NULL, bad}};
    p3xcl_refusal("BayesianGaussianMixture", &bgn, fx, 0, "mojolearn: covariance_prior contains NaN or infinity");
}

/* ---- 3. Harmony, SelfOrganizingMap, FlowSOM (x_cluster kinds 6, 7, 8) */
static void p3xcl_new_kinds(const float *fx) {
    int64_t family = -1, state = 0;
    int32_t labels[P3XCL_ROWS], again[P3XCL_ROWS];
    /* Harmony(n_clusters=2, random_state=0).fit_transform(X, batch codes): the corrected embedding, n x d, finite */
    p3xcl_params hm = {2, {"n_clusters", "random_state"}, {P3XCL_I, P3XCL_I}, {0, 0}, {2, 0}, {NULL, NULL}, {NULL, NULL}};
    OK(p3xcl_new("Harmony", &hm, &family, &state));
    if (state) {
        float z[P3XCL_ROWS * P3XCL_COLS];
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, MOJOLEARN_CONFORMANCE_Y_CODES, P3XCL_ROWS, 1,
                     MOJOLEARN_DTYPE_I32, MOJOLEARN_CONFORMANCE_CLASSES, MOJOLEARN_OP_TRANSFORM, z, P3XCL_COLS,
                     MOJOLEARN_DTYPE_F32));
        for (int i = 0; i < P3XCL_ROWS * P3XCL_COLS; i++) CHECK(isfinite(z[i]), "Harmony embedding cell %d is %g", i, z[i]);
        double k = p3xcl_scalar("Harmony", state, "n_clusters_");
        CHECK(k == 2.0, "Harmony.n_clusters_ is %g, given 2", k);
        p3xcl_attributes("Harmony", state);
        OK(mojolearn_member_free(family, state));
    }
    /* two covariates as an n x 2 matrix of numbers (classes 0), theta one per covariate */
    float batches[P3XCL_ROWS * 2];
    for (int i = 0; i < P3XCL_ROWS; i++) {
        batches[2 * i] = (float)MOJOLEARN_CONFORMANCE_Y_CODES[i];
        batches[2 * i + 1] = (float)(i % 2);
    }
    static const double thetas[2] = {2.0, 1.0};
    p3xcl_params h2 = {3, {"n_clusters", "theta", "random_state"}, {P3XCL_I, P3XCL_A, P3XCL_I}, {0, 0, 0}, {2, 2, 0},
                       {NULL, NULL, NULL}, {NULL, thetas, NULL}};
    OK(p3xcl_new("Harmony", &h2, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, batches, P3XCL_ROWS, 2, MOJOLEARN_DTYPE_F32, 0, 0,
                     NULL, 0, 0));
        int64_t r = 0, c = 0;
        p3xcl_shape("Harmony", state, "embedding_", &r, &c);
        CHECK(r == P3XCL_ROWS && c == P3XCL_COLS, "Harmony.embedding_ is %lld x %lld", (long long)r, (long long)c);
        /* theta of three values for two covariates (bindings/harmony_native_door.mojo:57-58) */
        static const double three[3] = {2.0, 1.0, 1.0};
        p3xcl_params h3 = {1, {"theta"}, {P3XCL_A}, {0}, {3}, {NULL}, {three}};
        int64_t f3 = -1, s3 = 0;
        OK(p3xcl_new("Harmony", &h3, &f3, &s3));
        if (s3) {
            int64_t rc = p3xcl_fit(f3, s3, fx, P3XCL_ROWS, P3XCL_COLS, 0, batches, P3XCL_ROWS, 2, MOJOLEARN_DTYPE_F32,
                                   0, 0, NULL, 0, 0);
            CHECK(rc != 0, "Harmony: theta of 3 values for 2 covariates was not refused");
            if (rc != 0) EXPECT_TEXT("ValueError: Harmony: theta must be a number or one number per batch covariate");
            OK(mojolearn_member_free(f3, s3));
        }
        OK(mojolearn_member_free(family, state));
    }
    /* reference_values matching no label (bindings/harmony_native_door.mojo:124-129) */
    p3xcl_params hr = {1, {"reference_values"}, {P3XCL_F}, {5.0}, {0}, {NULL}, {NULL}};
    OK(p3xcl_new("Harmony", &hr, &family, &state));
    if (state) {
        int64_t rc = p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, batches, P3XCL_ROWS, 2,
                               MOJOLEARN_DTYPE_F32, 0, 0, NULL, 0, 0);
        CHECK(rc != 0, "Harmony: reference_values=5.0 matching no label was not refused");
        if (rc != 0) EXPECT_TEXT("ValueError: Harmony: reference_values matches no batch label");
        OK(mojolearn_member_free(family, state));
    }
    /* audit M-XCL: TEXT batches (W1b's form: NUL-ended values packed in one buffer, row-major), classes 0: one text
     * covariate with a TEXT reference_values label (the door's py_contains of a str, bindings/harmony_native_door.mojo
     * :100-129), the same reference absent from the labels, and two text covariates (refused before) */
    {
        static char one_text[P3XCL_ROWS * 3];
        static char two_text[P3XCL_ROWS * 2 * 3];
        int at = 0, at2 = 0;
        for (int i = 0; i < P3XCL_ROWS; i++) {
            one_text[at++] = 'g';
            one_text[at++] = (char)('0' + MOJOLEARN_CONFORMANCE_Y_CODES[i]);
            one_text[at++] = '\0';
            two_text[at2++] = 'g';
            two_text[at2++] = (char)('0' + MOJOLEARN_CONFORMANCE_Y_CODES[i]);
            two_text[at2++] = '\0';
            two_text[at2++] = 't';
            two_text[at2++] = (char)('0' + (i % 2));
            two_text[at2++] = '\0';
        }
        /* a TEXT y is given with classes = MOJOLEARN_CLASSES_LABELS (capi/mojolearn_core.h, mojolearn_member_fit); for
         * Harmony's batch (SCHEMA_INPUT_Y_RAW) the core's door then hands the labels to the member as given, classes 0
         * (core/member_host_door.mojo `_fit_steps`: record.y_raw), and the member encodes each covariate itself */
        p3xcl_params ht = {3, {"n_clusters", "reference_values", "random_state"}, {P3XCL_I, P3XCL_T, P3XCL_I},
                           {0, 0, 0}, {2, 0, 0}, {NULL, "g0", NULL}, {NULL, NULL, NULL}};
        OK(p3xcl_new("Harmony", &ht, &family, &state));
        if (state) {
            OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, one_text, P3XCL_ROWS, 1, MOJOLEARN_DTYPE_TEXT,
                         MOJOLEARN_CLASSES_LABELS, 0, NULL, 0, 0));
            int64_t r = 0, c = 0;
            p3xcl_shape("Harmony", state, "embedding_", &r, &c);
            CHECK(r == P3XCL_ROWS && c == P3XCL_COLS, "Harmony(text batch).embedding_ is %lld x %lld", (long long)r,
                  (long long)c);
            OK(mojolearn_member_free(family, state));
        }
        p3xcl_params hx = {1, {"reference_values"}, {P3XCL_T}, {0}, {0}, {"zz"}, {NULL}};
        OK(p3xcl_new("Harmony", &hx, &family, &state));
        if (state) {
            int64_t rc = p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, one_text, P3XCL_ROWS, 1,
                                   MOJOLEARN_DTYPE_TEXT, MOJOLEARN_CLASSES_LABELS, 0, NULL, 0, 0);
            CHECK(rc != 0, "Harmony: reference_values='zz' matching no text label was not refused");
            if (rc != 0) EXPECT_TEXT("ValueError: Harmony: reference_values matches no batch label");
            OK(mojolearn_member_free(family, state));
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
    /* SelfOrganizingMap(xdim=2, ydim=2, seed=1): four codes, predict maps the training rows as fit_predict did */
    p3xcl_params so = {3, {"xdim", "ydim", "seed"}, {P3XCL_I, P3XCL_I, P3XCL_I}, {0, 0, 0}, {2, 2, 1},
                       {NULL, NULL, NULL}, {NULL, NULL, NULL}};
    OK(p3xcl_new("SelfOrganizingMap", &so, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, MOJOLEARN_OP_PREDICT, labels, 1,
                     MOJOLEARN_DTYPE_I32));
        p3xcl_predict(family, state, fx, again);
        for (int i = 0; i < P3XCL_ROWS; i++) {
            CHECK(labels[i] >= 0 && labels[i] < 4, "SelfOrganizingMap code %d for row %d", labels[i], i);
            CHECK(again[i] == labels[i], "SelfOrganizingMap.predict %d, fit_predict %d for row %d", again[i], labels[i], i);
        }
        int64_t r = 0, c = 0;
        p3xcl_shape("SelfOrganizingMap", state, "codes_", &r, &c);
        CHECK(r == 4 && c == P3XCL_COLS, "SelfOrganizingMap.codes_ is %lld x %lld", (long long)r, (long long)c);
        p3xcl_attributes("SelfOrganizingMap", state);
        OK(mojolearn_member_free(family, state));
    }
    /* seed and random_state both (bindings/flowsom_native_door.mojo:122-128) */
    p3xcl_params sb = {4, {"xdim", "ydim", "seed", "random_state"}, {P3XCL_I, P3XCL_I, P3XCL_I, P3XCL_I}, {0, 0, 0, 0},
                       {2, 2, 1, 1}, {NULL, NULL, NULL, NULL}, {NULL, NULL, NULL, NULL}};
    p3xcl_refusal("SelfOrganizingMap", &sb, fx, 0,
                  "ValueError: SelfOrganizingMap: give seed or random_state, not both (they are one parameter)");
    /* FlowSOM(n_clusters=2, xdim=2, ydim=2, seed=1): metaclusters in [0, 2); predict maps as fit_predict did */
    p3xcl_params fs = {4, {"n_clusters", "xdim", "ydim", "seed"}, {P3XCL_I, P3XCL_I, P3XCL_I, P3XCL_I}, {0, 0, 0, 0},
                       {2, 2, 2, 1}, {NULL, NULL, NULL, NULL}, {NULL, NULL, NULL, NULL}};
    OK(p3xcl_new("FlowSOM", &fs, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, MOJOLEARN_OP_PREDICT, labels, 1,
                     MOJOLEARN_DTYPE_I32));
        p3xcl_predict(family, state, fx, again);
        for (int i = 0; i < P3XCL_ROWS; i++) {
            CHECK(labels[i] >= 0 && labels[i] < 2, "FlowSOM metacluster %d for row %d", labels[i], i);
            CHECK(again[i] == labels[i], "FlowSOM.predict %d, fit_predict %d for row %d", again[i], labels[i], i);
        }
        printf("capi_smoke: p3xcl FlowSOM metaclusters of rows 0, 6: %d, %d\n", labels[0], labels[6]);
        int64_t r = 0, c = 0;
        p3xcl_shape("FlowSOM", state, "mst_edges_", &r, &c);
        CHECK(r == 3 && c == 2, "FlowSOM.mst_edges_ is %lld x %lld (m - 1 edges)", (long long)r, (long long)c);
        p3xcl_shape("FlowSOM", state, "consensus_matrix_", &r, &c);
        CHECK(r == 4 && c == 4, "FlowSOM.consensus_matrix_ is %lld x %lld", (long long)r, (long long)c);
        p3xcl_attributes("FlowSOM", state);
        OK(mojolearn_member_free(family, state));
    }
    /* n_clusters above xdim * ydim (bindings/flowsom_native_door.mojo:300-301) */
    p3xcl_params fb = {3, {"n_clusters", "xdim", "ydim"}, {P3XCL_I, P3XCL_I, P3XCL_I}, {0, 0, 0}, {5, 2, 2},
                       {NULL, NULL, NULL}, {NULL, NULL, NULL}};
    p3xcl_refusal("FlowSOM", &fb, fx, 0,
                  "ValueError: FlowSOM: n_clusters must not exceed xdim * ydim (the codes are clustered)");
}

/* ---- 4. the parity attributes of the families' estimators */
static void p3xcl_parity(const float *fx) {
    int64_t family = -1, state = 0, r = 0, c = 0;
    /* KMeans(n_clusters=2, random_state=0): fit_loop_ (two values), sum_scale_ and weight_scale_ (finite) */
    p3xcl_params km = {2, {"n_clusters", "random_state"}, {P3XCL_I, P3XCL_I}, {0, 0}, {2, 0}, {NULL, NULL}, {NULL, NULL}};
    OK(p3xcl_new("KMeans", &km, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
        p3xcl_shape("KMeans", state, "fit_loop_", &r, &c);
        CHECK(r * c == 2, "KMeans.fit_loop_ holds %lld values", (long long)(r * c));
        CHECK(isfinite(p3xcl_scalar("KMeans", state, "sum_scale_")), "KMeans.sum_scale_ is not finite");
        CHECK(isfinite(p3xcl_scalar("KMeans", state, "weight_scale_")), "KMeans.weight_scale_ is not finite");
        OK(mojolearn_member_free(family, state));
    }
    /* DBSCAN(eps=1.0, min_samples=2): n_samples_fit_ is the rows, n_iter_ at least one pass */
    p3xcl_params db = {2, {"eps", "min_samples"}, {P3XCL_F, P3XCL_I}, {1.0, 0}, {0, 2}, {NULL, NULL}, {NULL, NULL}};
    OK(p3xcl_new("DBSCAN", &db, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
        double n = p3xcl_scalar("DBSCAN", state, "n_samples_fit_");
        CHECK(n == P3XCL_ROWS, "DBSCAN.n_samples_fit_ is %g", n);
        CHECK(p3xcl_scalar("DBSCAN", state, "n_iter_") >= 1.0, "DBSCAN.n_iter_ is below one pass");
        OK(mojolearn_member_free(family, state));
    }
    /* AgglomerativeClustering(n_clusters=2): n_leaves_ is the rows */
    p3xcl_params ag = {1, {"n_clusters"}, {P3XCL_I}, {0}, {2}, {NULL}, {NULL}};
    OK(p3xcl_new("AgglomerativeClustering", &ag, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
        double leaves = p3xcl_scalar("AgglomerativeClustering", state, "n_leaves_");
        CHECK(leaves == P3XCL_ROWS, "AgglomerativeClustering.n_leaves_ is %g", leaves);
        OK(mojolearn_member_free(family, state));
    }
    /* SpectralClustering(n_clusters=2, affinity='rbf', gamma=0.1, random_state=0): the built n x n affinity,
     * n_components_ (n_clusters when None) */
    p3xcl_params sc = {4, {"n_clusters", "affinity", "gamma", "random_state"}, {P3XCL_I, P3XCL_T, P3XCL_F, P3XCL_I},
                       {0, 0, 0.1, 0}, {2, 0, 0, 0}, {NULL, "rbf", NULL, NULL}, {NULL, NULL, NULL, NULL}};
    OK(p3xcl_new("SpectralClustering", &sc, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
        p3xcl_shape("SpectralClustering", state, "affinity_matrix_", &r, &c);
        CHECK(r == P3XCL_ROWS && c == P3XCL_ROWS, "SpectralClustering.affinity_matrix_ is %lld x %lld", (long long)r,
              (long long)c);
        CHECK(p3xcl_scalar("SpectralClustering", state, "n_components_") == 2.0, "SpectralClustering.n_components_");
        OK(mojolearn_member_free(family, state));
    }
    /* SpectralEmbedding(n_components=2, affinity='rbf', random_state=0): gamma_ is 1 / n_features (None's rule) */
    p3xcl_params se = {3, {"n_components", "affinity", "random_state"}, {P3XCL_I, P3XCL_T, P3XCL_I}, {0, 0, 0},
                       {2, 0, 0}, {NULL, "rbf", NULL}, {NULL, NULL, NULL}};
    OK(p3xcl_new("SpectralEmbedding", &se, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
        double gamma = p3xcl_scalar("SpectralEmbedding", state, "gamma_");
        CHECK(fabs(gamma - 1.0 / 3.0) < 1e-12, "SpectralEmbedding.gamma_ is %g, not 1 / n_features", gamma);
        p3xcl_shape("SpectralEmbedding", state, "affinity_matrix_", &r, &c);
        CHECK(r == P3XCL_ROWS && c == P3XCL_ROWS, "SpectralEmbedding.affinity_matrix_ is %lld x %lld", (long long)r,
              (long long)c);
        OK(mojolearn_member_free(family, state));
    }
    /* BisectingKMeans(n_clusters=2, random_state=0): three tree nodes (a root and two leaves), three columns */
    p3xcl_params bk = {2, {"n_clusters", "random_state"}, {P3XCL_I, P3XCL_I}, {0, 0}, {2, 0}, {NULL, NULL}, {NULL, NULL}};
    OK(p3xcl_new("BisectingKMeans", &bk, &family, &state));
    if (state) {
        OK(p3xcl_fit(family, state, fx, P3XCL_ROWS, P3XCL_COLS, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, 0));
        int64_t t = -1;
        int32_t nodes[9] = {0};
        OK(mojolearn_estimator_attribute("BisectingKMeans", state, "tree_nodes_", nodes, sizeof nodes, -1, &r, &c, &t));
        CHECK(r == 3 && c == 3, "BisectingKMeans.tree_nodes_ is %lld x %lld", (long long)r, (long long)c);
        OK(mojolearn_member_free(family, state));
    }
}

static void smoke_p3xcl(void) {
    const float *fx = MOJOLEARN_CONFORMANCE_X;
    p3xcl_partial(fx);
    p3xcl_arrays(fx);
    p3xcl_new_kinds(fx);
    p3xcl_parity(fx);
}

#endif /* MOJOLEARN_SMOKE_P3XCL_H */

/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3mix.h: lane P3-M-MIX (C_LIBRARY_PASS3_SPEC.md 7.1, wave 1) through C. Included by capi/tests/capi_smoke.c
 * AFTER its macros (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and helpers (digest_or_refused) and called as
 * `smoke_p3mix();` from main (the wiring lane adds the include and the call: p3-m-mix-RESULT.md WIRING LINES).
 *
 * GaussianMixture: bic / aic (one query each), sample (its n_samples keyword, X-less, two outputs), the option route
 * (covariance_type, init_params, n_init, warm_start and the three *_init starts: the x_cluster member's kind 5 in plain
 * mode, one body with the Python door's gmm_ext_public_fit); KernelDensity.sample (refused in the class's words).
 * Every state is made BY NAME with non-default values and fitted on the conformance fixture (12 rows x 3: two groups of
 * six around 0 and 10). Expectations are properties of the Python source (file:line beside each) or its refusal texts
 * verbatim; no stored number is invented. The digest of two equal fits of the option route must agree (identical
 * library; a refused digest is checked in its words by digest_or_refused).
 */
#ifndef MOJOLEARN_SMOKE_P3MIX_H
#define MOJOLEARN_SMOKE_P3MIX_H

#define P3MIX_ROWS MOJOLEARN_CONFORMANCE_ROWS
#define P3MIX_COLS MOJOLEARN_CONFORMANCE_COLS
#define P3MIX_MAXP 8

typedef struct {
    int n;
    const char *keys[P3MIX_MAXP];
    int64_t kinds[P3MIX_MAXP];
    double numbers[P3MIX_MAXP];   /* FLOAT / BOOL values; an ARRAY's column count (0: a vector) */
    int64_t integers[P3MIX_MAXP]; /* INT values; an ARRAY's element count */
    const char *texts[P3MIX_MAXP];
    const double *tuples[P3MIX_MAXP]; /* an ARRAY's elements, row-major */
} p3mix_params;

#define P3MIX_I MOJOLEARN_VALUE_INT
#define P3MIX_F MOJOLEARN_VALUE_FLOAT
#define P3MIX_B MOJOLEARN_VALUE_BOOL
#define P3MIX_T MOJOLEARN_VALUE_TEXT
#define P3MIX_N MOJOLEARN_VALUE_NONE
#define P3MIX_A MOJOLEARN_VALUE_ARRAY

static int64_t p3mix_mode = -1;

static int64_t p3mix_new(const char *est, const p3mix_params *p, int64_t *family, int64_t *state) {
    *state = 0;
    return mojolearn_estimator_new_named(est, p->n, p->keys, p->kinds, p->numbers, p->integers, p->texts, p->tuples,
                                         family, state);
}

/* a fit on the fixture (a clusterer: no y); fit_output 0 or PREDICT (labels int32 into `labels`) */
static int64_t p3mix_fit(int64_t family, int64_t state, int64_t fit_output, int32_t *labels) {
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3MIX_ROWS, P3MIX_COLS, MOJOLEARN_DTYPE_F32,
                                NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, fit_output, labels,
                                labels ? P3MIX_ROWS : 0, labels ? 1 : 0, MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL,
                                NULL, NULL);
}

/* the schema's query code of a method (mojolearn_estimator_method's *query; -1 none) */
static int64_t p3mix_query(const char *est, const char *method) {
    int64_t query = -1;
    OK(mojolearn_estimator_method(est, method, 0, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &query));
    return query;
}

/* score, or a SCORE query (bic, aic) of the fitted state over the fixture */
static int64_t p3mix_score(int64_t family, int64_t state, int64_t query, double *value) {
    *value = NAN;
    return mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, MOJOLEARN_CONFORMANCE_X, P3MIX_ROWS, P3MIX_COLS,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, NULL, 0, 0, 0,
                                 query >= 0 ? query + 1 : 0, value);
}

static void p3mix_predict(int64_t family, int64_t state, int32_t *labels) {
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, P3MIX_ROWS, P3MIX_COLS,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, labels, P3MIX_ROWS, 1, MOJOLEARN_DTYPE_I32,
                             0, NULL));
}

/* the fixture's two groups split: rows 0-5 one label, rows 6-11 another */
static void p3mix_two_groups(const char *what, const int32_t *labels) {
    int same0 = 1, same1 = 1;
    for (int i = 1; i < 6; i++) same0 = same0 && labels[i] == labels[0];
    for (int i = 7; i < 12; i++) same1 = same1 && labels[i] == labels[6];
    CHECK(same0 && same1 && labels[0] != labels[6], "%s: the two groups did not split (labels %d .. %d, %d .. %d)",
          what, labels[0], labels[5], labels[6], labels[11]);
}

/* sample(n_samples=n) into x (rows x COLS float32) and y (rows int32), `rows` the buffers' rows; keyword 0: no
 * keyword at all (n_samples at its default, 1) */
static int64_t p3mix_sample(int64_t family, int64_t state, int64_t query, int keyword, int64_t kind, double n,
                            int64_t rows, float *x, int32_t *y) {
    const char *keys[1] = {"n_samples"};
    int64_t kinds[1] = {kind};
    double numbers[1] = {n};
    int64_t integers[1] = {(int64_t)n};
    int64_t shape_x[2] = {rows, P3MIX_COLS};
    int64_t shape_y[1] = {rows};
    void *dsts[2] = {x, y};
    int64_t ranks[2] = {2, 1};
    const int64_t *shapes[2] = {shape_x, shape_y};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_I32};
    int64_t result = 0;
    int64_t rc = mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                             0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, keyword ? 1 : 0, keys, kinds,
                                             numbers, integers, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 2,
                                             dsts, ranks, shapes, dtypes, query + 1, NULL, &result);
    CHECK(result == 0, "GaussianMixture.sample kept a RESULT (%lld)", (long long)result);
    return rc;
}

/* attribute `name` of the fitted state, as stored, into `out` as doubles (at most `cap`); its element count */
static int64_t p3mix_attribute(const char *est, int64_t state, const char *name, double *out, int64_t cap) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t));
    int64_t n = r * c;
    unsigned char buf[8 * 64];
    if (n < 0 || n > cap || n > 64) {
        CHECK(0, "%s.%s holds %lld values (more than this smoke reads)", est, name, (long long)n);
        return 0;
    }
    size_t width = (t == MOJOLEARN_DTYPE_F64 || t == MOJOLEARN_DTYPE_I64) ? 8 : (t == MOJOLEARN_DTYPE_U8 ? 1 : 4);
    OK(mojolearn_estimator_attribute(est, state, name, buf, (int64_t)((size_t)n * width), -1, &r, &c, &t));
    for (int64_t i = 0; i < n; i++) {
        if (t == MOJOLEARN_DTYPE_F32) out[i] = ((float *)buf)[i];
        else if (t == MOJOLEARN_DTYPE_F64) out[i] = ((double *)buf)[i];
        else if (t == MOJOLEARN_DTYPE_I64) out[i] = (double)((int64_t *)buf)[i];
        else if (t == MOJOLEARN_DTYPE_I32) out[i] = (double)((int32_t *)buf)[i];
        else out[i] = (double)buf[i];
    }
    return n;
}

/* the rows x cols the core reports for attribute `name` of the fitted state (audit-p3-m-mix: the by-type shapes of
 * covariances_ / precisions_cholesky_, bindings/member_xcluster_public_door.mojo:1554-1557 `mixture_by_type_shape`:
 * full k x d x d (read as k x d*d), tied d x d, diag k x d, spherical k (read as 1 x k)) */
static void p3mix_shape(const char *what, const char *est, int64_t state, const char *name, int64_t rows,
                        int64_t cols) {
    int64_t r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t));
    CHECK(r == rows && c == cols, "%s: %s is %lld x %lld, not %lld x %lld", what, name, (long long)r, (long long)c,
          (long long)rows, (long long)cols);
}

/* bic and aic of a fitted state: scikit-learn's formulas, as the Python door computes them on the option route
 * (mixture/mixture_door_run.mojo:159-179 `gmm_information`: bic = -2 score n + p ln n, aic = -2 score n + 2 p, p =
 * the covariance parameters + k d + k - 1) and the default route's entry words (mixture/gmm_entries.mojo:145-157) */
static void p3mix_information(const char *what, int64_t family, int64_t state, int64_t params, double tolerance) {
    int64_t q_bic = p3mix_query("GaussianMixture", "bic");
    int64_t q_aic = p3mix_query("GaussianMixture", "aic");
    CHECK(q_bic >= 0 && q_aic >= 0 && q_bic != q_aic, "GaussianMixture bic / aic queries %lld / %lld", (long long)q_bic,
          (long long)q_aic);
    double score = NAN, bic = NAN, aic = NAN;
    OK(p3mix_score(family, state, -1, &score));
    OK(p3mix_score(family, state, q_bic, &bic));
    OK(p3mix_score(family, state, q_aic, &aic));
    double n = (double)P3MIX_ROWS;
    double want_bic = -2.0 * score * n + (double)params * log(n);
    double want_aic = -2.0 * score * n + 2.0 * (double)params;
    CHECK(isfinite(score) && fabs(bic - want_bic) <= tolerance * (1.0 + fabs(want_bic)),
          "%s: bic %.9g, from score %.9g: %.9g", what, bic, score, want_bic);
    CHECK(fabs(aic - want_aic) <= tolerance * (1.0 + fabs(want_aic)), "%s: aic %.9g, from score %.9g: %.9g", what, aic,
          score, want_aic);
}

/* ---- the default route: bic / aic / sample */
static void p3mix_default(void) {
    int64_t family = -1, state = 0;
    const char *est = "GaussianMixture";
    p3mix_params p = {3, {"n_components", "random_state", "max_iter"}, {P3MIX_I, P3MIX_I, P3MIX_I}, {0, 0, 0},
                      {2, 7, 50}, {NULL, NULL, NULL}, {NULL, NULL, NULL}};
    OK(p3mix_new(est, &p, &family, &state));
    if (state == 0) return;
    int32_t labels[P3MIX_ROWS];
    OK(p3mix_fit(family, state, MOJOLEARN_OP_PREDICT, labels)); /* fit_predict */
    p3mix_two_groups("GaussianMixture fit_predict", labels);
    /* full covariances: p = k d (d + 1) / 2 + k d + k - 1 = 12 + 6 + 1 (the default entry computes in float32) */
    p3mix_information("GaussianMixture (full)", family, state, 19, 1e-3);
    /* full: k x d*d (audit-p3-m-mix) */
    p3mix_shape("GaussianMixture (full)", est, state, "covariances_", 2, 9);
    p3mix_shape("GaussianMixture (full)", est, state, "precisions_cholesky_", 2, 9);
    /* sample(n_samples=5): five rows, components grouped ascending (bindings/mojolearn/mixture.py:353-355), keyed by
     * random_state: the same rows twice (:355-357) */
    int64_t q = p3mix_query(est, "sample");
    float x1[5 * P3MIX_COLS], x2[5 * P3MIX_COLS];
    int32_t y1[5], y2[5];
    OK(p3mix_sample(family, state, q, 1, P3MIX_I, 5, 5, x1, y1));
    OK(p3mix_sample(family, state, q, 1, P3MIX_I, 5, 5, x2, y2));
    for (int i = 0; i < 5; i++) {
        CHECK(y1[i] == 0 || y1[i] == 1, "GaussianMixture.sample component %d of row %d", y1[i], i);
        if (i > 0) CHECK(y1[i] >= y1[i - 1], "GaussianMixture.sample rows are not grouped ascending (row %d)", i);
        for (int j = 0; j < P3MIX_COLS; j++)
            CHECK(isfinite(x1[i * P3MIX_COLS + j]), "GaussianMixture.sample x[%d][%d] is not finite", i, j);
    }
    CHECK(memcmp(x1, x2, sizeof x1) == 0 && memcmp(y1, y2, sizeof y1) == 0,
          "GaussianMixture.sample: two draws with one random_state differ");
    /* no keyword: n_samples=1 (mixture.py:350 `sample(self, n_samples=1)`) */
    float x0[P3MIX_COLS];
    int32_t y0[1];
    OK(p3mix_sample(family, state, q, 0, P3MIX_I, 0, 1, x0, y0));
    /* n_samples refusals: a float (bindings/member_xcluster_public_door.mojo:2046-2047), below one (the entry's own
     * words, mixture/checks/sample.mojo:117-122) */
    REFUSED(p3mix_sample(family, state, q, 1, P3MIX_F, 2.5, 1, x0, y0), "sample(n_samples=2.5)");
    EXPECT_TEXT("TypeError: mojolearn GaussianMixture: n_samples must be an int");
    REFUSED(p3mix_sample(family, state, q, 1, P3MIX_I, 0, 1, x0, y0), "sample(n_samples=0)");
    CHECK(strstr(last_error(), "Invalid value for 'n_samples': 0 . The sampling requires at least one sample.") != NULL,
          "sample(n_samples=0) refusal: %s", last_error());
    OK(mojolearn_member_free(family, state));
    /* random_state=None fits (seed 0, the option route's `_seed` rule: core/schema/mixture.json) and sample refuses
     * it in the door's words (bindings/member_xcluster_public_door.mojo:2053-2055) */
    p3mix_params pn = {2, {"n_components", "random_state"}, {P3MIX_I, P3MIX_N}, {0, 0}, {2, 0}, {NULL, NULL},
                       {NULL, NULL}};
    OK(p3mix_new(est, &pn, &family, &state));
    if (state == 0) return;
    OK(p3mix_fit(family, state, 0, NULL));
    REFUSED(p3mix_sample(family, state, q, 1, P3MIX_I, 1, 1, x0, y0), "sample with random_state=None");
    EXPECT_TEXT("mojolearn GaussianMixture: sample needs random_state to be an int in [0, 2**64), got None; it is the "
                "key of every draw (DEVIATION 2791)");
    OK(mojolearn_member_free(family, state));
    /* sample before fit (bindings/member_xcluster_public_door.mojo:2044-2045) */
    OK(p3mix_new(est, &p, &family, &state));
    if (state == 0) return;
    REFUSED(p3mix_sample(family, state, q, 1, P3MIX_I, 1, 1, x0, y0), "sample before fit");
    EXPECT_TEXT("mojolearn GaussianMixture: call fit before sample");
    OK(mojolearn_member_free(family, state));
}

/* ---- the option route: covariance_type, init_params, n_init, warm_start, the starts */
static void p3mix_option_route(void) {
    int64_t family = -1, state = 0, f2 = -1, s2 = 0;
    const char *est = "GaussianMixture";
    int32_t labels[P3MIX_ROWS];
    double v[64];
    /* covariance_type='diag': the x_cluster member's kind 5 in plain mode */
    p3mix_params pd = {3, {"n_components", "covariance_type", "random_state"}, {P3MIX_I, P3MIX_T, P3MIX_I}, {0, 0, 0},
                       {2, 0, 3}, {NULL, "diag", NULL}, {NULL, NULL, NULL}};
    OK(p3mix_new(est, &pd, &family, &state));
    if (state == 0) return;
    OK(p3mix_fit(family, state, 0, NULL));
    p3mix_predict(family, state, labels);
    p3mix_two_groups("GaussianMixture(covariance_type='diag').predict", labels);
    float proba[P3MIX_ROWS * 2];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, MOJOLEARN_CONFORMANCE_X, P3MIX_ROWS,
                             P3MIX_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, proba, P3MIX_ROWS, 2,
                             MOJOLEARN_DTYPE_F32, 0, NULL));
    for (int i = 0; i < P3MIX_ROWS; i++)
        CHECK(fabsf(proba[2 * i] + proba[2 * i + 1] - 1.0f) <= 1e-4f, "diag predict_proba row %d sums %g", i,
              proba[2 * i] + proba[2 * i + 1]);
    /* diag: p = k d + k d + k - 1 = 13 (gmm_information, computed in float64 from the score) */
    p3mix_information("GaussianMixture (diag)", family, state, 13, 1e-9);
    /* covariances_ in the covariance type's shape: k x d values for diag (bindings/member_xcluster_public_door.mojo
     * :1556-1557 `mixture_by_type_shape`); weights_ sum to one */
    CHECK(p3mix_attribute(est, state, "covariances_", v, 64) == 6, "diag covariances_ is not k x d");
    p3mix_shape("GaussianMixture (diag)", est, state, "covariances_", 2, 3);
    p3mix_shape("GaussianMixture (diag)", est, state, "precisions_cholesky_", 2, 3);
    int64_t nw = p3mix_attribute(est, state, "weights_", v, 64);
    CHECK(nw == 2 && fabs(v[0] + v[1] - 1.0) <= 1e-4, "diag weights_ (%lld values) sum %g", (long long)nw,
          nw == 2 ? v[0] + v[1] : NAN);
    CHECK(p3mix_attribute(est, state, "n_iter_", v, 64) == 1 && v[0] >= 1.0, "diag n_iter_ %g", v[0]);
    /* sample is the default fit's (bindings/member_xcluster_public_door.mojo:2041-2043) */
    float x0[P3MIX_COLS];
    int32_t y0[1];
    REFUSED(p3mix_sample(family, state, p3mix_query(est, "sample"), 1, P3MIX_I, 1, 1, x0, y0),
            "sample of an option-route fit");
    EXPECT_TEXT("NotImplementedError: mojolearn GaussianMixture: sample() is the default fit's; a fit with the options "
                "routed to x_cluster does not sample (x_cluster/NOT_IMPLEMENTED.tsv)");
    /* the digest of two equal fits */
    char a[65], b[65];
    a[0] = b[0] = '\0';
    if (p3mix_mode == MOJOLEARN_MODE_IDENTICAL) (void)digest_or_refused(est, family, state, a);
    OK(p3mix_new(est, &pd, &f2, &s2));
    if (s2) {
        OK(p3mix_fit(f2, s2, 0, NULL));
        if (p3mix_mode == MOJOLEARN_MODE_IDENTICAL) (void)digest_or_refused(est, f2, s2, b);
        OK(mojolearn_member_free(f2, s2));
    }
    CHECK(strcmp(a, b) == 0, "GaussianMixture(covariance_type='diag'): two equal fits gave digests %s and %s", a, b);
    OK(mojolearn_member_free(family, state));

    /* the three starts, init_params='k-means++', n_init=2, fit_predict: the starts are the groups' centres */
    static const double weights[2] = {0.5, 0.5};
    static const double means[6] = {0.0, 0.0, 0.0, 10.0, 10.0, 10.0};
    static const double precisions[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}; /* diag: k x d */
    p3mix_params ps = {7,
                       {"n_components", "covariance_type", "init_params", "n_init", "weights_init", "means_init",
                        "precisions_init"},
                       {P3MIX_I, P3MIX_T, P3MIX_T, P3MIX_I, P3MIX_A, P3MIX_A, P3MIX_A},
                       {0, 0, 0, 0, 0, 3, 3},
                       {2, 0, 0, 2, 2, 6, 6},
                       {NULL, "diag", "k-means++", NULL, NULL, NULL, NULL},
                       {NULL, NULL, NULL, NULL, weights, means, precisions}};
    OK(p3mix_new(est, &ps, &family, &state));
    if (state) {
        OK(p3mix_fit(family, state, MOJOLEARN_OP_PREDICT, labels));
        p3mix_two_groups("GaussianMixture(the three starts).fit_predict", labels);
        CHECK(labels[0] == 0 && labels[6] == 1, "the starts' order: rows near 0 are component 0, got %d / %d",
              labels[0], labels[6]);
        OK(mojolearn_member_free(family, state));
    }
    /* warm_start=True, spherical: two fits of one state, the second from the first's solution */
    p3mix_params pw = {4, {"n_components", "covariance_type", "warm_start", "random_state"},
                       {P3MIX_I, P3MIX_T, P3MIX_B, P3MIX_I}, {0, 0, 1, 0}, {2, 0, 0, 5}, {NULL, "spherical", NULL, NULL},
                       {NULL, NULL, NULL, NULL}};
    OK(p3mix_new(est, &pw, &family, &state));
    if (state) {
        OK(p3mix_fit(family, state, 0, NULL));
        OK(p3mix_fit(family, state, 0, NULL));
        p3mix_predict(family, state, labels);
        p3mix_two_groups("GaussianMixture(warm_start=True), second fit", labels);
        CHECK(p3mix_attribute(est, state, "covariances_", v, 64) == 2, "spherical covariances_ is not k values");
        p3mix_shape("GaussianMixture (spherical)", est, state, "covariances_", 1, 2);
        p3mix_shape("GaussianMixture (spherical)", est, state, "precisions_cholesky_", 1, 2);
        CHECK(p3mix_attribute(est, state, "lower_bound_", v, 64) == 1 && isfinite(v[0]), "warm lower_bound_ %g", v[0]);
        OK(mojolearn_member_free(family, state));
    }
    /* the starts' refusals in the door's words: weights against k (mixture/mixture_door_run.mojo:55-57), precisions
     * against the covariance type (bindings/mixture_public_native_unpack.mojo:499-503) */
    static const double one[1] = {1.0};
    p3mix_params pbw = {2, {"n_components", "weights_init"}, {P3MIX_I, P3MIX_A}, {0, 0}, {2, 1}, {NULL, NULL},
                        {NULL, one}};
    OK(p3mix_new(est, &pbw, &family, &state));
    if (state) {
        REFUSED(p3mix_fit(family, state, 0, NULL), "weights_init of one value for two components");
        EXPECT_TEXT("The parameter 'weights' should have the shape of (2,)");
        OK(mojolearn_member_free(family, state));
    }
    static const double five[5] = {1.0, 1.0, 1.0, 1.0, 1.0};
    p3mix_params pbp = {3, {"n_components", "covariance_type", "precisions_init"}, {P3MIX_I, P3MIX_T, P3MIX_A},
                        {0, 0, 0}, {2, 0, 5}, {NULL, "diag", NULL}, {NULL, NULL, five}};
    OK(p3mix_new(est, &pbp, &family, &state));
    if (state) {
        REFUSED(p3mix_fit(family, state, 0, NULL), "precisions_init of five values for diag k x d");
        EXPECT_TEXT("The parameter 'diag precision' has 5 values, expected 6");
        OK(mojolearn_member_free(family, state));
    }
    /* audit-p3-m-mix: covariance_type='tied': d x d covariances_ and precisions_cholesky_ (mixture_by_type_shape), bic
     * / aic with p = d (d + 1) / 2 + k d + k - 1 = 13 (mixture/mixture_door_run.mojo:159-179 `gmm_information`) */
    p3mix_params pt = {3, {"n_components", "covariance_type", "random_state"}, {P3MIX_I, P3MIX_T, P3MIX_I}, {0, 0, 0},
                       {2, 0, 1}, {NULL, "tied", NULL}, {NULL, NULL, NULL}};
    OK(p3mix_new(est, &pt, &family, &state));
    if (state) {
        OK(p3mix_fit(family, state, 0, NULL));
        p3mix_predict(family, state, labels);
        p3mix_two_groups("GaussianMixture(covariance_type='tied').predict", labels);
        p3mix_information("GaussianMixture (tied)", family, state, 13, 1e-9);
        p3mix_shape("GaussianMixture (tied)", est, state, "covariances_", 3, 3);
        p3mix_shape("GaussianMixture (tied)", est, state, "precisions_cholesky_", 3, 3);
        p3mix_shape("GaussianMixture (tied)", est, state, "means_", 2, 3);
        OK(mojolearn_member_free(family, state));
    }
    /* audit-p3-m-mix: means_init of the wrong shape, a 1 x 3 matrix for k = 2 (mixture/mixture_door_run.mojo:60-62) */
    static const double row3[3] = {0.0, 0.0, 0.0};
    p3mix_params pbm = {2, {"n_components", "means_init"}, {P3MIX_I, P3MIX_A}, {0, 3}, {2, 3}, {NULL, NULL},
                        {NULL, row3}};
    OK(p3mix_new(est, &pbm, &family, &state));
    if (state) {
        REFUSED(p3mix_fit(family, state, 0, NULL), "means_init of shape (1, 3) for two components");
        EXPECT_TEXT("The parameter 'means' should have the shape of (2, 3)");
        OK(mojolearn_member_free(family, state));
    }
    /* audit-p3-m-mix: n_init=0 is made (Python's constructor stores it) and refused at fit by the kind-5 NEW, AFTER
     * the starts (bindings/member_xcluster_public_door.mojo `gmm_ext_public_fit`: `gmm_ext_fit_stage`, then
     * `_mixture_lent_fit`'s NEW, x_cluster/xcluster_member.mojo NEW "n_init and max_iter must be >= 1"): with a
     * refused weights_init the weights' words come first; alone, n_init's */
    p3mix_params pn0w = {3, {"n_components", "n_init", "weights_init"}, {P3MIX_I, P3MIX_I, P3MIX_A}, {0, 0, 0},
                         {2, 0, 1}, {NULL, NULL, NULL}, {NULL, NULL, one}};
    OK(p3mix_new(est, &pn0w, &family, &state));
    if (state) {
        REFUSED(p3mix_fit(family, state, 0, NULL), "n_init=0 with a weights_init of one value");
        EXPECT_TEXT("The parameter 'weights' should have the shape of (2,)");
        OK(mojolearn_member_free(family, state));
    }
    p3mix_params pn0 = {2, {"n_components", "n_init"}, {P3MIX_I, P3MIX_I}, {0, 0}, {2, 0}, {NULL, NULL},
                        {NULL, NULL}};
    OK(p3mix_new(est, &pn0, &family, &state));
    if (state) {
        REFUSED(p3mix_fit(family, state, 0, NULL), "n_init=0");
        /* raised inside the x_cluster member: by containment, as sample(n_samples=0) above (the descriptor transport
         * may prefix it) */
        CHECK(strstr(last_error(), "n_init and max_iter must be >= 1") != NULL, "n_init=0 refusal: %s", last_error());
        OK(mojolearn_member_free(family, state));
    }
}

/* ---- KernelDensity.sample: refused in the class's words, fitted or not, whatever its arguments
 * (bindings/density_public_lifecycle_pyapi_pack.mojo:169-170) */
static void p3mix_kde(void) {
    int64_t family = -1, state = 0;
    const char *est = "KernelDensity";
    p3mix_params p = {1, {"bandwidth"}, {P3MIX_F}, {0.5}, {0}, {NULL}, {NULL}};
    OK(p3mix_new(est, &p, &family, &state));
    if (state == 0) return;
    int64_t q = p3mix_query(est, "sample");
    const char *keys[2] = {"n_samples", "random_state"};
    int64_t kinds[2] = {P3MIX_I, P3MIX_I};
    double numbers[2] = {3, 4};
    int64_t integers[2] = {3, 4};
    float x[3 * P3MIX_COLS];
    void *dsts[1] = {x};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {3, P3MIX_COLS};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    const char *want = "NotImplementedError: mojolearn KernelDensity: sample() is not implemented (drawing new points "
                       "from the fitted density); score_samples() and score() are";
    for (int fitted = 0; fitted < 2; fitted++) {
        if (fitted) OK(p3mix_fit(family, state, 0, NULL));
        REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                            0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 2, keys, kinds, numbers, integers,
                                            NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes,
                                            dtypes, q + 1, NULL, NULL),
                fitted ? "KernelDensity.sample after fit" : "KernelDensity.sample before fit");
        EXPECT_TEXT(want);
    }
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3mix(void) {
    int64_t device = -1, vendor = -1;
    OK(mojolearn_core_column(&device, &vendor, &p3mix_mode));
    p3mix_default();
    p3mix_option_route();
    p3mix_kde();
}

#endif /* MOJOLEARN_SMOKE_P3MIX_H */

/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_fam2f.h: THE PREP (35) AND SELECT (36) FAMILIES FROM PLAIN C (lane fam2-f, family wave pass 2, 2026-12-06).
 *
 * Included by capi/tests/capi_smoke.c BEFORE `int main` (it uses that file's CHECK, OK, REFUSED, EXPECT_TEXT,
 * last_error, attr_i64, is_hex64 and the conformance fixture arrays of conformance.h); main calls smoke_fam2f().
 *
 * One case per estimator class the C path serves, each made BY NAME with non-default parameters on the conformance
 * fixture its schema names (the shared 12 x 3 X; the counts X for the count-data classes): fit, transform (the width
 * from mojolearn_member_outputs), fit_transform of a second state equal to fit + transform, the inverse where the
 * class has one, every attribute the schema lists, one refusal in its exact words (the schema's text, which is the
 * Python door's), and, on an identical library, the two states' fitted digests equal and printed
 * ("capi_smoke: digest <est>/<params> <hex>", compared across columns by the release's verification, not here).
 * Expectations: the class's documented definition computed here in float64 from the fixture (the median and
 * percentiles numpy's linear rule gives, maxima, the encoders' sorted categories, log1p, arcsinh, ...), as
 * scaler_case computes its mean and std, or properties (finiteness, ranges, partition of unity, orthogonality,
 * selected columns are columns of X, inverse recovers X); never a stored number of our own output.
 * The three classes the C path does not serve yet (TargetEncoder, LabelEncoder, LabelBinarizer: c_pending) are
 * refused by name in their schema words.
 * Every member is made with the library's default device: on a GPU library every case runs on that GPU.
 */
#ifndef MOJOLEARN_SMOKE_FAM2F_H
#define MOJOLEARN_SMOKE_FAM2F_H

enum { F2F_N = MOJOLEARN_CONFORMANCE_ROWS, F2F_D = MOJOLEARN_CONFORMANCE_COLS, F2F_W = 32 };

static int64_t f2f_mode = -1;

/* the named values of one construction (mojolearn_estimator_new_named's arrays; INT values in integers) */
typedef struct {
    int64_t n;
    const char *keys[4];
    int64_t kinds[4];
    double numbers[4];
    int64_t integers[4];
    const char *texts[4];
    const double *tuples[4];
} f2f_values;

/* the data of one fit: X (F2F_N x F2F_D float32), y (NULL: none), and whether the transform takes y too */
typedef struct {
    const float *x;
    const void *y;
    int64_t y_cols, y_dtype, classes;
    int transform_y;
} f2f_data;

static int f2f_close(double got, double want, double tol) { return fabs(got - want) <= tol * (1.0 + fabs(want)); }

static int f2f_cmp_double(const void *a, const void *b) {
    double p = *(const double *)a, q = *(const double *)b;
    return (p > q) - (p < q);
}

/* column j of the row-major n x d x, its non-NaN values sorted ascending into s; returns their count */
static int f2f_sorted_column(const float *x, int n, int d, int j, double *s) {
    int k = 0;
    for (int i = 0; i < n; i++)
        if (!isnan(x[i * d + j])) s[k++] = (double)x[i * d + j];
    qsort(s, (size_t)k, sizeof(double), f2f_cmp_double);
    return k;
}

/* numpy's linear percentile q (0 .. 100) of k sorted values (scikit-learn's np.nanpercentile). TRACED (audit
 * afam2-f): the kernel both cases run is x_prep/prims.mojo:171 `quantile_unit` (numpy's `_lerp`: index q/100 (k-1)
 * over the first CNT sorted non-NaN words, the upper form from g >= 0.5, which differs from this lerp by rounding
 * only): RobustScaler stage 2 (x_prep/robust_native_run.mojo:142, CNT = the column counts) and SimpleImputer's
 * median (core/prep_encode_imputer_run.mojo:108, fraction 0.5, CNT = the non-missing counts; the Metal fast
 * QSELECT route lerps the same two selected ranks, x_prep/fastprep2.mojo:655) */
static double f2f_percentile(const double *s, int k, double q) {
    double pos = q / 100.0 * (double)(k - 1);
    int lo = (int)floor(pos);
    if (lo >= k - 1) return s[k - 1];
    return s[lo] + (pos - (double)lo) * (s[lo + 1] - s[lo]);
}

/* the index of v among the k sorted distinct values u (-1: not one of them) */
static int f2f_code(const double *u, int k, double v) {
    for (int c = 0; c < k; c++)
        if (u[c] == v) return c;
    return -1;
}

/* the sorted distinct values of column j into u; returns their count */
static int f2f_categories(const float *x, int j, double *u) {
    double s[F2F_N];
    int k = f2f_sorted_column(x, F2F_N, F2F_D, j, s), m = 0;
    for (int i = 0; i < k; i++)
        if (m == 0 || s[i] != u[m - 1]) u[m++] = s[i];
    return m;
}

/* a float32 vector attribute (at most cap values) into dst; returns its value count */
static int64_t f2f_vec(const char *est, int64_t state, const char *name, float *dst, int64_t cap) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t));
    CHECK(r * c >= 1 && r * c <= cap, "%s.%s: %lld x %lld values (room for %lld)", est, name, (long long)r,
          (long long)c, (long long)cap);
    if (r * c < 1 || r * c > cap) return 0;
    OK(mojolearn_estimator_attribute(est, state, name, dst, cap * (int64_t)sizeof(float), MOJOLEARN_DTYPE_F32, &r, &c,
                                     &t));
    return r * c;
}

/* a scalar attribute as float64 */
static double f2f_scalar(const char *est, int64_t state, const char *name) {
    int64_t r = 0, c = 0, t = -1;
    double v = NAN;
    OK(mojolearn_estimator_attribute(est, state, name, &v, (int64_t)sizeof v, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(r == 1 && c == 1, "%s.%s: %lld x %lld (a scalar)", est, name, (long long)r, (long long)c);
    return v;
}

static int64_t f2f_new(const char *est, const f2f_values *v, int64_t *family) {
    int64_t state = 0;
    OK(mojolearn_estimator_new_named(est, v->n, v->keys, v->kinds, v->numbers, v->integers, v->texts, v->tuples, family,
                                     &state));
    return state;
}

static int64_t f2f_fit(int64_t family, int64_t state, const f2f_data *dt, int64_t fit_output, float *dst,
                       int64_t dst_cols) {
    int64_t yr = dt->y ? F2F_N : 0, yc = dt->y ? dt->y_cols : 0;
    return mojolearn_member_fit(family, state, dt->x, F2F_N, F2F_D, MOJOLEARN_DTYPE_F32, dt->y, yr, yc, dt->y_dtype, NULL,
                                0, MOJOLEARN_DTYPE_F32, dt->classes, 0, fit_output, dst, dst ? F2F_N : 0,
                                dst ? dst_cols : 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* op (TRANSFORM / INVERSE_TRANSFORM) of the F2F_N rows of x (x_cols wide) into dst (dst_cols wide) */
static int64_t f2f_call(int64_t family, int64_t state, int64_t op, const float *x, int64_t x_cols, const f2f_data *dt,
                        float *dst, int64_t dst_cols) {
    const void *y = dt->transform_y ? dt->y : NULL;
    return mojolearn_member_call(family, state, op, x, F2F_N, x_cols, MOJOLEARN_DTYPE_F32, y, y ? F2F_N : 0,
                                 y ? dt->y_cols : 0, dt->y_dtype, NULL, 0, 0, dst, F2F_N, dst_cols, MOJOLEARN_DTYPE_F32, 0,
                                 NULL);
}

/* NEW by name, FIT, TRANSFORM into out (*width from mojolearn_member_outputs, finite), then a second state's
 * fit_transform equal to it and, on an identical library, the two states' digests equal (printed under `tag`).
 * Returns the first state (fitted; the caller frees it), 0 when construction failed. */
static int64_t f2f_run(const char *est, const char *tag, const f2f_values *v, const f2f_data *dt, float *out,
                       int64_t *width, int64_t *family) {
    int64_t dtype = -1, family2 = -1;
    *width = 0;
    int64_t state = f2f_new(est, v, family);
    if (state == 0) return 0;
    OK(f2f_fit(*family, state, dt, 0, NULL, 0));
    OK(mojolearn_member_outputs(*family, state, MOJOLEARN_OP_TRANSFORM, 0, 0, F2F_D, dt->transform_y ? dt->y_cols : 0,
                                NULL, width, &dtype));
    CHECK(*width >= 1 && *width <= F2F_W, "%s transform width %lld", tag, (long long)*width);
    if (*width < 1 || *width > F2F_W) return state;
    OK(f2f_call(*family, state, MOJOLEARN_OP_TRANSFORM, dt->x, F2F_D, dt, out, *width));
    for (int64_t i = 0; i < F2F_N * *width; i++)
        if (!isfinite(out[i])) {
            CHECK(0, "%s transform value %lld is %g", tag, (long long)i, out[i]);
            break;
        }
    float again[F2F_N * F2F_W];
    int64_t state2 = f2f_new(est, v, &family2);
    if (state2 == 0) return state;
    OK(f2f_fit(family2, state2, dt, MOJOLEARN_OP_TRANSFORM, again, *width));
    for (int64_t i = 0; i < F2F_N * *width; i++)
        if (!f2f_close(again[i], out[i], 1e-5)) {
            CHECK(0, "%s fit_transform [%lld] %g, fit + transform %g", tag, (long long)i, again[i], out[i]);
            break;
        }
    if (f2f_mode == MOJOLEARN_MODE_IDENTICAL) {
        char a[65], b[65];
        /* lane CAPI-STATE: served (Python's digest_) or refused in words (text ""), as the estimator's case says */
        int served = digest_or_refused(est, *family, state, a);
        (void)digest_or_refused(est, family2, state2, b);
        CHECK(strcmp(a, b) == 0, "%s: two equal fits gave digests %s and %s", tag, a, b);
        printf("capi_smoke: digest %s %s\n", tag, served ? a : "refused");
    }
    OK(mojolearn_member_free(family2, state2));
    return state;
}

/* a construction that succeeds and a FIT refused in exactly `want` (a fit-stage or member refusal) */
static void f2f_fit_refused(const char *est, const f2f_values *v, const f2f_data *dt, const char *want) {
    int64_t family = -1;
    int64_t state = f2f_new(est, v, &family);
    if (state == 0) return;
    REFUSED(f2f_fit(family, state, dt, 0, NULL, 0), est);
    EXPECT_TEXT(want);
    OK(mojolearn_member_free(family, state));
}

static const f2f_data F2F_SHARED = {MOJOLEARN_CONFORMANCE_X, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0};
static const f2f_data F2F_COUNTS = {MOJOLEARN_CONFORMANCE_COUNTS_X, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0};

/* ---- RobustScaler(quantile_range=(10.0, 90.0)): center_ the median, scale_ the 10-90 spread (numpy's linear rule) */
static void f2f_robust(void) {
    const char *est = "RobustScaler";
    const float *x = MOJOLEARN_CONFORMANCE_X;
    double qr[2] = {10.0, 90.0};
    f2f_values v = {1, {"quantile_range"}, {MOJOLEARN_VALUE_NUMBERS}, {0}, {2}, {NULL}, {qr}};
    float out[F2F_N * F2F_W], center[F2F_D], scale[F2F_D];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "RobustScaler(quantile_range=(10.0,90.0))", &v, &F2F_SHARED, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "RobustScaler width %lld", (long long)width);
    if (f2f_vec(est, state, "center_", center, F2F_D) == F2F_D && f2f_vec(est, state, "scale_", scale, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++) {
            double s[F2F_N];
            int k = f2f_sorted_column(x, F2F_N, F2F_D, j, s);
            double med = f2f_percentile(s, k, 50.0), spread = f2f_percentile(s, k, 90.0) - f2f_percentile(s, k, 10.0);
            CHECK(f2f_close(center[j], med, 1e-5), "RobustScaler center_[%d] %g, median %g", j, center[j], med);
            CHECK(f2f_close(scale[j], spread, 1e-5), "RobustScaler scale_[%d] %g, spread %g", j, scale[j], spread);
            for (int i = 0; i < F2F_N && width == F2F_D; i++)
                CHECK(f2f_close(out[i * F2F_D + j], (x[i * F2F_D + j] - med) / spread, 1e-5),
                      "RobustScaler transform [%d,%d] %g", i, j, out[i * F2F_D + j]);
        }
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "RobustScaler.n_features_in_");
    OK(mojolearn_member_free(family, state));
    double bad[2] = {80.0, 20.0};
    f2f_values r = {1, {"quantile_range"}, {MOJOLEARN_VALUE_NUMBERS}, {0}, {2}, {NULL}, {bad}};
    f2f_fit_refused(est, &r, &F2F_SHARED, "mojolearn: invalid quantile range (80.0, 20.0)");
}

/* ---- MaxAbsScaler(copy=False): max_abs_ and scale_ the column maxima of |x|, transform x / scale_ */
static void f2f_maxabs(void) {
    const char *est = "MaxAbsScaler";
    const float *x = MOJOLEARN_CONFORMANCE_X;
    f2f_values v = {1, {"copy"}, {MOJOLEARN_VALUE_BOOL}, {0}, {0}, {NULL}, {NULL}};
    float out[F2F_N * F2F_W], maxabs[F2F_D], scale[F2F_D];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "MaxAbsScaler(copy=False)", &v, &F2F_SHARED, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "MaxAbsScaler width %lld", (long long)width);
    if (f2f_vec(est, state, "max_abs_", maxabs, F2F_D) == F2F_D && f2f_vec(est, state, "scale_", scale, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++) {
            double m = 0.0;
            for (int i = 0; i < F2F_N; i++) m = fmax(m, fabs((double)x[i * F2F_D + j]));
            CHECK(maxabs[j] == (float)m && scale[j] == (float)m, "MaxAbsScaler max_abs_[%d] %g scale_ %g, max %g", j,
                  maxabs[j], scale[j], m);
            for (int i = 0; i < F2F_N && width == F2F_D; i++)
                CHECK(f2f_close(out[i * F2F_D + j], x[i * F2F_D + j] / m, 1e-6), "MaxAbsScaler transform [%d,%d]", i, j);
        }
    CHECK(f2f_scalar(est, state, "n_samples_seen_") == (double)F2F_N, "MaxAbsScaler.n_samples_seen_");
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "MaxAbsScaler.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"numeric_mode"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"exact"}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_SHARED, "ValueError: numeric_mode must be fast, identical or None");
}

/* ---- Binarizer(threshold=5.0): 1 where x > 5 else 0; threshold='x' is a CALL-stage refusal (the first transform) */
static void f2f_binarizer(void) {
    const char *est = "Binarizer";
    const float *x = MOJOLEARN_CONFORMANCE_X;
    f2f_values v = {1, {"threshold"}, {MOJOLEARN_VALUE_FLOAT}, {5.0}, {0}, {NULL}, {NULL}};
    float out[F2F_N * F2F_W];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "Binarizer(threshold=5.0)", &v, &F2F_SHARED, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "Binarizer width %lld", (long long)width);
    for (int i = 0; i < F2F_N * F2F_D && width == F2F_D; i++)
        CHECK(out[i] == (x[i] > 5.0f ? 1.0f : 0.0f), "Binarizer [%d] %g for %g", i, out[i], x[i]);
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "Binarizer.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"threshold"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"x"}, {NULL}};
    state = f2f_new(est, &r, &family);
    if (state == 0) return;
    OK(f2f_fit(family, state, &F2F_SHARED, 0, NULL, 0));
    REFUSED(f2f_call(family, state, MOJOLEARN_OP_TRANSFORM, x, F2F_D, &F2F_SHARED, out, F2F_D),
            "Binarizer(threshold='x').transform");
    EXPECT_TEXT("ValueError: could not convert string to float: 'x'");
    OK(mojolearn_member_free(family, state));
}

/* ---- Normalizer(norm='max'): each row over its largest |value| */
static void f2f_normalizer(void) {
    const char *est = "Normalizer";
    const float *x = MOJOLEARN_CONFORMANCE_X;
    f2f_values v = {1, {"norm"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"max"}, {NULL}};
    float out[F2F_N * F2F_W];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "Normalizer(norm='max')", &v, &F2F_SHARED, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "Normalizer width %lld", (long long)width);
    for (int i = 0; i < F2F_N && width == F2F_D; i++) {
        double m = 0.0;
        for (int j = 0; j < F2F_D; j++) m = fmax(m, fabs((double)x[i * F2F_D + j]));
        for (int j = 0; j < F2F_D; j++)
            CHECK(f2f_close(out[i * F2F_D + j], x[i * F2F_D + j] / m, 1e-6), "Normalizer [%d,%d] %g", i, j,
                  out[i * F2F_D + j]);
    }
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "Normalizer.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"norm"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"l3"}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_SHARED, "mojolearn: invalid norm 'l3'");
}

/* ---- PolynomialFeatures(degree=2, include_bias=False): [x0, x1, x2, x0^2, x0 x1, x0 x2, x1^2, x1 x2, x2^2] */
static void f2f_poly(void) {
    const char *est = "PolynomialFeatures";
    const float *x = MOJOLEARN_CONFORMANCE_X;
    f2f_values v = {2, {"degree", "include_bias"}, {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL}, {2, 0}, {2, 0},
                    {NULL, NULL}, {NULL, NULL}};
    float out[F2F_N * F2F_W];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "PolynomialFeatures(degree=2,include_bias=False)", &v, &F2F_SHARED, out, &width,
                            &family);
    if (state == 0) return;
    CHECK(width == 9, "PolynomialFeatures width %lld (expected 9)", (long long)width);
    for (int i = 0; i < F2F_N && width == 9; i++) {
        const float *r = x + i * F2F_D;
        double want[9] = {r[0], r[1], r[2], (double)r[0] * r[0], (double)r[0] * r[1], (double)r[0] * r[2],
                          (double)r[1] * r[1], (double)r[1] * r[2], (double)r[2] * r[2]};
        for (int c = 0; c < 9; c++)
            CHECK(f2f_close(out[i * 9 + c], want[c], 1e-6), "PolynomialFeatures [%d,%d] %g, want %g", i, c,
                  out[i * 9 + c], want[c]);
    }
    CHECK(f2f_scalar(est, state, "n_output_features_") == 9.0, "PolynomialFeatures.n_output_features_");
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "PolynomialFeatures.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"order"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"X"}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_SHARED, "mojolearn: PolynomialFeatures order must be 'C' or 'F'");
}

/* ---- QuantileTransformer(n_quantiles=12): uniform scores in [0, 1], order kept, the column extremes at 0 and 1,
 * quantiles_ the sorted columns (n_quantiles = rows), references_ 12 even steps, inverse recovers X.
 * TRACED (audit afam2-f): x_prep/transform.mojo:100 `qt_apply_unit` maps x == quantiles_[0] to 0 and x ==
 * quantiles_[-1] to 1 exactly (uniform), else 0.5 (interp(x, Q, R) - interp(-x, -Q[::-1], -R[::-1])), scikit-learn's
 * two-sided np.interp. With every row a quantile (n_quantiles = rows), a value whose sorted occurrences span ranks
 * a .. b maps to (a + b) / 2 / (rows - 1): equal values map equal (it is a function of x), distinct values keep their
 * strict order (b of the smaller < a of the larger), and the inverse interp lands inside [a, b], where every
 * quantile is that value: X back, ties included. Properties of that formula, no stored number. */
static void f2f_quantile(void) {
    const char *est = "QuantileTransformer";
    const float *x = MOJOLEARN_CONFORMANCE_X;
    f2f_values v = {1, {"n_quantiles"}, {MOJOLEARN_VALUE_INT}, {12}, {12}, {NULL}, {NULL}};
    float out[F2F_N * F2F_W], inv[F2F_N * F2F_W], q[F2F_N * F2F_D], refs[F2F_N];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "QuantileTransformer(n_quantiles=12)", &v, &F2F_SHARED, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "QuantileTransformer width %lld", (long long)width);
    for (int j = 0; j < F2F_D && width == F2F_D; j++) {
        double s[F2F_N];
        int k = f2f_sorted_column(x, F2F_N, F2F_D, j, s);
        for (int i = 0; i < F2F_N; i++) {
            float o = out[i * F2F_D + j], xi = x[i * F2F_D + j];
            CHECK(o >= 0.0f && o <= 1.0f, "QuantileTransformer [%d,%d] %g outside [0, 1]", i, j, o);
            if (xi == (float)s[0]) CHECK(o == 0.0f, "QuantileTransformer: the column minimum maps to %g", o);
            if (xi == (float)s[k - 1]) CHECK(o == 1.0f, "QuantileTransformer: the column maximum maps to %g", o);
            for (int l = 0; l < F2F_N; l++) {
                float xl = x[l * F2F_D + j], ol = out[l * F2F_D + j];
                if (xi < xl) CHECK(o < ol, "QuantileTransformer: order lost in column %d (%g -> %g, %g -> %g)", j, xi, o, xl, ol);
                if (xi == xl) CHECK(o == ol, "QuantileTransformer: equal values %g map to %g and %g", xi, o, ol);
            }
        }
    }
    OK(f2f_call(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, out, F2F_D, &F2F_SHARED, inv, F2F_D));
    for (int i = 0; i < F2F_N * F2F_D; i++)
        CHECK(f2f_close(inv[i], x[i], 1e-4), "QuantileTransformer inverse [%d] %g, X %g", i, inv[i], x[i]);
    if (f2f_vec(est, state, "quantiles_", q, F2F_N * F2F_D) == F2F_N * F2F_D)
        for (int j = 0; j < F2F_D; j++) {
            double s[F2F_N];
            f2f_sorted_column(x, F2F_N, F2F_D, j, s);
            for (int k = 0; k < F2F_N; k++)
                CHECK(f2f_close(q[k * F2F_D + j], s[k], 1e-6), "QuantileTransformer.quantiles_[%d,%d] %g, want %g", k, j,
                      q[k * F2F_D + j], s[k]);
        }
    if (f2f_vec(est, state, "references_", refs, F2F_N) == F2F_N)
        for (int k = 0; k < F2F_N; k++)
            CHECK(f2f_close(refs[k], (double)k / (F2F_N - 1), 1e-6), "QuantileTransformer.references_[%d] %g", k, refs[k]);
    CHECK(f2f_scalar(est, state, "n_quantiles_") == 12.0, "QuantileTransformer.n_quantiles_");
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "QuantileTransformer.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"output_distribution"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"gauss"}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_SHARED, "mojolearn: invalid output_distribution 'gauss'");
}

/* ---- PowerTransformer(standardize=False): finite lambdas_, inverse recovers X */
static void f2f_power(void) {
    const char *est = "PowerTransformer";
    const float *x = MOJOLEARN_CONFORMANCE_X;
    f2f_values v = {1, {"standardize"}, {MOJOLEARN_VALUE_BOOL}, {0}, {0}, {NULL}, {NULL}};
    float out[F2F_N * F2F_W], inv[F2F_N * F2F_W], lambdas[F2F_D];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "PowerTransformer(standardize=False)", &v, &F2F_SHARED, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "PowerTransformer width %lld", (long long)width);
    if (width == F2F_D) {
        OK(f2f_call(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, out, F2F_D, &F2F_SHARED, inv, F2F_D));
        for (int i = 0; i < F2F_N * F2F_D; i++)
            CHECK(f2f_close(inv[i], x[i], 1e-3), "PowerTransformer inverse [%d] %g, X %g", i, inv[i], x[i]);
    }
    if (f2f_vec(est, state, "lambdas_", lambdas, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++) CHECK(isfinite(lambdas[j]), "PowerTransformer.lambdas_[%d] %g", j, lambdas[j]);
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "PowerTransformer.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"method"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"cox"}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_SHARED, "mojolearn: invalid method 'cox'");
}

/* ---- SimpleImputer(strategy='median') over X with two NaN cells: statistics_ the non-missing medians */
static void f2f_imputer(void) {
    const char *est = "SimpleImputer";
    float xn[F2F_N * F2F_D];
    memcpy(xn, MOJOLEARN_CONFORMANCE_X, sizeof xn);
    xn[0 * F2F_D + 0] = NAN;
    xn[7 * F2F_D + 1] = NAN;
    f2f_data dt = {xn, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0};
    f2f_values v = {1, {"strategy"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"median"}, {NULL}};
    float out[F2F_N * F2F_W], stats[F2F_D];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "SimpleImputer(strategy='median')", &v, &dt, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "SimpleImputer width %lld", (long long)width);
    if (f2f_vec(est, state, "statistics_", stats, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++) {
            double s[F2F_N];
            int k = f2f_sorted_column(xn, F2F_N, F2F_D, j, s);
            double med = f2f_percentile(s, k, 50.0);
            CHECK(f2f_close(stats[j], med, 1e-6), "SimpleImputer.statistics_[%d] %g, median %g", j, stats[j], med);
            for (int i = 0; i < F2F_N && width == F2F_D; i++) {
                double want = isnan(xn[i * F2F_D + j]) ? med : (double)xn[i * F2F_D + j];
                CHECK(f2f_close(out[i * F2F_D + j], want, 1e-6), "SimpleImputer [%d,%d] %g, want %g", i, j,
                      out[i * F2F_D + j], want);
            }
        }
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "SimpleImputer.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"strategy"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"mode"}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_SHARED, "mojolearn: SimpleImputer strategy 'mode' is not valid");
}

/* ---- KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='uniform'): equal-width bins over [min, max]; the
 * inverse is each bin's centre */
static void f2f_kbins(void) {
    const char *est = "KBinsDiscretizer";
    const float *x = MOJOLEARN_CONFORMANCE_X;
    f2f_values v = {3, {"n_bins", "encode", "strategy"}, {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT},
                    {3, 0, 0}, {3, 0, 0}, {NULL, "ordinal", "uniform"}, {NULL, NULL, NULL}};
    float out[F2F_N * F2F_W], inv[F2F_N * F2F_W];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "KBinsDiscretizer(n_bins=3,encode='ordinal',strategy='uniform')", &v, &F2F_SHARED, out,
                            &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "KBinsDiscretizer width %lld", (long long)width);
    if (width == F2F_D) {
        OK(f2f_call(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, out, F2F_D, &F2F_SHARED, inv, F2F_D));
        for (int j = 0; j < F2F_D; j++) {
            double s[F2F_N];
            int k = f2f_sorted_column(x, F2F_N, F2F_D, j, s);
            double lo = s[0], w = (s[k - 1] - s[0]) / 3.0;
            for (int i = 0; i < F2F_N; i++) {
                double b = floor(((double)x[i * F2F_D + j] - lo) / w);
                if (b > 2.0) b = 2.0;
                CHECK(out[i * F2F_D + j] == (float)b, "KBinsDiscretizer [%d,%d] code %g, want %g", i, j,
                      out[i * F2F_D + j], b);
                CHECK(f2f_close(inv[i * F2F_D + j], lo + (b + 0.5) * w, 1e-5), "KBinsDiscretizer inverse [%d,%d] %g", i,
                      j, inv[i * F2F_D + j]);
            }
        }
    }
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "KBinsDiscretizer.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"encode"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"dense"}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_SHARED, "mojolearn: invalid encode 'dense'");
}

/* ---- SplineTransformer(n_knots=3, degree=2): 3 x (3 + 2 - 1) = 12 columns; each feature's B-splines sum to one */
static void f2f_spline(void) {
    const char *est = "SplineTransformer";
    f2f_values v = {2, {"n_knots", "degree"}, {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, {3, 2}, {3, 2}, {NULL, NULL},
                    {NULL, NULL}};
    float out[F2F_N * F2F_W];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "SplineTransformer(n_knots=3,degree=2)", &v, &F2F_SHARED, out, &width, &family);
    if (state == 0) return;
    CHECK(width == 12, "SplineTransformer width %lld (expected 12)", (long long)width);
    for (int i = 0; i < F2F_N && width == 12; i++)
        for (int j = 0; j < F2F_D; j++) {
            double sum = 0.0;
            for (int b = 0; b < 4; b++) sum += out[i * 12 + j * 4 + b];
            CHECK(f2f_close(sum, 1.0, 1e-5), "SplineTransformer row %d feature %d basis sum %g", i, j, sum);
        }
    CHECK(f2f_scalar(est, state, "n_features_out_") == 12.0, "SplineTransformer.n_features_out_");
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "SplineTransformer.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"degree"}, {MOJOLEARN_VALUE_INT}, {9}, {9}, {NULL}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_SHARED, "mojolearn: SplineTransformer needs 0 <= degree <= 7");
}

/* the unseen row the encoders meet at transform (5.0 is no category of the shared X) */
static const float F2F_UNSEEN[F2F_N * F2F_D] = {5.0f, 5.0f, 5.0f};

/* ---- OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1): each value's rank among its column's
 * sorted categories; an unseen value -1; the inverse recovers X */
static void f2f_ordinal(void) {
    const char *est = "OrdinalEncoder";
    const float *x = MOJOLEARN_CONFORMANCE_X;
    f2f_values v = {2, {"handle_unknown", "unknown_value"}, {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT}, {0, -1},
                    {0, -1}, {"use_encoded_value", NULL}, {NULL, NULL}};
    float out[F2F_N * F2F_W], inv[F2F_N * F2F_W], unseen[F2F_N * F2F_W];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1)", &v, &F2F_SHARED,
                            out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "OrdinalEncoder width %lld", (long long)width);
    if (width == F2F_D) {
        for (int j = 0; j < F2F_D; j++) {
            double u[F2F_N];
            int m = f2f_categories(x, j, u);
            for (int i = 0; i < F2F_N; i++)
                CHECK(out[i * F2F_D + j] == (float)f2f_code(u, m, x[i * F2F_D + j]), "OrdinalEncoder [%d,%d] %g", i, j,
                      out[i * F2F_D + j]);
        }
        OK(f2f_call(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, out, F2F_D, &F2F_SHARED, inv, F2F_D));
        for (int i = 0; i < F2F_N * F2F_D; i++) CHECK(inv[i] == x[i], "OrdinalEncoder inverse [%d] %g, X %g", i, inv[i], x[i]);
        OK(f2f_call(family, state, MOJOLEARN_OP_TRANSFORM, F2F_UNSEEN, F2F_D, &F2F_SHARED, unseen, F2F_D));
        CHECK(unseen[0] == -1.0f && unseen[1] == -1.0f && unseen[2] == -1.0f, "OrdinalEncoder unseen row %g %g %g",
              unseen[0], unseen[1], unseen[2]);
    }
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "OrdinalEncoder.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"handle_unknown"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"skip"}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_SHARED, "mojolearn: invalid handle_unknown 'skip'");
}

/* ---- OneHotEncoder(handle_unknown='ignore'): 6 categories per column, one 1 per column block; an unseen row is all
 * zeros; the inverse recovers X */
static void f2f_onehot(void) {
    const char *est = "OneHotEncoder";
    const float *x = MOJOLEARN_CONFORMANCE_X;
    f2f_values v = {1, {"handle_unknown"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"ignore"}, {NULL}};
    float out[F2F_N * F2F_W], inv[F2F_N * F2F_W], unseen[F2F_N * F2F_W];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "OneHotEncoder(handle_unknown='ignore')", &v, &F2F_SHARED, out, &width, &family);
    if (state == 0) return;
    int off[F2F_D + 1] = {0};
    double u[F2F_D][F2F_N];
    int m[F2F_D];
    for (int j = 0; j < F2F_D; j++) {
        m[j] = f2f_categories(x, j, u[j]);
        off[j + 1] = off[j] + m[j];
    }
    CHECK(width == off[F2F_D], "OneHotEncoder width %lld (expected %d)", (long long)width, off[F2F_D]);
    if (width == off[F2F_D]) {
        for (int i = 0; i < F2F_N; i++)
            for (int j = 0; j < F2F_D; j++)
                for (int c = 0; c < m[j]; c++) {
                    float want = c == f2f_code(u[j], m[j], x[i * F2F_D + j]) ? 1.0f : 0.0f;
                    CHECK(out[i * width + off[j] + c] == want, "OneHotEncoder [%d, feature %d, category %d] %g", i, j, c,
                          out[i * width + off[j] + c]);
                }
        OK(f2f_call(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, out, width, &F2F_SHARED, inv, F2F_D));
        for (int i = 0; i < F2F_N * F2F_D; i++) CHECK(inv[i] == x[i], "OneHotEncoder inverse [%d] %g, X %g", i, inv[i], x[i]);
        OK(f2f_call(family, state, MOJOLEARN_OP_TRANSFORM, F2F_UNSEEN, F2F_D, &F2F_SHARED, unseen, width));
        for (int c = 0; c < width; c++) CHECK(unseen[c] == 0.0f, "OneHotEncoder unseen row column %d is %g", c, unseen[c]);
    }
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "OneHotEncoder.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"handle_unknown"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"skip"}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_SHARED, "mojolearn: OneHotEncoder handle_unknown='skip' is not valid");
}

/* ---- Log1pTransformer(base=2.0) on the counts: log1p(x) / ln 2 */
static void f2f_log1p(void) {
    const char *est = "Log1pTransformer";
    const float *x = MOJOLEARN_CONFORMANCE_COUNTS_X;
    f2f_values v = {1, {"base"}, {MOJOLEARN_VALUE_FLOAT}, {2.0}, {0}, {NULL}, {NULL}};
    float out[F2F_N * F2F_W];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "Log1pTransformer(base=2.0)", &v, &F2F_COUNTS, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "Log1pTransformer width %lld", (long long)width);
    for (int i = 0; i < F2F_N * F2F_D && width == F2F_D; i++)
        CHECK(f2f_close(out[i], log1p((double)x[i]) / log(2.0), 1e-6), "Log1pTransformer [%d] %g for %g", i, out[i], x[i]);
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "Log1pTransformer.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"base"}, {MOJOLEARN_VALUE_FLOAT}, {1.0}, {0}, {NULL}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_COUNTS, "ValueError: base must be above zero and not 1, or None, got 1.0");
}

/* ---- ArcsinhTransformer(cofactor=2.0): asinh(x / 2); the inverse recovers X */
static void f2f_arcsinh(void) {
    const char *est = "ArcsinhTransformer";
    const float *x = MOJOLEARN_CONFORMANCE_COUNTS_X;
    f2f_values v = {1, {"cofactor"}, {MOJOLEARN_VALUE_FLOAT}, {2.0}, {0}, {NULL}, {NULL}};
    float out[F2F_N * F2F_W], inv[F2F_N * F2F_W];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "ArcsinhTransformer(cofactor=2.0)", &v, &F2F_COUNTS, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "ArcsinhTransformer width %lld", (long long)width);
    if (width == F2F_D) {
        for (int i = 0; i < F2F_N * F2F_D; i++)
            CHECK(f2f_close(out[i], asinh((double)x[i] / 2.0), 1e-6), "ArcsinhTransformer [%d] %g for %g", i, out[i], x[i]);
        OK(f2f_call(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, out, F2F_D, &F2F_COUNTS, inv, F2F_D));
        for (int i = 0; i < F2F_N * F2F_D; i++)
            CHECK(f2f_close(inv[i], x[i], 1e-5), "ArcsinhTransformer inverse [%d] %g, X %g", i, inv[i], x[i]);
    }
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "ArcsinhTransformer.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"cofactor"}, {MOJOLEARN_VALUE_FLOAT}, {0.0}, {0}, {NULL}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_COUNTS, "ValueError: cofactor must be a finite number above zero, got 0.0");
}

/* ---- TotalCountNormalizer(target_sum=10.0): every row sums to 10; target_sum_ 10; no column excluded */
static void f2f_totalcount(void) {
    const char *est = "TotalCountNormalizer";
    f2f_values v = {1, {"target_sum"}, {MOJOLEARN_VALUE_FLOAT}, {10.0}, {0}, {NULL}, {NULL}};
    float out[F2F_N * F2F_W], excluded[F2F_D];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "TotalCountNormalizer(target_sum=10.0)", &v, &F2F_COUNTS, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "TotalCountNormalizer width %lld", (long long)width);
    for (int i = 0; i < F2F_N && width == F2F_D; i++) {
        double sum = 0.0;
        for (int j = 0; j < F2F_D; j++) sum += out[i * F2F_D + j];
        CHECK(f2f_close(sum, 10.0, 1e-5), "TotalCountNormalizer row %d sums to %g", i, sum);
    }
    CHECK(f2f_scalar(est, state, "target_sum_") == 10.0, "TotalCountNormalizer.target_sum_");
    if (f2f_vec(est, state, "excluded_", excluded, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++) CHECK(excluded[j] == 0.0f, "TotalCountNormalizer.excluded_[%d] %g", j, excluded[j]);
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "TotalCountNormalizer.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"target_sum"}, {MOJOLEARN_VALUE_FLOAT}, {-1.0}, {0}, {NULL}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_COUNTS, "ValueError: target_sum must be above zero or None, got -1.0");
}

/* ---- ClippedStandardScaler(max_value=1.0) on the counts: mean_ and var_ (ddof 1) of each column, std_ = scale_ =
 * its root, the output clip((x - mean_) / scale_, -1, 1) */
static void f2f_clipped(void) {
    const char *est = "ClippedStandardScaler";
    const float *x = MOJOLEARN_CONFORMANCE_COUNTS_X;
    f2f_values v = {1, {"max_value"}, {MOJOLEARN_VALUE_FLOAT}, {1.0}, {0}, {NULL}, {NULL}};
    float out[F2F_N * F2F_W], mean[F2F_D], var[F2F_D], scale[F2F_D], stdv[F2F_D];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "ClippedStandardScaler(max_value=1.0)", &v, &F2F_COUNTS, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "ClippedStandardScaler width %lld", (long long)width);
    if (f2f_vec(est, state, "mean_", mean, F2F_D) == F2F_D && f2f_vec(est, state, "var_", var, F2F_D) == F2F_D &&
        f2f_vec(est, state, "scale_", scale, F2F_D) == F2F_D && f2f_vec(est, state, "std_", stdv, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++) {
            double mu = 0.0, ss = 0.0;
            for (int i = 0; i < F2F_N; i++) mu += x[i * F2F_D + j];
            mu /= F2F_N;
            for (int i = 0; i < F2F_N; i++) ss += (x[i * F2F_D + j] - mu) * (x[i * F2F_D + j] - mu);
            CHECK(f2f_close(mean[j], mu, 1e-5), "ClippedStandardScaler.mean_[%d] %g, want %g", j, mean[j], mu);
            CHECK(f2f_close(var[j], ss / (F2F_N - 1), 1e-5), "ClippedStandardScaler.var_[%d] %g", j, var[j]);
            CHECK(f2f_close(scale[j], sqrt(var[j]), 1e-5) && stdv[j] == scale[j], "ClippedStandardScaler.scale_[%d] %g",
                  j, scale[j]);
            for (int i = 0; i < F2F_N && width == F2F_D; i++) {
                double z = (x[i * F2F_D + j] - (double)mean[j]) / (double)scale[j];
                z = z > 1.0 ? 1.0 : (z < -1.0 ? -1.0 : z);
                CHECK(f2f_close(out[i * F2F_D + j], z, 1e-5), "ClippedStandardScaler [%d,%d] %g, want %g", i, j,
                      out[i * F2F_D + j], z);
            }
        }
    CHECK(f2f_scalar(est, state, "n_samples_seen_") == (double)F2F_N, "ClippedStandardScaler.n_samples_seen_");
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "ClippedStandardScaler.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"max_value"}, {MOJOLEARN_VALUE_FLOAT}, {0.0}, {0}, {NULL}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_COUNTS, "ValueError: max_value must be above zero or None, got 0.0");
}

/* ---- RegressOut on the counts with one covariate (the row number, given as y to fit AND transform): every residual
 * column is orthogonal to the centred covariate */
static void f2f_regress(void) {
    const char *est = "RegressOut";
    const float *cov = MOJOLEARN_CONFORMANCE_Y;
    f2f_data dt = {MOJOLEARN_CONFORMANCE_COUNTS_X, cov, 1, MOJOLEARN_DTYPE_F32, 0, 1};
    f2f_values v = {1, {"device"}, {MOJOLEARN_VALUE_NONE}, {0}, {0}, {NULL}, {NULL}};
    float out[F2F_N * F2F_W], coef[F2F_D], cmean[1];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "RegressOut(device=None)", &v, &dt, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "RegressOut width %lld", (long long)width);
    double cbar = 0.0;
    for (int i = 0; i < F2F_N; i++) cbar += cov[i];
    cbar /= F2F_N;
    for (int j = 0; j < F2F_D && width == F2F_D; j++) {
        double dot = 0.0;
        for (int i = 0; i < F2F_N; i++) dot += out[i * F2F_D + j] * (cov[i] - cbar);
        CHECK(fabs(dot) <= 1e-3, "RegressOut column %d residuals . centred covariate = %g", j, dot);
    }
    CHECK(f2f_scalar(est, state, "n_covariates_") == 1.0, "RegressOut.n_covariates_");
    if (f2f_vec(est, state, "covariate_mean_", cmean, 1) == 1)
        CHECK(f2f_close(cmean[0], cbar, 1e-6), "RegressOut.covariate_mean_ %g, want %g", cmean[0], cbar);
    float cscale[1], mean[F2F_D];
    if (f2f_vec(est, state, "covariate_scale_", cscale, 1) == 1) CHECK(cscale[0] > 0.0f, "RegressOut.covariate_scale_");
    if (f2f_vec(est, state, "mean_", mean, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++) CHECK(isfinite(mean[j]), "RegressOut.mean_[%d]", j);
    if (f2f_vec(est, state, "coef_", coef, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++) CHECK(isfinite(coef[j]), "RegressOut.coef_[%d]", j);
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "RegressOut.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"device"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"tpu"}, {NULL}};
    f2f_fit_refused(est, &r, &dt, "ValueError: device must be 'gpu', 'cpu' or None, got 'tpu'");
}

/* the kept columns of a selector: each output column is one of X's columns */
static void f2f_columns_of(const char *tag, const float *out, int64_t width, const float *x) {
    for (int64_t c = 0; c < width; c++) {
        int found = 0;
        for (int j = 0; j < F2F_D && !found; j++) {
            int same = 1;
            for (int i = 0; i < F2F_N && same; i++) same = out[i * width + c] == x[i * F2F_D + j];
            found = same;
        }
        CHECK(found, "%s output column %lld is no column of X", tag, (long long)c);
    }
}

/* ---- HighlyVariableGenes(n_top_genes=2, n_bins=1) on the counts: two of X's columns kept; then with two batches
 * (y labels 3.0 / 7.0: the core encodes them and hands the batch count as the fit's option word) */
static void f2f_hvg(void) {
    const char *est = "HighlyVariableGenes";
    const float *x = MOJOLEARN_CONFORMANCE_COUNTS_X;
    f2f_values v = {2, {"n_top_genes", "n_bins"}, {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, {2, 1}, {2, 1},
                    {NULL, NULL}, {NULL, NULL}};
    float out[F2F_N * F2F_W], means[F2F_D];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "HighlyVariableGenes(n_top_genes=2,n_bins=1)", &v, &F2F_COUNTS, out, &width, &family);
    if (state == 0) return;
    CHECK(width == 2, "HighlyVariableGenes width %lld (expected 2)", (long long)width);
    if (width == 2) f2f_columns_of("HighlyVariableGenes", out, width, x);
    CHECK(f2f_scalar(est, state, "n_highly_variable_") == 2.0, "HighlyVariableGenes.n_highly_variable_");
    if (f2f_vec(est, state, "means_", means, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++) CHECK(isfinite(means[j]), "HighlyVariableGenes.means_[%d]", j);
    float disp[F2F_D];
    f2f_vec(est, state, "dispersions_", disp, F2F_D);
    f2f_vec(est, state, "dispersions_norm_", disp, F2F_D);
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "HighlyVariableGenes.n_features_in_");
    /* lane AUDIT-RSCE: highly_variable_ is the int32 0 / 1 mask (int32 words of the state, "as": "I32"), two genes
     * set, the kept columns; a 'seurat' fit has no variances_ (its block holds the dispersions): Python's words */
    {
        int32_t hv[F2F_D];
        int64_t r = 0, c = 0, t = -1;
        OK(mojolearn_estimator_attribute(est, state, "highly_variable_", NULL, 0, -1, &r, &c, &t));
        CHECK(t == MOJOLEARN_DTYPE_I32 && r * c == F2F_D, "HighlyVariableGenes.highly_variable_: dtype %lld, %lld x %lld",
              (long long)t, (long long)r, (long long)c);
        if (r * c == F2F_D) {
            OK(mojolearn_estimator_attribute(est, state, "highly_variable_", hv, (int64_t)sizeof hv, MOJOLEARN_DTYPE_I32,
                                             &r, &c, &t));
            int set = 0;
            for (int j = 0; j < F2F_D; j++) {
                CHECK(hv[j] == 0 || hv[j] == 1, "HighlyVariableGenes.highly_variable_[%d] = %d", j, (int)hv[j]);
                set += hv[j] == 1;
            }
            CHECK(set == 2, "HighlyVariableGenes.highly_variable_ sets %d genes (expected 2)", set);
            if (width == 2) {
                int64_t k = 0;
                for (int j = 0; j < F2F_D && k < 2; j++) {
                    if (hv[j] != 1) continue;
                    int same = 1;
                    for (int i = 0; i < F2F_N && same; i++) same = out[i * width + k] == x[i * F2F_D + j];
                    CHECK(same, "HighlyVariableGenes output column %lld is not the flagged gene %d", (long long)k, j);
                    k++;
                }
            }
        }
        REFUSED(mojolearn_estimator_attribute(est, state, "variances_", NULL, 0, -1, &r, &c, &t),
                "variances_ of a 'seurat' fit");
        CHECK(strstr(last_error(), "object has no attribute 'variances_'") != NULL,
              "HighlyVariableGenes.variances_ of a 'seurat' fit: %s", last_error());
    }
    OK(mojolearn_member_free(family, state));
    double batches[F2F_N];
    for (int i = 0; i < F2F_N; i++) batches[i] = MOJOLEARN_CONFORMANCE_Y_CODES[i] ? 7.0 : 3.0;
    f2f_data dt = {x, batches, 1, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, 0};
    state = f2f_run(est, "HighlyVariableGenes(n_top_genes=2,n_bins=1)/batches", &v, &dt, out, &width, &family);
    if (state == 0) return;
    CHECK(width == 2, "HighlyVariableGenes with batches: width %lld", (long long)width);
    if (width == 2) f2f_columns_of("HighlyVariableGenes with batches", out, width, x);
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"flavor"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"seurat_v4"}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_COUNTS,
                    "ValueError: flavor must be 'seurat', 'cell_ranger' or 'seurat_v3', got 'seurat_v4'");
}

/* ---- VarianceThreshold(threshold=1.0): every column kept (population variances about 25); 30.0 keeps none */
static void f2f_variance(void) {
    const char *est = "VarianceThreshold";
    const float *x = MOJOLEARN_CONFORMANCE_X;
    f2f_values v = {1, {"threshold"}, {MOJOLEARN_VALUE_FLOAT}, {1.0}, {0}, {NULL}, {NULL}};
    float out[F2F_N * F2F_W], var[F2F_D];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "VarianceThreshold(threshold=1.0)", &v, &F2F_SHARED, out, &width, &family);
    if (state == 0) return;
    CHECK(width == F2F_D, "VarianceThreshold width %lld", (long long)width);
    for (int i = 0; i < F2F_N * F2F_D && width == F2F_D; i++) CHECK(out[i] == x[i], "VarianceThreshold [%d] %g", i, out[i]);
    if (f2f_vec(est, state, "variances_", var, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++) {
            double mu = 0.0, ss = 0.0;
            for (int i = 0; i < F2F_N; i++) mu += x[i * F2F_D + j];
            mu /= F2F_N;
            for (int i = 0; i < F2F_N; i++) ss += (x[i * F2F_D + j] - mu) * (x[i * F2F_D + j] - mu);
            CHECK(f2f_close(var[j], ss / F2F_N, 1e-5), "VarianceThreshold.variances_[%d] %g, want %g", j, var[j],
                  ss / F2F_N);
        }
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "VarianceThreshold.n_features_in_");
    OK(mojolearn_member_free(family, state));
    /* TRACED (audit afam2-f): core/select_member.mojo:615 raises "No feature in X meets the variance threshold " +
     * `_fixed5`(threshold) (:538: Int(30.0 * 100000 + 0.5) = 3000000 -> "30" "." "00000"), scikit-learn's
     * "{0:.5f}" text; the variances (about 25, below) all fall under 30, so the fit keeps none */
    f2f_values r = {1, {"threshold"}, {MOJOLEARN_VALUE_FLOAT}, {30.0}, {0}, {NULL}, {NULL}};
    f2f_fit_refused(est, &r, &F2F_SHARED, "No feature in X meets the variance threshold 30.00000");
}

/* ---- SelectKBest(score_func='f_classif', k=2) on y labels 3.0 / 7.0 (the core encodes them): two of X's columns,
 * finite positive scores, p-values in [0, 1] */
static void f2f_kbest(void) {
    const char *est = "SelectKBest";
    const float *x = MOJOLEARN_CONFORMANCE_X;
    double labels[F2F_N];
    for (int i = 0; i < F2F_N; i++) labels[i] = MOJOLEARN_CONFORMANCE_Y_CODES[i] ? 7.0 : 3.0;
    f2f_data dt = {x, labels, 1, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, 0};
    f2f_values v = {2, {"score_func", "k"}, {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT}, {0, 2}, {0, 2},
                    {"f_classif", NULL}, {NULL, NULL}};
    float out[F2F_N * F2F_W], scores[F2F_D], pvalues[F2F_D];
    int64_t width = 0, family = -1;
    int64_t state = f2f_run(est, "SelectKBest(score_func='f_classif',k=2)", &v, &dt, out, &width, &family);
    if (state == 0) return;
    CHECK(width == 2, "SelectKBest width %lld (expected 2)", (long long)width);
    if (width == 2) f2f_columns_of("SelectKBest", out, width, x);
    if (f2f_vec(est, state, "scores_", scores, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++) CHECK(isfinite(scores[j]) && scores[j] > 0.0f, "SelectKBest.scores_[%d] %g", j, scores[j]);
    if (f2f_vec(est, state, "pvalues_", pvalues, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++)
            CHECK(pvalues[j] >= 0.0f && pvalues[j] <= 1.0f, "SelectKBest.pvalues_[%d] %g", j, pvalues[j]);
    CHECK(attr_i64(est, state, "n_features_in_") == F2F_D, "SelectKBest.n_features_in_");
    OK(mojolearn_member_free(family, state));
    f2f_values r = {1, {"score_func"}, {MOJOLEARN_VALUE_TEXT}, {0}, {0}, {"anova"}, {NULL}};
    f2f_fit_refused(est, &r, &dt,
                    "TypeError: mojolearn: SelectKBest score_func must be f_classif, chi2, f_regression, r_regression, "
                    "mutual_info_classif or mutual_info_regression; a user callable is not supported");
}

/* ---- the three classes the C path does not serve yet: refused by name, first, in their schema words */
static void f2f_pending(void) {
    int64_t family = -1, state = 0;
    REFUSED(mojolearn_estimator_new_named("TargetEncoder", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state),
            "TargetEncoder (c_pending)");
    EXPECT_TEXT("NotImplementedError: mojolearn core C API: TargetEncoder is not served yet (its fit is two member calls, "
                "the categories then the target program with the target's kind, class codes and cross-fitting folds, "
                "which the core's C door does not stage yet)");
    REFUSED(mojolearn_estimator_new_named("LabelEncoder", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state),
            "LabelEncoder (c_pending)");
    EXPECT_TEXT("NotImplementedError: mojolearn core C API: LabelEncoder is not served yet (a y-only transformer: the C "
                "path encodes labels for fit and score only, and the Prep member kind 18 reads raw label words with a "
                "load-kind word)");
    REFUSED(mojolearn_estimator_new_named("LabelBinarizer", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state),
            "LabelBinarizer (c_pending)");
    EXPECT_TEXT("NotImplementedError: mojolearn core C API: LabelBinarizer is not served yet (a y-only transformer: the "
                "C path encodes labels for fit and score only, and the Prep member kind 18 binarizes under "
                "PREP_LABEL_BINARIZE with per-call words [K, W, neg_label, pos_label])");
}

static void smoke_fam2f(void) {
    OK(mojolearn_core_column(NULL, NULL, &f2f_mode));
    /* both families route on this library's column (its device, its mode) */
    OK(mojolearn_member_route_check(MOJOLEARN_FAMILY_PREP, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
    OK(mojolearn_member_route_check(MOJOLEARN_FAMILY_SELECT, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
    f2f_robust();
    f2f_maxabs();
    f2f_binarizer();
    f2f_normalizer();
    f2f_poly();
    f2f_quantile();
    f2f_power();
    f2f_imputer();
    f2f_kbins();
    f2f_spline();
    f2f_ordinal();
    f2f_onehot();
    f2f_log1p();
    f2f_arcsinh();
    f2f_totalcount();
    f2f_clipped();
    f2f_regress();
    f2f_hvg();
    f2f_variance();
    f2f_kbest();
    f2f_pending();
}

#endif /* MOJOLEARN_SMOKE_FAM2F_H */

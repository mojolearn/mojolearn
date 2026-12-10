/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_fam2f.h: THE PREP (35) AND SELECT (36) FAMILIES FROM PLAIN C (lane fam2-f, family wave pass 2, 2026-12-06).
 *
 * Included by capi/tests/capi_smoke.c BEFORE `int main` (it uses that file's CHECK, OK, last_error and the conformance
 * fixture arrays of conformance.h); main calls smoke_fam2f().
 *
 * Lane csmoke2-a (2026-12-09): every class's case moved to member_cases_csmoke_a.json as data (fam2f_*: fit, the
 * transform's width and finiteness, a second state's fit_transform equal to it, the values the class's definition gives
 * on the fixture (written out: the quarters of the shared X and the small counts make every one exact or a short
 * fraction), the inverse recovering X, the attributes, n_features_in_, each refusal in its words, two fits one digest;
 * C recoverable at 830ccb6d3b). What stays here:
 *   - the C interface's route entries of both families and the family code of the three classes once c_pending;
 *   - Lane conv-a (2026-12-09): QuantileTransformer's order / extremes, SplineTransformer's per-feature sums,
 *     ClippedStandardScaler's scale_ = sqrt(var_) and RegressOut's orthogonality moved to member_cases_conv_a.json
 *     (fam2f_*; C recoverable at 5962180d95). Still FORM NEEDED (conv-a RESULT): ClippedStandardScaler's clipped
 *     transform clip((x - mean_) / scale_, -1, 1), and the selectors' output columns being columns of X
 *     (HighlyVariableGenes, with and without batches; SelectKBest: which columns is the fit's decision).
 * Every member is made with the library's default device: on a GPU library every case runs on that GPU.
 */
#ifndef MOJOLEARN_SMOKE_FAM2F_H
#define MOJOLEARN_SMOKE_FAM2F_H

enum { F2F_N = MOJOLEARN_CONFORMANCE_ROWS, F2F_D = MOJOLEARN_CONFORMANCE_COLS, F2F_W = 32 };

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

static int64_t f2f_new(const char *est, const f2f_values *v, int64_t *family) {
    int64_t state = 0;
    OK(mojolearn_estimator_new_named(est, v->n, v->keys, v->kinds, v->numbers, v->integers, v->texts, v->tuples, family,
                                     &state));
    return state;
}

static int64_t f2f_fit(int64_t family, int64_t state, const f2f_data *dt) {
    int64_t yr = dt->y ? F2F_N : 0, yc = dt->y ? dt->y_cols : 0;
    return mojolearn_member_fit(family, state, dt->x, F2F_N, F2F_D, MOJOLEARN_DTYPE_F32, dt->y, yr, yc, dt->y_dtype, NULL,
                                0, MOJOLEARN_DTYPE_F32, dt->classes, 0, 0, NULL, 0, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL,
                                NULL, NULL, NULL, NULL);
}

/* TRANSFORM of the F2F_N rows of dt->x into dst (dst_cols wide) */
static int64_t f2f_transform(int64_t family, int64_t state, const f2f_data *dt, float *dst, int64_t dst_cols) {
    const void *y = dt->transform_y ? dt->y : NULL;
    return mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, dt->x, F2F_N, F2F_D, MOJOLEARN_DTYPE_F32, y,
                                 y ? F2F_N : 0, y ? dt->y_cols : 0, dt->y_dtype, NULL, 0, 0, dst, F2F_N, dst_cols,
                                 MOJOLEARN_DTYPE_F32, 0, NULL);
}

/* a fitted state of `est` with its transform of the fit's X into out (width columns); 0 when it failed */
static int64_t f2f_fitted(const char *est, const f2f_values *v, const f2f_data *dt, float *out, int64_t width,
                          int64_t *family) {
    int64_t state = f2f_new(est, v, family);
    if (state == 0) return 0;
    OK(f2f_fit(*family, state, dt));
    OK(f2f_transform(*family, state, dt, out, width));
    return state;
}

static const f2f_data F2F_COUNTS = {MOJOLEARN_CONFORMANCE_COUNTS_X, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0};

/* (QuantileTransformer's order / extremes, SplineTransformer's per-feature sums, ClippedStandardScaler's scale_ =
   sqrt(var_) and RegressOut's orthogonality: member cases fam2f_* of member_cases_conv_a.json, lane conv-a) */

/* FORM NEEDED: ClippedStandardScaler(max_value=1.0) on the counts: the output clip((x - mean_) / scale_, -1, 1) (an
 * output computed from an input and two per-column outputs, clipped: no version-2 token) */
static void f2f_clipped_relations(void) {
    const char *est = "ClippedStandardScaler";
    const float *x = MOJOLEARN_CONFORMANCE_COUNTS_X;
    f2f_values v = {1, {"max_value"}, {MOJOLEARN_VALUE_FLOAT}, {1.0}, {0}, {NULL}, {NULL}};
    float out[F2F_N * F2F_D], mean[F2F_D], scale[F2F_D];
    int64_t family = -1;
    int64_t state = f2f_fitted(est, &v, &F2F_COUNTS, out, F2F_D, &family);
    if (state == 0) return;
    if (f2f_vec(est, state, "mean_", mean, F2F_D) == F2F_D && f2f_vec(est, state, "scale_", scale, F2F_D) == F2F_D)
        for (int j = 0; j < F2F_D; j++) {
            for (int i = 0; i < F2F_N; i++) {
                double z = (x[i * F2F_D + j] - (double)mean[j]) / (double)scale[j];
                z = z > 1.0 ? 1.0 : (z < -1.0 ? -1.0 : z);
                CHECK(f2f_close(out[i * F2F_D + j], z, 1e-5), "ClippedStandardScaler [%d,%d] %g, want %g", i, j,
                      out[i * F2F_D + j], z);
            }
        }
    OK(mojolearn_member_free(family, state));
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

/* FORM NEEDED (an output column equal to SOME column of an input, which one decided by the fit): the selectors' two
 * output columns are columns of X: HighlyVariableGenes(n_top_genes=2, n_bins=1) on the
 * counts (the flagged genes of highly_variable_, in order), again with two batches (y labels 3.0 / 7.0), and
 * SelectKBest(score_func='f_classif', k=2) on y labels 3.0 / 7.0 */
static void f2f_selected_columns(void) {
    const char *est = "HighlyVariableGenes";
    const float *x = MOJOLEARN_CONFORMANCE_COUNTS_X;
    f2f_values v = {2, {"n_top_genes", "n_bins"}, {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, {2, 1}, {2, 1},
                    {NULL, NULL}, {NULL, NULL}};
    float out[F2F_N * 2];
    int64_t family = -1;
    int64_t state = f2f_fitted(est, &v, &F2F_COUNTS, out, 2, &family);
    if (state != 0) {
        f2f_columns_of("HighlyVariableGenes", out, 2, x);
        int32_t hv[F2F_D];
        int64_t r = 0, c = 0, t = -1;
        OK(mojolearn_estimator_attribute(est, state, "highly_variable_", hv, (int64_t)sizeof hv, MOJOLEARN_DTYPE_I32, &r,
                                         &c, &t));
        int64_t k = 0;
        for (int j = 0; j < F2F_D && k < 2; j++) {
            if (hv[j] != 1) continue;
            int same = 1;
            for (int i = 0; i < F2F_N && same; i++) same = out[i * 2 + k] == x[i * F2F_D + j];
            CHECK(same, "HighlyVariableGenes output column %lld is not the flagged gene %d", (long long)k, j);
            k++;
        }
        OK(mojolearn_member_free(family, state));
    }
    double batches[F2F_N];
    for (int i = 0; i < F2F_N; i++) batches[i] = MOJOLEARN_CONFORMANCE_Y_CODES[i] ? 7.0 : 3.0;
    f2f_data bt = {x, batches, 1, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, 0};
    state = f2f_fitted(est, &v, &bt, out, 2, &family);
    if (state != 0) {
        f2f_columns_of("HighlyVariableGenes with batches", out, 2, x);
        OK(mojolearn_member_free(family, state));
    }
    const float *sx = MOJOLEARN_CONFORMANCE_X;
    f2f_data kt = {sx, batches, 1, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, 0};
    f2f_values kv = {2, {"score_func", "k"}, {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT}, {0, 2}, {0, 2},
                     {"f_classif", NULL}, {NULL, NULL}};
    state = f2f_fitted("SelectKBest", &kv, &kt, out, 2, &family);
    if (state != 0) {
        f2f_columns_of("SelectKBest", out, 2, sx);
        OK(mojolearn_member_free(family, state));
    }
}

/* ---- KEPT (C interface): the three classes this smoke once expected refused (c_pending) are SERVED since wave 1
 * (lane M-PREP): each is made by name with its defaults, its family code the Prep family's; their fits, transforms and
 * fitted attributes are checked in capi/tests/smoke_p3prep.h */
static void f2f_pending(void) {
    static const char *const served[3] = {"TargetEncoder", "LabelEncoder", "LabelBinarizer"};
    for (int i = 0; i < 3; i++) {
        int64_t family = -1, state = 0;
        OK(mojolearn_estimator_new_named(served[i], 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
        CHECK(family == MOJOLEARN_FAMILY_PREP && state != 0, "%s is not a Prep member state", served[i]);
        if (state != 0) OK(mojolearn_member_free(family, state));
    }
}

static void smoke_fam2f(void) {
    /* both families route on this library's column (its device, its mode) */
    OK(mojolearn_member_route_check(MOJOLEARN_FAMILY_PREP, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
    OK(mojolearn_member_route_check(MOJOLEARN_FAMILY_SELECT, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
    f2f_clipped_relations();
    f2f_selected_columns();
    f2f_pending();
}

#endif /* MOJOLEARN_SMOKE_FAM2F_H */

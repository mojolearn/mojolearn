/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3prep.h: lane M-PREP's C cases (C_LIBRARY_PASS3_SPEC.md 7.1 row M-PREP), included by capi_smoke.c
 * after its helpers (OK / CHECK / REFUSED / last_error). Part "p3prep".
 *
 * (LabelEncoder, LabelBinarizer, MultiLabelBinarizer and TargetEncoder's values, attributes and refusals are member
 * cases csmoke_c.p3prep_* of capi/tests/member_cases_csmoke_c.json; lane csmoke2-c, 2026-12-09.) What stays here is
 * the C interface itself and what the case form cannot carry yet:
 *
 *   LabelEncoder / LabelBinarizer   the two-call sizing of transform (mojolearn_member_outputs: one int32 code per
 *                     label; one int32 column per class); TEXT classes_ read as stored (the NUL-ended texts, bytes).
 *   TargetEncoder     categories_ / encodings_ by item (mojolearn_estimator_attribute_items / _item: one array per
 *                     column; column 0 holds the categories 0, 1, 2, _prep_encode.py:335).
 *   Scrublet          (its X is 120 x 40, over the case form's 4,096 inline elements) properties (the class's
 *                     docstring, bindings/mojolearn/_prep_stateless.py:1040-1068): one score,
 *                     error and z per cell, m = int(n * sim_doublet_ratio) simulated, doublet_parents_ m x 2 cells
 *                     below n, predicted_doublets_ 0 / 1 and equal to fit_predict's output; two fits equal (the same
 *                     seed: the same words).
 */
#ifndef MOJOLEARN_SMOKE_P3PREP_H
#define MOJOLEARN_SMOKE_P3PREP_H

#include <math.h>
#include <string.h>

static int64_t p3prep_new(const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
                          const double *numbers, const int64_t *integers, int64_t *state) {
    int64_t family = -1;
    *state = 0;
    OK(mojolearn_estimator_new_named(name, n, keys, kinds, numbers, integers, NULL, NULL, &family, state));
    return family;
}

/* a y-only fit (no X) of n labels of `dtype`, classes = MOJOLEARN_CLASSES_LABELS; fit_output 0 */
static int64_t p3prep_fit_y(int64_t family, int64_t state, const void *y, int64_t n, int64_t dtype) {
    return mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, n, 1, dtype, NULL, 0,
                                MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                                NULL, NULL, NULL);
}

/* the two-call sizing (one int32 code per label) and TEXT classes_ as stored (code-point order "B" < "a" < "b") */
static void p3prep_label_encoder(void) {
    int64_t state = 0;
    int64_t family = p3prep_new(MOJOLEARN_EST_LABELENCODER, 0, NULL, NULL, NULL, NULL, &state);
    int64_t y[4] = {10, 30, 20, 10};
    OK(p3prep_fit_y(family, state, y, 4, MOJOLEARN_DTYPE_I64));
    int64_t orows = -1, oc = -1, od = -1, r = -1, c = -1, t = -1;
    OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_TRANSFORM, 0, 2, 0, 1, &orows, &oc, &od));
    CHECK(orows == 2 && oc == 1 && od == MOJOLEARN_DTYPE_I32, "LabelEncoder transform sized %lld x %lld dtype %lld",
          (long long)orows, (long long)oc, (long long)od);
    const char text[] = "b\0a\0B\0a";
    OK(p3prep_fit_y(family, state, text, 4, MOJOLEARN_DTYPE_TEXT));
    char shown[16];
    memset(shown, 0x7f, sizeof shown);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_LABELENCODER, state, "classes_", shown, (int64_t)sizeof shown, -1,
                                     &r, &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_TEXT && c == 6 && memcmp(shown, "B\0a\0b\0", 6) == 0,
          "TEXT LabelEncoder classes_ are not \"B\\0a\\0b\\0\"");
    OK(mojolearn_member_free(family, state));
}

/* the two-call sizing: one int32 column per class */
static void p3prep_label_binarizer(void) {
    int64_t state = 0;
    int64_t family = p3prep_new(MOJOLEARN_EST_LABELBINARIZER, 0, NULL, NULL, NULL, NULL, &state);
    int64_t y[5] = {1, 2, 6, 4, 2};
    OK(p3prep_fit_y(family, state, y, 5, MOJOLEARN_DTYPE_I64));
    int64_t orows = -1, oc = -1, od = -1;
    OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_TRANSFORM, 0, 2, 0, 1, &orows, &oc, &od));
    CHECK(orows == 2 && oc == 4 && od == MOJOLEARN_DTYPE_I32, "LabelBinarizer transform sized %lld x %lld dtype %lld",
          (long long)orows, (long long)oc, (long long)od);
    OK(mojolearn_member_free(family, state));
}

/* categories_ / encodings_: one array per column (list attributes read by item; audit lane audit-p3-m-prep): column 0
 * holds the categories 0, 1, 2 (x = i % 3); a continuous target encodes each with one value */
static void p3prep_target_encoder(void) {
    enum { N = 12, D = 1 };
    float x[N * D];
    float y[N];
    for (int i = 0; i < N; i++) {
        x[i] = (float)(i % 3);
        y[i] = (float)(i * 0.5);
    }
    const char *keys[1] = {"target_type"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
    const char *texts[1] = {"continuous"};
    /* numbers is required whenever n > 0 (capi/mojolearn_core.h, mojolearn_estimator_new_named: "its value (kinds[i],
     * numbers[i], ...)"; only texts and tuples may be NULL), even when every value is TEXT */
    double numbers[1] = {0.0};
    int64_t family = -1, state = 0, r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_TARGETENCODER, 1, keys, kinds, numbers, NULL, texts, NULL, &family,
                                     &state));
    OK(mojolearn_member_fit(family, state, x, N, D, MOJOLEARN_DTYPE_F32, y, N, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t items = -1;
    OK(mojolearn_estimator_attribute_items(MOJOLEARN_EST_TARGETENCODER, state, "categories_", &items));
    CHECK(items == D, "TargetEncoder.categories_ has %lld items, not one per column", (long long)items);
    float cats[3] = {-1, -1, -1};
    OK(mojolearn_estimator_attribute_item(MOJOLEARN_EST_TARGETENCODER, state, "categories_", 0, cats,
                                          (int64_t)sizeof cats, MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r * c == 3 && cats[0] == 0.0f && cats[1] == 1.0f && cats[2] == 2.0f,
          "TargetEncoder.categories_[0] is not [0, 1, 2] (%lld values)", (long long)(r * c));
    float encs[3] = {0, 0, 0};
    OK(mojolearn_estimator_attribute_item(MOJOLEARN_EST_TARGETENCODER, state, "encodings_", 0, encs,
                                          (int64_t)sizeof encs, MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r * c == 3, "TargetEncoder.encodings_[0] has %lld values, not one per category", (long long)(r * c));
    OK(mojolearn_member_free(family, state));
}

static void p3prep_scrublet(void) {
    enum { N = 120, G = 40 };
    static float x[N * G];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < G; j++) x[i * G + j] = (float)(((i * 31 + j * 17) % 7) + (i % 2 == 0 && j < 10 ? 5 : 0));
    const char *keys[2] = {"n_prin_comps", "threshold"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT}, ints[2] = {10, 0};
    double nums[2] = {0, 0.25};
    int64_t state = 0;
    int64_t family = p3prep_new(MOJOLEARN_EST_SCRUBLET, 2, keys, kinds, nums, ints, &state);
    int32_t called[N];
    OK(mojolearn_member_fit(family, state, x, N, G, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                            0, MOJOLEARN_OP_PREDICT, called, N, 1, MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL,
                            NULL));
    static float scores[N], again[N];
    int32_t predicted[N];
    int64_t r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_SCRUBLET, state, "doublet_scores_", scores, (int64_t)sizeof scores,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r * c == N, "Scrublet.doublet_scores_ has %lld values, not one per cell", (long long)(r * c));
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_SCRUBLET, state, "predicted_doublets_", predicted,
                                     (int64_t)sizeof predicted, MOJOLEARN_DTYPE_I32, &r, &c, &t));
    CHECK(memcmp(predicted, called, sizeof called) == 0, "Scrublet.fit_predict differs from predicted_doublets_");
    for (int i = 0; i < N; i++) CHECK(called[i] == 0 || called[i] == 1, "Scrublet called %d for cell %d", called[i], i);
    static int32_t parents[2 * N * 2];
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_SCRUBLET, state, "doublet_parents_", parents,
                                     (int64_t)sizeof parents, MOJOLEARN_DTYPE_I32, &r, &c, &t));
    CHECK(r == 2 * N && c == 2, "Scrublet.doublet_parents_ is %lld x %lld, not %d x 2", (long long)r, (long long)c,
          2 * N);
    for (int i = 0; i < 2 * N * 2; i++) CHECK(parents[i] >= 0 && parents[i] < N, "a parent outside the cells");
    OK(mojolearn_member_fit(family, state, x, N, G, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                            0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_SCRUBLET, state, "doublet_scores_", again, (int64_t)sizeof again,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(memcmp(scores, again, sizeof scores) == 0, "two Scrublet fits of one seed score differently");
    OK(mojolearn_member_free(family, state));
    /* the door's words: random_state below 0 */
    const char *rk[1] = {"random_state"};
    int64_t rkind[1] = {MOJOLEARN_VALUE_INT}, rint[1] = {-1};
    double rnum[1] = {0};
    int64_t bad_family = -1, bad_state = 0;
    REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_SCRUBLET, 1, rk, rkind, rnum, rint, NULL, NULL, &bad_family,
                                          &bad_state) == 0
                ? mojolearn_member_fit(bad_family, bad_state, x, N, G, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                       MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                       NULL)
                : 1,
            "a negative random_state");
    CHECK(strstr(last_error(), "random_state must be a non-negative int") != NULL, "random_state words: %s",
          last_error());
    if (bad_state != 0) OK(mojolearn_member_free(bad_family, bad_state));
}

static void smoke_p3prep(void) {
    p3prep_label_encoder();
    p3prep_label_binarizer();
    p3prep_target_encoder();
    p3prep_scrublet();
}

#endif

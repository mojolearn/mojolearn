/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3prep.h: lane M-PREP's C cases (C_LIBRARY_PASS3_SPEC.md 7.1 row M-PREP), included by capi_smoke.c
 * after its helpers (OK / CHECK / REFUSED / last_error). Part "p3prep".
 *
 *   LabelEncoder      bindings/mojolearn/_prep_encode.py:797-800 (the class's own example): fit [10, 30, 20, 10] ->
 *                     classes_ [10, 20, 30]; transform [30, 10] -> [2, 0]; inverse_transform [0, 2] -> [10, 30];
 *                     fit_transform = the codes; an unseen label refused in the door's words
 *                     (bindings/prep_labels_native_door.mojo:123 UNSEEN); TEXT labels: classes_ in code-point order.
 *   LabelBinarizer    _prep_encode.py:893-894: fit [1, 2, 6, 4, 2] -> classes_ [1, 2, 4, 6]; transform [1, 6] ->
 *                     [[1, 0, 0, 0], [0, 0, 0, 1]]; y_type_ 'multiclass'; neg_label -1 / pos_label 2 written as given;
 *                     an unseen label a row of neg_label (_prep_encode.py:859); inverse_transform of the transform gives
 *                     the labels back; neg_label >= pos_label refused (core/schema/prep.json, the door's words).
 *   MultiLabelBinarizer _prep_encode.py:982: fit_transform [[1, 2], [3], [2, 3]] (the RAGGED INPUT: counts [2, 1, 2],
 *                     labels [1, 2, 3, 2, 3]) -> classes_ [1, 2, 3], [[1, 1, 0], [0, 0, 1], [0, 1, 1]]; an unseen label
 *                     ignored; counts that do not add up refused.
 *   TargetEncoder     a property of scikit-learn's TargetEncoder: target_mean_ is the mean of a continuous y; the
 *                     one-call fit then transform equal (two fits: the same output words); target_type_ 'continuous';
 *                     categories_[0] the column's sorted categories (_prep_encode.py:335); 'auto' on int64 labels above
 *                     2^24 decided from the labels as given (the door's `_target_info`: an integer y is classes).
 *   LabelEncoder (audit lane audit-p3-m-prep) the unseen refusal names the labels as Python's str(list) prints them;
 *                     an infinite label is a class and NaN is refused in the ORDER RULE's words
 *                     (bindings/classical_labels_door.mojo:600).
 *   Scrublet          properties (the class's docstring, bindings/mojolearn/_prep_stateless.py:1040-1068): one score,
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

/* a y-only call (TRANSFORM / INVERSE_TRANSFORM) of n values of `dtype` into dst (rows x cols of `dst_dtype`) */
static int64_t p3prep_call_y(int64_t family, int64_t state, int64_t op, const void *y, int64_t n, int64_t dtype,
                             void *dst, int64_t rows, int64_t cols, int64_t dst_dtype) {
    return mojolearn_member_call(family, state, op, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, n, 1, dtype, NULL, 0,
                                 MOJOLEARN_DTYPE_F32, dst, rows, cols, dst_dtype, 0, NULL);
}

static void p3prep_label_encoder(void) {
    int64_t state = 0;
    int64_t family = p3prep_new(MOJOLEARN_EST_LABELENCODER, 0, NULL, NULL, NULL, NULL, &state);
    int64_t y[4] = {10, 30, 20, 10};
    OK(p3prep_fit_y(family, state, y, 4, MOJOLEARN_DTYPE_I64));
    int64_t classes[3] = {0, 0, 0}, r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_LABELENCODER, state, "classes_", classes, (int64_t)sizeof classes,
                                     MOJOLEARN_DTYPE_I64, &r, &c, &t));
    CHECK(r * c == 3 && classes[0] == 10 && classes[1] == 20 && classes[2] == 30,
          "LabelEncoder classes_ are not [10, 20, 30] (%lld x %lld: %lld %lld %lld)", (long long)r, (long long)c,
          (long long)classes[0], (long long)classes[1], (long long)classes[2]);
    /* the two-call protocol: one int32 code per label */
    int64_t orows = -1, oc = -1, od = -1;
    OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_TRANSFORM, 0, 2, 0, 1, &orows, &oc, &od));
    CHECK(orows == 2 && oc == 1 && od == MOJOLEARN_DTYPE_I32, "LabelEncoder transform sized %lld x %lld dtype %lld",
          (long long)orows, (long long)oc, (long long)od);
    int64_t q[2] = {30, 10};
    int32_t codes[2] = {-9, -9};
    OK(p3prep_call_y(family, state, MOJOLEARN_OP_TRANSFORM, q, 2, MOJOLEARN_DTYPE_I64, codes, 2, 1,
                     MOJOLEARN_DTYPE_I32));
    CHECK(codes[0] == 2 && codes[1] == 0, "LabelEncoder.transform([30, 10]) is [%d, %d], not [2, 0]", codes[0],
          codes[1]);
    int64_t unseen[2] = {10, 40};
    REFUSED(p3prep_call_y(family, state, MOJOLEARN_OP_TRANSFORM, unseen, 2, MOJOLEARN_DTYPE_I64, codes, 2, 1,
                          MOJOLEARN_DTYPE_I32),
            "a label LabelEncoder did not see");
    /* the door's words name the first five unseen labels as Python prints them (bindings/prep_labels_native_door.mojo
     * :1365: UNSEEN + ": " + str(first)); audit lane audit-p3-m-prep */
    CHECK(strstr(last_error(), "y contains previously unseen labels: [40]") != NULL, "unseen words: %s", last_error());
    /* inverse_transform [0, 2] -> [10, 30] in the labels' dtype */
    int32_t back[2] = {0, 2};
    int64_t labels[2] = {0, 0};
    OK(p3prep_call_y(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, back, 2, MOJOLEARN_DTYPE_I32, labels, 2, 1,
                     MOJOLEARN_DTYPE_I64));
    CHECK(labels[0] == 10 && labels[1] == 30, "LabelEncoder.inverse_transform([0, 2]) is [%lld, %lld]",
          (long long)labels[0], (long long)labels[1]);
    int32_t outside[1] = {3};
    REFUSED(p3prep_call_y(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, outside, 1, MOJOLEARN_DTYPE_I32, labels, 1,
                          1, MOJOLEARN_DTYPE_I64),
            "a code outside the classes");
    /* fit_transform: the codes of the fit's own labels */
    int32_t fitted[4] = {-9, -9, -9, -9};
    OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, 4, 1, MOJOLEARN_DTYPE_I64, NULL, 0,
                            MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, MOJOLEARN_OP_TRANSFORM, fitted, 4, 1,
                            MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    CHECK(fitted[0] == 0 && fitted[1] == 2 && fitted[2] == 1 && fitted[3] == 0,
          "LabelEncoder.fit_transform is [%d, %d, %d, %d], not [0, 2, 1, 0]", fitted[0], fitted[1], fitted[2],
          fitted[3]);
    /* continuous labels are classes too (np.unique of any y) */
    double real[3] = {0.5, -1.25, 0.5};
    OK(p3prep_fit_y(family, state, real, 3, MOJOLEARN_DTYPE_F64));
    /* an infinite label is a class; NaN is refused in the Python door's words (bindings/classical_labels_door.mojo:600,
     * the ORDER RULE every non-buffer label reaches); audit lane audit-p3-m-prep */
    double wide[3] = {INFINITY, 1.0, -INFINITY};
    OK(p3prep_fit_y(family, state, wide, 3, MOJOLEARN_DTYPE_F64));
    double fq[1] = {2.5};
    int32_t fcode[1] = {-9};
    REFUSED(p3prep_call_y(family, state, MOJOLEARN_OP_TRANSFORM, fq, 1, MOJOLEARN_DTYPE_F64, fcode, 1, 1,
                          MOJOLEARN_DTYPE_I32),
            "a float label LabelEncoder did not see");
    CHECK(strstr(last_error(), "unseen labels: [2.5]") != NULL, "float unseen words: %s", last_error());
    double with_nan[2] = {1.0, NAN};
    REFUSED(p3prep_fit_y(family, state, with_nan, 2, MOJOLEARN_DTYPE_F64), "a NaN label");
    CHECK(strstr(last_error(), "y contains a NaN label; NaN is not a class") != NULL, "NaN words: %s", last_error());
    /* TEXT labels: classes_ in code-point order ("B" < "a" < "b") */
    const char text[] = "b\0a\0B\0a";
    OK(p3prep_fit_y(family, state, text, 4, MOJOLEARN_DTYPE_TEXT));
    char shown[16];
    memset(shown, 0x7f, sizeof shown);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_LABELENCODER, state, "classes_", shown, (int64_t)sizeof shown, -1,
                                     &r, &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_TEXT && c == 6 && memcmp(shown, "B\0a\0b\0", 6) == 0,
          "TEXT LabelEncoder classes_ are not \"B\\0a\\0b\\0\"");
    const char asked[] = "b\0B";
    int32_t tcodes[2] = {-9, -9};
    OK(p3prep_call_y(family, state, MOJOLEARN_OP_TRANSFORM, asked, 2, MOJOLEARN_DTYPE_TEXT, tcodes, 2, 1,
                     MOJOLEARN_DTYPE_I32));
    CHECK(tcodes[0] == 2 && tcodes[1] == 0, "TEXT LabelEncoder.transform([b, B]) is [%d, %d], not [2, 0]", tcodes[0],
          tcodes[1]);
    const char unseen_text[] = "a\0z\0it's";
    REFUSED(p3prep_call_y(family, state, MOJOLEARN_OP_TRANSFORM, unseen_text, 3, MOJOLEARN_DTYPE_TEXT, tcodes, 3, 1,
                          MOJOLEARN_DTYPE_I32),
            "TEXT labels LabelEncoder did not see");
    CHECK(strstr(last_error(), "unseen labels: ['z', \"it's\"]") != NULL, "TEXT unseen words: %s", last_error());
    OK(mojolearn_member_free(family, state));
}

static void p3prep_label_binarizer(void) {
    int64_t state = 0;
    int64_t family = p3prep_new(MOJOLEARN_EST_LABELBINARIZER, 0, NULL, NULL, NULL, NULL, &state);
    int64_t y[5] = {1, 2, 6, 4, 2};
    OK(p3prep_fit_y(family, state, y, 5, MOJOLEARN_DTYPE_I64));
    int64_t orows = -1, oc = -1, od = -1;
    OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_TRANSFORM, 0, 2, 0, 1, &orows, &oc, &od));
    CHECK(orows == 2 && oc == 4 && od == MOJOLEARN_DTYPE_I32, "LabelBinarizer transform sized %lld x %lld dtype %lld",
          (long long)orows, (long long)oc, (long long)od);
    int64_t q[3] = {1, 6, 5};
    int32_t onehot[12];
    OK(p3prep_call_y(family, state, MOJOLEARN_OP_TRANSFORM, q, 3, MOJOLEARN_DTYPE_I64, onehot, 3, 4,
                     MOJOLEARN_DTYPE_I32));
    static const int32_t want[12] = {1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}; /* 5: unseen, a row of neg_label */
    CHECK(memcmp(onehot, want, sizeof want) == 0, "LabelBinarizer.transform([1, 6, 5]) differs from the example");
    char kind[16];
    int64_t r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_LABELBINARIZER, state, "y_type_", kind, (int64_t)sizeof kind, -1, &r,
                                     &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_TEXT && strcmp(kind, "multiclass") == 0, "LabelBinarizer.y_type_ is not 'multiclass'");
    /* inverse_transform of the first two rows: the labels back */
    float rows[8] = {1, 0, 0, 0, 0, 0, 0, 1};
    int64_t back[2] = {0, 0};
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, rows, 2, 4, MOJOLEARN_DTYPE_F32, NULL, 0,
                             0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, back, 2, 1, MOJOLEARN_DTYPE_I64, 0, NULL));
    CHECK(back[0] == 1 && back[1] == 6, "LabelBinarizer.inverse_transform gives [%lld, %lld], not [1, 6]",
          (long long)back[0], (long long)back[1]);
    OK(mojolearn_member_free(family, state));
    /* neg_label -1, pos_label 2, two classes: one column */
    const char *keys[2] = {"neg_label", "pos_label"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ints[2] = {-1, 2};
    double nums[2] = {0, 0};
    family = p3prep_new(MOJOLEARN_EST_LABELBINARIZER, 2, keys, kinds, nums, ints, &state);
    int64_t two[3] = {7, 3, 7};
    int32_t col[3] = {0, 0, 0};
    OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, two, 3, 1, MOJOLEARN_DTYPE_I64, NULL, 0,
                            MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, MOJOLEARN_OP_TRANSFORM, col, 3, 1,
                            MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    CHECK(col[0] == 2 && col[1] == -1 && col[2] == 2, "LabelBinarizer(neg_label=-1, pos_label=2) gives [%d, %d, %d]",
          col[0], col[1], col[2]);
    OK(mojolearn_member_free(family, state));
    int64_t bad[2] = {2, 2};
    int64_t refused_state = 0, refused_family = -1;
    REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_LABELBINARIZER, 2, keys, kinds, nums, bad, NULL, NULL,
                                          &refused_family, &refused_state) == 0
                ? p3prep_fit_y(refused_family, refused_state, two, 3, MOJOLEARN_DTYPE_I64)
                : 1,
            "neg_label not below pos_label");
    CHECK(strstr(last_error(), "neg_label must be an integer below pos_label") != NULL, "neg/pos words: %s",
          last_error());
    if (refused_state != 0) OK(mojolearn_member_free(refused_family, refused_state));
}

static void p3prep_multilabel(void) {
    int64_t state = 0;
    int64_t family = p3prep_new(MOJOLEARN_EST_MULTILABELBINARIZER, 0, NULL, NULL, NULL, NULL, &state);
    /* [[1, 2], [3], [2, 3]]: X the counts, y the labels row after row */
    int64_t counts[3] = {2, 1, 2};
    int64_t labels[5] = {1, 2, 3, 2, 3};
    int32_t ind[9];
    OK(mojolearn_member_fit(family, state, counts, 3, 1, MOJOLEARN_DTYPE_I64, labels, 5, 1, MOJOLEARN_DTYPE_I64, NULL,
                            0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, MOJOLEARN_OP_TRANSFORM, ind, 3, 3,
                            MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    static const int32_t want[9] = {1, 1, 0, 0, 0, 1, 0, 1, 1};
    CHECK(memcmp(ind, want, sizeof want) == 0, "MultiLabelBinarizer.fit_transform differs from the example");
    /* an unseen label is ignored: [[4, 1]] -> [[1, 0, 0]] */
    int64_t c1[1] = {2};
    int64_t l1[2] = {4, 1};
    int32_t one[3] = {9, 9, 9};
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, c1, 1, 1, MOJOLEARN_DTYPE_I64, l1, 2, 1,
                             MOJOLEARN_DTYPE_I64, NULL, 0, MOJOLEARN_DTYPE_F32, one, 1, 3, MOJOLEARN_DTYPE_I32, 0,
                             NULL));
    CHECK(one[0] == 1 && one[1] == 0 && one[2] == 0, "MultiLabelBinarizer ignores no unseen label");
    int64_t wrong[1] = {3};
    REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, wrong, 1, 1, MOJOLEARN_DTYPE_I64, l1, 2, 1,
                                  MOJOLEARN_DTYPE_I64, NULL, 0, MOJOLEARN_DTYPE_F32, one, 1, 3, MOJOLEARN_DTYPE_I32, 0,
                                  NULL),
            "label counts that do not add up to y's labels");
    OK(mojolearn_member_free(family, state));
}

static void p3prep_target_encoder(void) {
    enum { N = 12, D = 1 };
    float x[N * D];
    float y[N];
    double total = 0.0;
    for (int i = 0; i < N; i++) {
        x[i] = (float)(i % 3);
        y[i] = (float)(i * 0.5);
        total += y[i];
    }
    const char *keys[1] = {"target_type"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
    const char *texts[1] = {"continuous"};
    /* numbers is required whenever n > 0 (capi/mojolearn_core.h, mojolearn_estimator_new_named: "its value (kinds[i],
     * numbers[i], ...)"; only texts and tuples may be NULL), even when every value is TEXT */
    double numbers[1] = {0.0};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_TARGETENCODER, 1, keys, kinds, numbers, NULL, texts, NULL, &family,
                                     &state));
    OK(mojolearn_member_fit(family, state, x, N, D, MOJOLEARN_DTYPE_F32, y, N, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    float mean = 0.0f;
    int64_t r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_TARGETENCODER, state, "target_mean_", &mean, (int64_t)sizeof mean,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(fabs(mean - total / N) < 1e-5, "TargetEncoder.target_mean_ %g is not the mean of y %g", mean, total / N);
    char kind[16];
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_TARGETENCODER, state, "target_type_", kind, (int64_t)sizeof kind, -1,
                                     &r, &c, &t));
    CHECK(strcmp(kind, "continuous") == 0, "TargetEncoder.target_type_ is not 'continuous'");
    float first[N], second[N];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, x, N, D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, MOJOLEARN_DTYPE_F32, first, N, D, MOJOLEARN_DTYPE_F32, 0, NULL));
    OK(mojolearn_member_fit(family, state, x, N, D, MOJOLEARN_DTYPE_F32, y, N, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, x, N, D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, MOJOLEARN_DTYPE_F32, second, N, D, MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(memcmp(first, second, sizeof first) == 0, "two TargetEncoder fits transform differently");
    /* fit_transform (the staged cross-fitting folds) writes n x d * T values */
    float crossed[N];
    OK(mojolearn_member_fit(family, state, x, N, D, MOJOLEARN_DTYPE_F32, y, N, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_TRANSFORM, crossed, N, D, MOJOLEARN_DTYPE_F32, 0,
                            NULL, NULL, NULL, NULL, NULL, NULL));
    /* categories_ / encodings_: one array per column (list attributes; audit lane audit-p3-m-prep): column 0 holds
     * the categories 0, 1, 2 (x = i % 3); a continuous target encodes each with one value */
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
    REFUSED(mojolearn_member_fit(family, state, x, N, D, MOJOLEARN_DTYPE_F32, y, N - 1, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                                 MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
            "y of another length");
    CHECK(strstr(last_error(), "X and y have different numbers of rows") != NULL, "rows words: %s", last_error());
    OK(mojolearn_member_free(family, state));
    /* 'auto' decides the target type from y AS GIVEN (the Python door's `_target_info`): int64 labels 2^24 and 2^24 + 1
     * are two classes (a float32 cast would make them one), so the target is binary; classes_ are their values */
    int64_t big[N];
    for (int i = 0; i < N; i++) big[i] = 16777216 + (i % 2);
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_TARGETENCODER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    OK(mojolearn_member_fit(family, state, x, N, D, MOJOLEARN_DTYPE_F32, big, N, 1, MOJOLEARN_DTYPE_I64, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_TARGETENCODER, state, "target_type_", kind, (int64_t)sizeof kind, -1,
                                     &r, &c, &t));
    CHECK(strcmp(kind, "binary") == 0, "TargetEncoder(auto) of two int64 classes above 2^24 is '%s', not 'binary'",
          kind);
    int64_t seen[2] = {0, 0};
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_TARGETENCODER, state, "classes_", seen, (int64_t)sizeof seen,
                                     MOJOLEARN_DTYPE_I64, &r, &c, &t));
    CHECK(r * c == 2 && seen[0] == 16777216 && seen[1] == 16777217, "TargetEncoder(auto).classes_ are not [2^24, "
          "2^24 + 1]");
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
    p3prep_multilabel();
    p3prep_target_encoder();
    p3prep_scrublet();
}

#endif

/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3split.h: the SPLIT family (57) through the C library (lane N-SPLIT, pass 3, 2026-12-06), included
 * by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part "p3split".
 *
 * THE DECIDING TEST (C_LIBRARY_PASS3_SPEC.md 7.1 row N-SPLIT): the folds equal Python's on the oracle fixture
 * checks/oracle_fixtures/model_selection (scikit-learn 1.9.1; each case below names its fixture file and case, the
 * expected rows decoded from its "out" lines: float64 bit patterns of the row numbers, (train, test) per split).
 * Shuffled splits draw from Mojolearn's counter stream, so their rows are not scikit-learn's: the fixtures hold their
 * SIZES (ShuffleSplit.oracle "defaults", "int_both"), checked here with the partition and the same-seed rule.
 *
 * split(X, y, groups) is mojolearn_member_call_named(op TRANSFORM) with the keyword groups (NUMBERS); its folds are a
 * RESULT of four int64 fields train, train_ends, test, test_ends (split s: train[train_ends[s-1] .. train_ends[s]],
 * the same for test). get_n_splits is op SCORE (*value). A ParameterGrid / ParameterSampler is made by name, its grid
 * given through mojolearn_estimator_grid; __len__ is op SCORE, __iter__ op TRANSFORM (RESULT dict, choices),
 * __getitem__ op TRANSFORM with flags query 0 + 1 and the keyword ind.
 */
#ifndef MOJOLEARN_SMOKE_P3SPLIT_H
#define MOJOLEARN_SMOKE_P3SPLIT_H

#include <string.h>

enum { P3S_CAP = 512 };

/* a splitter (or grid) by name from up to 4 named values; *family / *state */
static int64_t p3s_new(const char *name, int n, const char *const *keys, const int64_t *kinds, const double *numbers,
                       const int64_t *integers, const double *const *tuples, int64_t *family, int64_t *state) {
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(name, n, n ? keys : NULL, n ? kinds : NULL, n ? numbers : NULL,
                                         n ? integers : NULL, NULL, tuples, family, state);
}

/* X of n rows (one column; the splitter reads its row count) */
static float p3s_x[P3S_CAP];

/* split(X, y, groups=...) with X of `n` rows (n 0: no X), y (NULL: none) of `y_n` x `y_cols` of `y_dtype`, groups
   (NULL: none) of `n_groups` values; the RESULT handle, or -1 when refused */
static int64_t p3s_split(int64_t family, int64_t state, int64_t n, const void *y, int64_t y_n, int64_t y_cols,
                         int64_t y_dtype, const double *groups, int64_t n_groups) {
    const char *keys[1] = {"groups"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_NUMBERS};
    double numbers[1] = {0.0};
    int64_t integers[1] = {n_groups};
    const double *tuples[1] = {groups};
    int64_t nk = groups ? 1 : 0;
    int64_t result = 0;
    int64_t rc = mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, n ? p3s_x : NULL, n, n ? 1 : 0,
                                             MOJOLEARN_DTYPE_F32, y, y ? y_n : 0, y ? y_cols : 0, y_dtype, NULL, 0,
                                             MOJOLEARN_DTYPE_F32, nk, nk ? keys : NULL, nk ? kinds : NULL,
                                             nk ? numbers : NULL, nk ? integers : NULL, NULL, nk ? tuples : NULL, NULL,
                                             0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL,
                                             &result);
    return rc ? -1 : result;
}

/* get_n_splits(X, y, groups=...) as split above; NAN when refused */
static double p3s_n_splits(int64_t family, int64_t state, int64_t n, const double *groups, int64_t n_groups) {
    const char *keys[1] = {"groups"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_NUMBERS};
    double numbers[1] = {0.0};
    int64_t integers[1] = {n_groups};
    const double *tuples[1] = {groups};
    int64_t nk = groups ? 1 : 0;
    double value = NAN;
    int64_t rc = mojolearn_member_call_named(family, state, MOJOLEARN_OP_SCORE, n ? p3s_x : NULL, n, n ? 1 : 0,
                                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                             MOJOLEARN_DTYPE_F32, nk, nk ? keys : NULL, nk ? kinds : NULL,
                                             nk ? numbers : NULL, nk ? integers : NULL, NULL, nk ? tuples : NULL, NULL,
                                             0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, &value,
                                             NULL);
    return rc ? NAN : value;
}

/* RESULT field `name` (int64) into buf; its element count, -1 when refused */
static int64_t p3s_field(int64_t result, const char *name, int64_t *buf) {
    int64_t rows = -1, cols = -1, dtype = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return -1;
    int64_t count = rows * (cols > 0 ? cols : 1);
    CHECK(dtype == MOJOLEARN_DTYPE_I64, "RESULT field %s has dtype %lld (expected int64)", name, (long long)dtype);
    CHECK(count >= 0 && count <= P3S_CAP, "RESULT field %s has %lld elements", name, (long long)count);
    if (count < 0 || count > P3S_CAP) return -1;
    if (count > 0 && mojolearn_result_get(result, name, buf, count * 8, -1, &rows, &cols, &dtype) != 0) return -1;
    return count;
}

static int p3s_same(const int64_t *got, int64_t n_got, const int64_t *want, int64_t n_want) {
    if (n_got != n_want) return 0;
    for (int64_t i = 0; i < n_want; i++)
        if (got[i] != want[i]) return 0;
    return 1;
}

/* the folds of `result` equal the fixture's (flat rows and ends, as Python's (train, test) pairs end to end); the
   result is freed */
static void p3s_expect(int64_t result, const char *what, const int64_t *train, int64_t n_train, const int64_t *train_ends,
                       const int64_t *test, int64_t n_test, const int64_t *test_ends, int64_t splits) {
    CHECK(result > 0, "%s: split refused: %s", what, last_error());
    if (result <= 0) return;
    int64_t buf[P3S_CAP];
    int64_t got = p3s_field(result, "train", buf);
    CHECK(p3s_same(buf, got, train, n_train), "%s: train rows differ from the fixture's", what);
    got = p3s_field(result, "train_ends", buf);
    CHECK(p3s_same(buf, got, train_ends, splits), "%s: train_ends differ from the fixture's", what);
    got = p3s_field(result, "test", buf);
    CHECK(p3s_same(buf, got, test, n_test), "%s: test rows differ from the fixture's", what);
    got = p3s_field(result, "test_ends", buf);
    CHECK(p3s_same(buf, got, test_ends, splits), "%s: test_ends differ from the fixture's", what);
    OK(mojolearn_result_free(result));
}

/* every split of `result` has `train_size` train and `test_size` test rows, disjoint, in [0, n); its test rows copied
   into `tests` (splits x test_size) for a same-seed comparison; the result is freed */
static void p3s_sizes(int64_t result, const char *what, int64_t n, int64_t splits, int64_t train_size,
                      int64_t test_size, int64_t *tests) {
    CHECK(result > 0, "%s: split refused: %s", what, last_error());
    if (result <= 0) return;
    int64_t train[P3S_CAP], test[P3S_CAP], train_ends[P3S_CAP], test_ends[P3S_CAP];
    int64_t nt = p3s_field(result, "train", train), ne = p3s_field(result, "test", test);
    int64_t s1 = p3s_field(result, "train_ends", train_ends), s2 = p3s_field(result, "test_ends", test_ends);
    CHECK(s1 == splits && s2 == splits && nt == splits * train_size && ne == splits * test_size,
          "%s: %lld / %lld splits of %lld / %lld rows (expected %lld of %lld train, %lld test: the fixture's sizes)",
          what, (long long)s1, (long long)s2, (long long)nt, (long long)ne, (long long)splits, (long long)train_size,
          (long long)test_size);
    if (s1 == splits && s2 == splits && nt == splits * train_size && ne == splits * test_size) {
        for (int64_t s = 0; s < splits; s++) {
            char seen[P3S_CAP];
            memset(seen, 0, sizeof seen);
            int ok = 1;
            for (int64_t i = 0; i < train_size; i++) {
                int64_t r = train[s * train_size + i];
                ok = ok && r >= 0 && r < n && !seen[r];
                if (r >= 0 && r < n) seen[r] = 1;
            }
            for (int64_t i = 0; i < test_size; i++) {
                int64_t r = test[s * test_size + i];
                ok = ok && r >= 0 && r < n && !seen[r];
                if (r >= 0 && r < n) seen[r] = 1;
                if (tests) tests[s * test_size + i] = r;
            }
            CHECK(ok, "%s: split %lld's train and test rows are not disjoint rows of [0, %lld)", what, (long long)s,
                  (long long)n);
        }
    }
    OK(mojolearn_result_free(result));
}

/* KFold: KFold.oracle n10_k3; its constructor's refusals (bindings/msel_split_door.mojo:281-300) */
static void p3s_kfold(void) {
    for (int i = 0; i < P3S_CAP; i++) p3s_x[i] = (float)i;
    const char *k[3] = {"n_splits", "shuffle", "random_state"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT};
    double nn[3] = {3, 0, 0};
    int64_t ii[3] = {3, 0, 0};
    int64_t family = -1, state = 0;
    OK(p3s_new("KFold", 1, k, kk, nn, ii, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_SPLIT, "KFold's family %lld (expected SPLIT 57)", (long long)family);
    static const int64_t train[] = {4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6};
    static const int64_t train_ends[] = {6, 13, 20};
    static const int64_t test[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    static const int64_t test_ends[] = {4, 7, 10};
    p3s_expect(p3s_split(family, state, 10, NULL, 0, 0, 0, NULL, 0), "KFold n10_k3", train, 20, train_ends, test, 10,
               test_ends, 3);
    /* get_n_splits() without X: n_splits */
    CHECK(p3s_n_splits(family, state, 0, NULL, 0) == 3.0, "KFold(3).get_n_splits(): %s", last_error());
    /* split without X: the door's words for the sample count of None (bindings/msel_inputs_unpack.mojo:275) */
    REFUSED(p3s_split(family, state, 0, NULL, 0, 0, 0, NULL, 0) < 0 ? 1 : 0, "KFold.split() without X");
    EXPECT_TEXT("TypeError: model selection requires an ordinary sample container; Python protocols cannot execute");
    /* get_params: the value it was made with */
    int64_t kind = -1, integer = -1;
    OK(mojolearn_estimator_get_param(state, "n_splits", &kind, NULL, &integer, NULL, 0, NULL, NULL));
    CHECK(kind == MOJOLEARN_VALUE_INT && integer == 3, "KFold get_param n_splits: kind %lld value %lld",
          (long long)kind, (long long)integer);
    OK(mojolearn_member_free(family, state));
    /* the constructor's refusals, in the door's words */
    ii[0] = 1;
    nn[0] = 1;
    REFUSED(p3s_new("KFold", 1, k, kk, nn, ii, NULL, &family, &state), "KFold(n_splits=1)");
    EXPECT_TEXT("k-fold cross-validation requires at least one train/test split by setting n_splits=2 or more, got "
                "n_splits=1.");
    ii[0] = 3;
    nn[0] = 3;
    REFUSED(p3s_new("KFold", 3, k, kk, nn, ii, NULL, &family, &state), "KFold(random_state=0) unshuffled");
    EXPECT_TEXT("Setting a random_state has no effect since shuffle is False. You should leave random_state to its "
                "default (None), or set shuffle=True.");
    int64_t kint[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    REFUSED(p3s_new("KFold", 2, k, kint, nn, ii, NULL, &family, &state), "KFold(shuffle=0) an int");
    EXPECT_TEXT("TypeError: shuffle must be True or False");
    /* shuffled with a seed: a partition of the rows, the same for the same seed (Mojolearn's counter stream: the
       rows are not scikit-learn's) */
    nn[1] = 1;
    ii[1] = 1;
    ii[2] = 7;
    nn[2] = 7;
    OK(p3s_new("KFold", 3, k, kk, nn, ii, NULL, &family, &state));
    int64_t first[10], second[10];
    p3s_sizes(p3s_split(family, state, 9, NULL, 0, 0, 0, NULL, 0), "KFold(3, shuffle, 7) of 9", 9, 3, 6, 3, first);
    p3s_sizes(p3s_split(family, state, 9, NULL, 0, 0, 0, NULL, 0), "KFold(3, shuffle, 7) again", 9, 3, 6, 3, second);
    CHECK(memcmp(first, second, 9 * sizeof first[0]) == 0, "KFold(shuffle, random_state=7): two splits differ");
    OK(mojolearn_member_free(family, state));
}

/* StratifiedKFold: StratifiedKFold.oracle string_order_first_seen, small_class_warns (its notice),
   every_class_below_k_refused */
static void p3s_stratified(void) {
    const char *k[1] = {"n_splits"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {3};
    int64_t ii[1] = {3};
    int64_t family = -1, state = 0;
    OK(p3s_new("StratifiedKFold", 1, k, kk, nn, ii, NULL, &family, &state));
    static const int32_t y1[12] = {2, 2, 0, 1, 0, 2, 1, 1, 0, 2, 2, 0};
    static const int64_t train1[] = {4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 7, 8, 10, 11, 0, 1, 2, 3, 4, 5, 6, 9};
    static const int64_t train1_ends[] = {8, 16, 24};
    static const int64_t test1[] = {0, 1, 2, 3, 4, 5, 6, 9, 7, 8, 10, 11};
    static const int64_t test1_ends[] = {4, 8, 12};
    p3s_expect(p3s_split(family, state, 0, y1, 12, 1, MOJOLEARN_DTYPE_I32, NULL, 0), "StratifiedKFold first-seen order",
               train1, 24, train1_ends, test1, 12, test1_ends, 3);
    /* float64 labels: the same codes, the same folds */
    double y1d[12];
    for (int i = 0; i < 12; i++) y1d[i] = (double)y1[i];
    p3s_expect(p3s_split(family, state, 0, y1d, 12, 1, MOJOLEARN_DTYPE_F64, NULL, 0),
               "StratifiedKFold first-seen order, float64 y", train1, 24, train1_ends, test1, 12, test1_ends, 3);
    static const int64_t y2[11] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1};
    static const int64_t train2[] = {3, 4, 5, 6, 7, 8, 10, 0, 1, 2, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 9, 10};
    static const int64_t train2_ends[] = {7, 14, 22};
    static const int64_t test2[] = {0, 1, 2, 9, 3, 4, 5, 10, 6, 7, 8};
    static const int64_t test2_ends[] = {4, 8, 11};
    p3s_expect(p3s_split(family, state, 0, y2, 11, 1, MOJOLEARN_DTYPE_I64, NULL, 0), "StratifiedKFold small class",
               train2, 22, train2_ends, test2, 11, test2_ends, 3);
    /* its UserWarning, as a notice after the call */
    int64_t count = -1;
    OK(mojolearn_estimator_notice(family, state, -1, NULL, 0, NULL, NULL, &count));
    CHECK(count == 1, "StratifiedKFold small class: %lld notices (expected 1)", (long long)count);
    if (count == 1) {
        char text[256];
        int64_t length = 0, category = 0;
        OK(mojolearn_estimator_notice(family, state, 0, text, (int64_t)sizeof text, &length, &category, NULL));
        CHECK(strcmp(text, "The least populated class in y has only 2 members, which is less than n_splits=3.") == 0,
              "StratifiedKFold notice: %s", text);
    }
    static const int32_t y3[4] = {0, 0, 1, 1};
    REFUSED(p3s_split(family, state, 0, y3, 4, 1, MOJOLEARN_DTYPE_I32, NULL, 0) < 0 ? 1 : 0,
            "StratifiedKFold(3) with every class below 3");
    CHECK(strstr(last_error(), "cannot be greater than the number of members in each class") != NULL,
          "StratifiedKFold refusal words: %s", last_error());
    REFUSED(p3s_split(family, state, 0, NULL, 0, 0, 0, NULL, 0) < 0 ? 1 : 0, "StratifiedKFold.split() without y");
    EXPECT_TEXT("The 'y' parameter should not be None.");
    OK(mojolearn_member_free(family, state));
}

/* the group splitters: GroupKFold.oracle string_like_order, k_above_groups_refused; LeaveOneGroupOut.oracle
   unsorted_groups; LeavePGroupsOut.oracle p1_of_3 */
static void p3s_groups(void) {
    const char *k[1] = {"n_splits"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {2};
    int64_t ii[1] = {2};
    int64_t family = -1, state = 0;
    OK(p3s_new("GroupKFold", 1, k, kk, nn, ii, NULL, &family, &state));
    static const double g1[10] = {2, 2, 0, 0, 0, 3, 3, 3, 3, 1};
    static const int64_t train1[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    static const int64_t train1_ends[] = {5, 10};
    static const int64_t test1[] = {5, 6, 7, 8, 9, 0, 1, 2, 3, 4};
    p3s_expect(p3s_split(family, state, 10, NULL, 0, 0, 0, g1, 10), "GroupKFold string_like_order", train1, 10,
               train1_ends, test1, 10, train1_ends, 2);
    REFUSED(p3s_split(family, state, 10, NULL, 0, 0, 0, NULL, 0) < 0 ? 1 : 0, "GroupKFold.split() without groups");
    EXPECT_TEXT("The 'groups' parameter should not be None.");
    OK(mojolearn_member_free(family, state));
    ii[0] = 3;
    nn[0] = 3;
    OK(p3s_new("GroupKFold", 1, k, kk, nn, ii, NULL, &family, &state));
    static const double g2[4] = {0, 0, 1, 1};
    REFUSED(p3s_split(family, state, 4, NULL, 0, 0, 0, g2, 4) < 0 ? 1 : 0, "GroupKFold(3) over two groups");
    CHECK(strstr(last_error(), "Cannot have number of splits n_splits=3 greater than the number of groups") != NULL,
          "GroupKFold refusal words: %s", last_error());
    OK(mojolearn_member_free(family, state));

    OK(p3s_new("LeaveOneGroupOut", 0, NULL, NULL, NULL, NULL, NULL, &family, &state));
    static const double g3[8] = {2, 0, 2, 1, 0, 0, 3, 1};
    static const int64_t train3[] = {0, 2, 3, 6, 7, 0, 1, 2, 4, 5, 6, 1, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 7};
    static const int64_t train3_ends[] = {5, 11, 17, 24};
    static const int64_t test3[] = {1, 4, 5, 3, 7, 0, 2, 6};
    static const int64_t test3_ends[] = {3, 5, 7, 8};
    p3s_expect(p3s_split(family, state, 8, NULL, 0, 0, 0, g3, 8), "LeaveOneGroupOut unsorted_groups", train3, 24,
               train3_ends, test3, 8, test3_ends, 4);
    CHECK(p3s_n_splits(family, state, 0, g3, 8) == 4.0, "LeaveOneGroupOut.get_n_splits: %s", last_error());
    OK(mojolearn_member_free(family, state));

    const char *kg[1] = {"n_groups"};
    ii[0] = 1;
    nn[0] = 1;
    OK(p3s_new("LeavePGroupsOut", 1, kg, kk, nn, ii, NULL, &family, &state));
    static const double g4[4] = {2, 0, 1, 2};
    static const int64_t train4[] = {0, 2, 3, 0, 1, 3, 1, 2};
    static const int64_t train4_ends[] = {3, 6, 8};
    static const int64_t test4[] = {1, 2, 0, 3};
    static const int64_t test4_ends[] = {1, 2, 4};
    p3s_expect(p3s_split(family, state, 4, NULL, 0, 0, 0, g4, 4), "LeavePGroupsOut p1_of_3", train4, 8, train4_ends,
               test4, 4, test4_ends, 3);
    OK(mojolearn_member_free(family, state));
}

/* LeaveOneOut / LeavePOut / TimeSeriesSplit / PredefinedSplit: LeavePOut.oracle n4_p1, n5_p2 (its count),
   p_at_n_refused; TimeSeriesSplit.oracle default, too_many_folds_refused; PredefinedSplit.oracle with_minus_one */
static void p3s_rows(void) {
    int64_t family = -1, state = 0;
    OK(p3s_new("LeaveOneOut", 0, NULL, NULL, NULL, NULL, NULL, &family, &state));
    static const int64_t train1[] = {1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2};
    static const int64_t train1_ends[] = {3, 6, 9, 12};
    static const int64_t test1[] = {0, 1, 2, 3};
    static const int64_t test1_ends[] = {1, 2, 3, 4};
    p3s_expect(p3s_split(family, state, 4, NULL, 0, 0, 0, NULL, 0), "LeaveOneOut of 4", train1, 12, train1_ends, test1,
               4, test1_ends, 4);
    CHECK(p3s_n_splits(family, state, 4, NULL, 0) == 4.0, "LeaveOneOut.get_n_splits(X): %s", last_error());
    CHECK(isnan(p3s_n_splits(family, state, 0, NULL, 0)), "LeaveOneOut.get_n_splits() without X was not refused");
    EXPECT_TEXT("The 'X' parameter should not be None.");
    OK(mojolearn_member_free(family, state));

    const char *kp[1] = {"p"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {1};
    int64_t ii[1] = {1};
    OK(p3s_new("LeavePOut", 1, kp, kk, nn, ii, NULL, &family, &state));
    p3s_expect(p3s_split(family, state, 4, NULL, 0, 0, 0, NULL, 0), "LeavePOut n4_p1", train1, 12, train1_ends, test1,
               4, test1_ends, 4);
    OK(mojolearn_member_free(family, state));
    ii[0] = 2;
    nn[0] = 2;
    OK(p3s_new("LeavePOut", 1, kp, kk, nn, ii, NULL, &family, &state));
    CHECK(p3s_n_splits(family, state, 5, NULL, 0) == 10.0, "LeavePOut(2).get_n_splits of 5 rows: %s", last_error());
    OK(mojolearn_member_free(family, state));
    ii[0] = 3;
    nn[0] = 3;
    OK(p3s_new("LeavePOut", 1, kp, kk, nn, ii, NULL, &family, &state));
    REFUSED(p3s_split(family, state, 3, NULL, 0, 0, 0, NULL, 0) < 0 ? 1 : 0, "LeavePOut(3) of 3 rows");
    EXPECT_TEXT("p=3 must be strictly less than the number of samples=3");
    OK(mojolearn_member_free(family, state));

    const char *kt[1] = {"n_splits"};
    ii[0] = 3;
    nn[0] = 3;
    OK(p3s_new("TimeSeriesSplit", 1, kt, kk, nn, ii, NULL, &family, &state));
    static const int64_t train2[] = {0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};
    static const int64_t train2_ends[] = {4, 10, 18};
    static const int64_t test2[] = {4, 5, 6, 7, 8, 9};
    static const int64_t test2_ends[] = {2, 4, 6};
    p3s_expect(p3s_split(family, state, 10, NULL, 0, 0, 0, NULL, 0), "TimeSeriesSplit default", train2, 18, train2_ends,
               test2, 6, test2_ends, 3);
    OK(mojolearn_member_free(family, state));
    ii[0] = 5;
    nn[0] = 5;
    OK(p3s_new("TimeSeriesSplit", 1, kt, kk, nn, ii, NULL, &family, &state));
    REFUSED(p3s_split(family, state, 3, NULL, 0, 0, 0, NULL, 0) < 0 ? 1 : 0, "TimeSeriesSplit(5) of 3 rows");
    CHECK(strstr(last_error(), "Cannot have number of folds=6 greater than the number of samples=3") != NULL,
          "TimeSeriesSplit refusal words: %s", last_error());
    OK(mojolearn_member_free(family, state));

    static const double folds[9] = {0, 1, -1, 1, 2, 0, -1, 2, 2};
    const char *kf[1] = {"test_fold"};
    int64_t kn[1] = {MOJOLEARN_VALUE_NUMBERS};
    int64_t ni[1] = {9};
    double n0[1] = {0};
    const double *tuples[1] = {folds};
    OK(p3s_new("PredefinedSplit", 1, kf, kn, n0, ni, tuples, &family, &state));
    static const int64_t train3[] = {1, 2, 3, 4, 6, 7, 8, 0, 2, 4, 5, 6, 7, 8, 0, 1, 2, 3, 5, 6};
    static const int64_t train3_ends[] = {7, 14, 20};
    static const int64_t test3[] = {0, 5, 1, 3, 4, 7, 8};
    static const int64_t test3_ends[] = {2, 4, 7};
    p3s_expect(p3s_split(family, state, 0, NULL, 0, 0, 0, NULL, 0), "PredefinedSplit with_minus_one", train3, 20,
               train3_ends, test3, 7, test3_ends, 3);
    CHECK(p3s_n_splits(family, state, 0, NULL, 0) == 3.0, "PredefinedSplit.get_n_splits: %s", last_error());
    OK(mojolearn_member_free(family, state));
}

/* the shuffle family: ShuffleSplit.oracle defaults (100 rows: 90 / 10), int_both (30 rows, test 5, train 10: 10 / 5),
   sum_over_n refused; StratifiedShuffleSplit.oracle defaults; RepeatedKFold's count and refusals */
static void p3s_shuffle(void) {
    const char *k[3] = {"n_splits", "random_state", "test_size"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {3, 0, 0};
    int64_t ii[3] = {3, 0, 0};
    int64_t family = -1, state = 0;
    OK(p3s_new("ShuffleSplit", 2, k, kk, nn, ii, NULL, &family, &state));
    int64_t first[30], second[30];
    p3s_sizes(p3s_split(family, state, 100, NULL, 0, 0, 0, NULL, 0), "ShuffleSplit defaults", 100, 3, 90, 10, first);
    p3s_sizes(p3s_split(family, state, 100, NULL, 0, 0, 0, NULL, 0), "ShuffleSplit defaults again", 100, 3, 90, 10,
              second);
    CHECK(memcmp(first, second, sizeof first) == 0, "ShuffleSplit(random_state=0): two splits differ");
    CHECK(p3s_n_splits(family, state, 0, NULL, 0) == 3.0, "ShuffleSplit(3).get_n_splits(): %s", last_error());
    OK(mojolearn_member_free(family, state));
    const char *k2[3] = {"n_splits", "test_size", "train_size"};
    double n2[3] = {2, 5, 10};
    int64_t i2[3] = {2, 5, 10};
    OK(p3s_new("ShuffleSplit", 3, k2, kk, n2, i2, NULL, &family, &state));
    p3s_sizes(p3s_split(family, state, 30, NULL, 0, 0, 0, NULL, 0), "ShuffleSplit int_both", 30, 2, 10, 5, NULL);
    OK(mojolearn_member_free(family, state));
    n2[1] = 6;
    i2[1] = 6;
    n2[2] = 6;
    i2[2] = 6;
    OK(p3s_new("ShuffleSplit", 3, k2, kk, n2, i2, NULL, &family, &state));
    REFUSED(p3s_split(family, state, 10, NULL, 0, 0, 0, NULL, 0) < 0 ? 1 : 0, "ShuffleSplit sizes summing past n");
    CHECK(strstr(last_error(), "The sum of train_size and test_size = 12") != NULL, "ShuffleSplit refusal words: %s",
          last_error());
    OK(mojolearn_member_free(family, state));

    OK(p3s_new("StratifiedShuffleSplit", 2, k, kk, nn, ii, NULL, &family, &state));
    int32_t y[100];
    for (int i = 0; i < 100; i++) y[i] = i % 2;
    p3s_sizes(p3s_split(family, state, 0, y, 100, 1, MOJOLEARN_DTYPE_I32, NULL, 0), "StratifiedShuffleSplit defaults", 100,
              3, 90, 10, NULL);
    OK(mojolearn_member_free(family, state));

    /* RepeatedKFold: n_repeats checked at construction, n_splits at split (bindings/msel_split_door.mojo:349-351,
       :1113) */
    const char *kr[3] = {"n_splits", "n_repeats", "random_state"};
    int64_t ir[3] = {2, 2, 0};
    double nr[3] = {2, 2, 0};
    OK(p3s_new("RepeatedKFold", 3, kr, kk, nr, ir, NULL, &family, &state));
    CHECK(p3s_n_splits(family, state, 0, NULL, 0) == 4.0, "RepeatedKFold(2, 2).get_n_splits(): %s", last_error());
    p3s_sizes(p3s_split(family, state, 6, NULL, 0, 0, 0, NULL, 0), "RepeatedKFold(2, 2) of 6", 6, 4, 3, 3, NULL);
    OK(mojolearn_member_free(family, state));
    ir[0] = 1;
    nr[0] = 1;
    OK(p3s_new("RepeatedKFold", 3, kr, kk, nr, ir, NULL, &family, &state));
    REFUSED(p3s_split(family, state, 6, NULL, 0, 0, 0, NULL, 0) < 0 ? 1 : 0, "RepeatedKFold(n_splits=1).split");
    EXPECT_TEXT("k-fold cross-validation requires at least one train/test split by setting n_splits=2 or more, got "
                "n_splits=1.");
    OK(mojolearn_member_free(family, state));
    ir[1] = 0;
    nr[1] = 0;
    REFUSED(p3s_new("RepeatedKFold", 2, kr, kk, nr, ir, NULL, &family, &state), "RepeatedKFold(n_repeats=0)");
    EXPECT_TEXT("Number of repetitions must be greater than 0.");
}

/* one grid entry: dict `grid`, key, n INT values */
static void p3s_grid(int64_t state, int64_t grid, const char *key, int n) {
    int64_t kinds[8], ints[8];
    double numbers[8];
    for (int i = 0; i < n; i++) {
        kinds[i] = MOJOLEARN_VALUE_INT;
        ints[i] = i + 1;
        numbers[i] = i + 1;
    }
    OK(mojolearn_estimator_grid(state, grid, key, n, kinds, numbers, ints, NULL, NULL, NULL));
}

/* __iter__ / __getitem__ (query 0, ind): the RESULT handle */
static int64_t p3s_iter(int64_t family, int64_t state, int item, int64_t ind) {
    const char *keys[1] = {"ind"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {(double)ind};
    int64_t integers[1] = {ind};
    int64_t result = 0;
    int64_t rc = mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32,
                                             NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, item ? 1 : 0,
                                             item ? keys : NULL, item ? kinds : NULL, item ? numbers : NULL,
                                             item ? integers : NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL,
                                             0, NULL, NULL, NULL, NULL, item ? 1 : 0, NULL, &result);
    return rc ? -1 : result;
}

/* ParameterGrid: ParameterGrid.oracle two_keys (sorted widths [2, 3]: six candidates, the rightmost sorted key
   fastest), two_keys_index_minus_one, two_keys_index_past_end; ParameterSampler's count, warning and draws */
static void p3s_param_grid(void) {
    int64_t family = -1, state = 0;
    OK(p3s_new("ParameterGrid", 0, NULL, NULL, NULL, NULL, NULL, &family, &state));
    /* entry 0 is "b" (3 values), entry 1 "a" (2 values): sorted, a is the first key */
    p3s_grid(state, 0, "b", 3);
    p3s_grid(state, 0, "a", 2);
    CHECK(p3s_n_splits(family, state, 0, NULL, 0) == 6.0, "len(ParameterGrid): %s", last_error());
    int64_t result = p3s_iter(family, state, 0, 0);
    CHECK(result > 0, "iter(ParameterGrid) refused: %s", last_error());
    if (result > 0) {
        int64_t buf[P3S_CAP];
        static const int64_t dicts[6] = {0, 0, 0, 0, 0, 0};
        static const int64_t choices[12] = {0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1};
        int64_t got = p3s_field(result, "dict", buf);
        CHECK(p3s_same(buf, got, dicts, 6), "ParameterGrid dicts differ from the fixture's");
        got = p3s_field(result, "choices", buf);
        CHECK(p3s_same(buf, got, choices, 12), "ParameterGrid candidates differ from the fixture's two_keys order");
        OK(mojolearn_result_free(result));
    }
    result = p3s_iter(family, state, 1, -1);
    CHECK(result > 0, "ParameterGrid[-1] refused: %s", last_error());
    if (result > 0) {
        int64_t buf[P3S_CAP];
        static const int64_t last[2] = {2, 1};
        int64_t got = p3s_field(result, "choices", buf);
        CHECK(p3s_same(buf, got, last, 2), "ParameterGrid[-1] is not the fixture's last candidate (a=1, b=2)");
        OK(mojolearn_result_free(result));
    }
    REFUSED(p3s_iter(family, state, 1, 6) < 0 ? 1 : 0, "ParameterGrid[6] of six");
    EXPECT_TEXT("IndexError: list index out of range");
    OK(mojolearn_member_free(family, state));

    const char *k[2] = {"n_iter", "random_state"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[2] = {2, 0};
    int64_t ii[2] = {2, 0};
    OK(p3s_new("ParameterSampler", 2, k, kk, nn, ii, NULL, &family, &state));
    p3s_grid(state, 0, "alpha", 4);
    CHECK(p3s_n_splits(family, state, 0, NULL, 0) == 2.0, "len(ParameterSampler(n_iter=2)): %s", last_error());
    int64_t picks[2][2];
    for (int round = 0; round < 2; round++) {
        result = p3s_iter(family, state, 0, 0);
        CHECK(result > 0, "iter(ParameterSampler) refused: %s", last_error());
        if (result <= 0) continue;
        int64_t buf[P3S_CAP];
        int64_t got = p3s_field(result, "choices", buf);
        CHECK(got == 2 && buf[0] != buf[1] && buf[0] >= 0 && buf[0] < 4 && buf[1] >= 0 && buf[1] < 4,
              "ParameterSampler(n_iter=2) did not sample two distinct candidates of four");
        picks[round][0] = buf[0];
        picks[round][1] = buf[1];
        OK(mojolearn_result_free(result));
    }
    CHECK(picks[0][0] == picks[1][0] && picks[0][1] == picks[1][1], "ParameterSampler(random_state=0) draws differ");
    OK(mojolearn_member_free(family, state));
    ii[0] = 10;
    nn[0] = 10;
    OK(p3s_new("ParameterSampler", 2, k, kk, nn, ii, NULL, &family, &state));
    p3s_grid(state, 0, "alpha", 4);
    CHECK(p3s_n_splits(family, state, 0, NULL, 0) == 4.0, "len(ParameterSampler(n_iter=10)) of four: %s", last_error());
    result = p3s_iter(family, state, 0, 0);
    CHECK(result > 0, "iter(ParameterSampler(n_iter=10)) refused: %s", last_error());
    if (result > 0) OK(mojolearn_result_free(result));
    int64_t count = -1;
    OK(mojolearn_estimator_notice(family, state, -1, NULL, 0, NULL, NULL, &count));
    CHECK(count == 1, "ParameterSampler's small-space warning: %lld notices (expected 1)", (long long)count);
    OK(mojolearn_member_free(family, state));
}

/* the resampling methods are SPEC values: made by name, their values kept as given (a test reads them) */
static void p3s_spec_values(void) {
    const char *k[1] = {"n_resamples"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {99};
    int64_t ii[1] = {99};
    int64_t family = -1, state = 0;
    OK(p3s_new("PermutationMethod", 1, k, kk, nn, ii, NULL, &family, &state));
    int64_t kind = -1, integer = -1;
    OK(mojolearn_estimator_get_param(state, "n_resamples", &kind, NULL, &integer, NULL, 0, NULL, NULL));
    CHECK(kind == MOJOLEARN_VALUE_INT && integer == 99, "PermutationMethod n_resamples: kind %lld value %lld",
          (long long)kind, (long long)integer);
    OK(mojolearn_estimator_get_param(state, "rng", &kind, NULL, NULL, NULL, 0, NULL, NULL));
    CHECK(kind == MOJOLEARN_VALUE_NONE, "PermutationMethod rng default: kind %lld (expected None)", (long long)kind);
    OK(mojolearn_member_free(family, state));
    OK(p3s_new("MonteCarloMethod", 0, NULL, NULL, NULL, NULL, NULL, &family, &state));
    OK(mojolearn_estimator_get_param(state, "n_resamples", &kind, NULL, &integer, NULL, 0, NULL, NULL));
    CHECK(kind == MOJOLEARN_VALUE_INT && integer == 9999, "MonteCarloMethod n_resamples default: %lld",
          (long long)integer);
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3split(void) {
    p3s_kfold();
    p3s_stratified();
    p3s_groups();
    p3s_rows();
    p3s_shuffle();
    p3s_param_grid();
    p3s_spec_values();
}

#endif /* MOJOLEARN_SMOKE_P3SPLIT_H */

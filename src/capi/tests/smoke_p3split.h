/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3split.h: the SPLIT family (57) through the C library (lane N-SPLIT, pass 3, 2026-12-06), included
 * by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part "p3split".
 *
 * THE DECIDING TEST (C_LIBRARY_PASS3_SPEC.md 7.1 row N-SPLIT): the folds equal Python's on the oracle fixture
 * checks/oracle_fixtures/model_selection (scikit-learn 1.9.1; each case below names its fixture file and case, the
 * expected rows decoded from its "out" lines: float64 bit patterns of the row numbers, (train, test) per split).
 * Shuffled splits draw from Mojolearn's counter stream, so their rows are not scikit-learn's: the oracle fixtures
 * hold their SIZES (ShuffleSplit.oracle "defaults", "int_both"), checked here with the partition and the same-seed
 * rule; their ROWS' bits are verify tests (the note above smoke_p3split, below).
 *
 * split(X, y, groups) is mojolearn_member_call_named(op TRANSFORM) with the keyword groups (NUMBERS, ARRAY, or TEXT:
 * labels joined by chr(31)); y may be TEXT labels; its folds are a RESULT of four int64 fields train, train_ends,
 * test, test_ends (split s: train[train_ends[s-1] .. train_ends[s]], the same for test). get_n_splits is op SCORE,
 * a RESULT of one int64 field n_splits. A ParameterGrid / ParameterSampler is made by name, its grid
 * given through mojolearn_estimator_grid; __len__ is op SCORE, __iter__ op TRANSFORM (RESULT dict, choices),
 * __getitem__ op TRANSFORM with flags query 0 + 1 and the keyword ind.
 */
#ifndef MOJOLEARN_SMOKE_P3SPLIT_H
#define MOJOLEARN_SMOKE_P3SPLIT_H

#include <stdio.h>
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
static int64_t p3s_split_text(int64_t family, int64_t state, int64_t n, const void *y, int64_t y_n, int64_t y_cols,
                              int64_t y_dtype, const double *groups, int64_t n_groups, const char *text_groups) {
    const char *keys[1] = {"groups"};
    int64_t kinds[1] = {text_groups ? MOJOLEARN_VALUE_TEXT : MOJOLEARN_VALUE_NUMBERS};
    double numbers[1] = {0.0};
    int64_t integers[1] = {n_groups};
    const char *texts[1] = {text_groups};
    const double *tuples[1] = {groups};
    int64_t nk = (groups || text_groups) ? 1 : 0;
    int64_t result = 0;
    int64_t rc = mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, n ? p3s_x : NULL, n, n ? 1 : 0,
                                             MOJOLEARN_DTYPE_F32, y, y ? y_n : 0, y ? y_cols : 0, y_dtype, NULL, 0,
                                             MOJOLEARN_DTYPE_F32, nk, nk ? keys : NULL, nk ? kinds : NULL,
                                             nk ? numbers : NULL, nk ? integers : NULL, text_groups ? texts : NULL,
                                             groups ? tuples : NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL,
                                             NULL, NULL, NULL, 0, NULL, &result);
    return rc ? -1 : result;
}

static int64_t p3s_split(int64_t family, int64_t state, int64_t n, const void *y, int64_t y_n, int64_t y_cols,
                         int64_t y_dtype, const double *groups, int64_t n_groups) {
    return p3s_split_text(family, state, n, y, y_n, y_cols, y_dtype, groups, n_groups, NULL);
}

/* a grid's __len__ (op SCORE, *value); NAN when refused */
static double p3s_len(int64_t family, int64_t state) {
    double value = NAN;
    int64_t rc = mojolearn_member_call_named(family, state, MOJOLEARN_OP_SCORE, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                             0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL,
                                             NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL,
                                             NULL, NULL, NULL, 0, &value, NULL);
    return rc ? NAN : value;
}

/* A grid result contains the chosen values, keyed by parameter name. Iteration
   prefixes each field with its candidate index. The fixture values start at 1. */
static int64_t p3s_grid_value(int64_t result, int index, const char *key) {
    char field[64];
    if (index >= 0) snprintf(field, sizeof field, "%d.%s", index, key);
    else snprintf(field, sizeof field, "%s", key);
    int64_t value = -1, dtype = -1;
    OK(mojolearn_result_get(result, field, &value, sizeof value, MOJOLEARN_DTYPE_I64, NULL, NULL, &dtype));
    CHECK(dtype == MOJOLEARN_DTYPE_I64, "grid field %s has dtype %lld", field, (long long)dtype);
    return value;
}

/* lane thin3-core: every split method answers THE PAIRS FORM (core/schema/split.json "pairs"; core/member_result.mojo
   `member_result_pairs`): fields "<j>.0" (train) and "<j>.1" (test), the public field count twice the splits. Side
   `side` (0 train, 1 test) of every split read back to back into rows, each split's end into ends (the flat form
   the fixtures state); the row count, -1 when refused. *splits the split count */
static int64_t p3s_side(int64_t result, int side, int64_t *rows, int64_t *ends, int64_t *splits) {
    int64_t fields = 0;
    if (mojolearn_result_count(result, &fields) != 0) return -1;
    *splits = fields / 2;
    int64_t at = 0;
    for (int64_t j = 0; j < *splits; j++) {
        char name[48];
        snprintf(name, sizeof name, "%lld.%d", (long long)j, side);
        int64_t r = -1, c = -1, dtype = -1;
        if (mojolearn_result_get(result, name, NULL, 0, -1, &r, &c, &dtype) != 0) return -1;
        int64_t count = r * (c > 0 ? c : 1);
        CHECK(dtype == MOJOLEARN_DTYPE_I64, "RESULT field %s has dtype %lld (expected int64)", name, (long long)dtype);
        if (count < 0 || at + count > P3S_CAP || j >= P3S_CAP) return -1;
        if (count > 0 && mojolearn_result_get(result, name, rows + at, count * 8, -1, &r, &c, &dtype) != 0) return -1;
        at += count;
        ends[j] = at;
    }
    return at;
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
    int64_t buf[P3S_CAP], ends[P3S_CAP], got_splits = 0;
    int64_t got = p3s_side(result, 0, buf, ends, &got_splits);
    CHECK(p3s_same(buf, got, train, n_train), "%s: train rows differ from the fixture's", what);
    CHECK(p3s_same(ends, got_splits, train_ends, splits), "%s: train ends differ from the fixture's", what);
    got = p3s_side(result, 1, buf, ends, &got_splits);
    CHECK(p3s_same(buf, got, test, n_test), "%s: test rows differ from the fixture's", what);
    CHECK(p3s_same(ends, got_splits, test_ends, splits), "%s: test ends differ from the fixture's", what);
    OK(mojolearn_result_free(result));
}

/* every split of `result` has `train_size` train and `test_size` test rows, disjoint, in [0, n); its test rows copied
   into `tests` (splits x test_size) for a same-seed comparison; the result is freed */
static void p3s_sizes(int64_t result, const char *what, int64_t n, int64_t splits, int64_t train_size,
                      int64_t test_size, int64_t *tests) {
    CHECK(result > 0, "%s: split refused: %s", what, last_error());
    if (result <= 0) return;
    int64_t train[P3S_CAP], test[P3S_CAP], train_ends[P3S_CAP], test_ends[P3S_CAP];
    int64_t s1 = 0, s2 = 0;
    int64_t nt = p3s_side(result, 0, train, train_ends, &s1), ne = p3s_side(result, 1, test, test_ends, &s2);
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
    /* (get_n_splits() without X, split() without X refused, and the constructor's refusals: member cases
       csmoke_c.p3split_kfold*; the folds here are the pairs form's fields, which a case cannot name yet) */
    /* get_params: the value it was made with */
    int64_t kind = -1, integer = -1;
    OK(mojolearn_estimator_get_param(state, "n_splits", &kind, NULL, &integer, NULL, 0, NULL, NULL));
    CHECK(kind == MOJOLEARN_VALUE_INT && integer == 3, "KFold get_param n_splits: kind %lld value %lld",
          (long long)kind, (long long)integer);
    OK(mojolearn_member_free(family, state));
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
    /* TEXT labels (lane AUDIT-N-SPLIT; the fixture's case is string labels): 0 -> "a", 1 -> "b", 2 -> "c" keeps
       np.unique's order, so the folds are the fixture's (needs SHARED NEED W1-1: a TEXT y for a SPLIT TRANSFORM) */
    static const char y1t[] = "c\0c\0a\0b\0a\0c\0b\0b\0a\0c\0c\0a";
    p3s_expect(p3s_split(family, state, 0, y1t, 12, 1, MOJOLEARN_DTYPE_TEXT, NULL, 0),
               "StratifiedKFold first-seen order, TEXT y", train1, 24, train1_ends, test1, 12, test1_ends, 3);
    /* float64 labels that are one value in float32 stay two classes (Python's float64 np.unique; SHARED NEED R1-5:
       the core does not narrow a SPLIT y to float32): 1.0 and 1.0 + 2**-30 are two classes of 3 rows each, so each
       of the 3 test folds holds one row of each (merged in float32 into one class of 6, a fold holds rows 0, 1) */
    double yd2[6] = {1.0, 1.0, 1.0, 1.0 + 9.313225746154785e-10, 1.0 + 9.313225746154785e-10,
                     1.0 + 9.313225746154785e-10};
    int64_t r2 = p3s_split(family, state, 0, yd2, 6, 1, MOJOLEARN_DTYPE_F64, NULL, 0);
    CHECK(r2 > 0, "StratifiedKFold over two float64 classes equal in float32: %s", last_error());
    if (r2 > 0) {
        int64_t buf[P3S_CAP], ends[P3S_CAP], splits = 0;
        /* each test fold holds one row of each class: rows {0,1,2} and {3,4,5} meet in every fold */
        int64_t got = p3s_side(r2, 1, buf, ends, &splits);
        CHECK(got == 6, "StratifiedKFold over two float64 classes: %lld test rows", (long long)got);
        if (got == 6)
            for (int s = 0; s < 3; s++)
                CHECK((buf[2 * s] < 3) != (buf[2 * s + 1] < 3), "fold %d does not hold one row of each class", s);
        OK(mojolearn_result_free(r2));
    }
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
    /* (every class below 3 and split() without y refused: member case csmoke_c.p3split_stratified_refusals) */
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
    /* (split() without groups refused: member case csmoke_c.p3split_groups_group_kfold_without_groups) */
    /* TEXT groups (lane AUDIT-N-SPLIT; the fixture's case is string-like groups): 0 -> "a" .. 3 -> "d" keeps the
       sorted order, so the folds are the fixture's (needs SHARED NEED R1-6: a TEXT groups value packed) */
    p3s_expect(p3s_split_text(family, state, 10, NULL, 0, 0, 0, NULL, 0, "c\x1f" "c\x1f" "a\x1f" "a\x1f" "a\x1f" "d\x1f"
                              "d\x1f" "d\x1f" "d\x1f" "b"),
               "GroupKFold string_like_order, TEXT groups", train1, 10, train1_ends, test1, 10, train1_ends, 2);
    OK(mojolearn_member_free(family, state));
    /* (GroupKFold(3) over two groups refused: member case csmoke_c.p3split_groups_group_kfold_3_of_2) */

    OK(p3s_new("LeaveOneGroupOut", 0, NULL, NULL, NULL, NULL, NULL, &family, &state));
    static const double g3[8] = {2, 0, 2, 1, 0, 0, 3, 1};
    static const int64_t train3[] = {0, 2, 3, 6, 7, 0, 1, 2, 4, 5, 6, 1, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 7};
    static const int64_t train3_ends[] = {5, 11, 17, 24};
    static const int64_t test3[] = {1, 4, 5, 3, 7, 0, 2, 6};
    static const int64_t test3_ends[] = {3, 5, 7, 8};
    p3s_expect(p3s_split(family, state, 8, NULL, 0, 0, 0, g3, 8), "LeaveOneGroupOut unsorted_groups", train3, 24,
               train3_ends, test3, 8, test3_ends, 4);
    /* TEXT groups: 0 -> "a" .. 3 -> "d", the same folds (lane AUDIT-N-SPLIT; SHARED NEED R1-6). (get_n_splits of the
       numbers and of the TEXT groups, and one TEXT group refused: member case
       csmoke_c.p3split_groups_leave_one_group_out) */
    static const char g3t[] = "c\x1f" "a\x1f" "c\x1f" "b\x1f" "a\x1f" "a\x1f" "d\x1f" "b";
    p3s_expect(p3s_split_text(family, state, 8, NULL, 0, 0, 0, NULL, 0, g3t), "LeaveOneGroupOut TEXT groups", train3,
               24, train3_ends, test3, 8, test3_ends, 4);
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
    /* (get_n_splits(X) 4 and without X refused: member case csmoke_c.p3split_rows_leave_one_out) */
    OK(mojolearn_member_free(family, state));

    const char *kp[1] = {"p"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {1};
    int64_t ii[1] = {1};
    OK(p3s_new("LeavePOut", 1, kp, kk, nn, ii, NULL, &family, &state));
    p3s_expect(p3s_split(family, state, 4, NULL, 0, 0, 0, NULL, 0), "LeavePOut n4_p1", train1, 12, train1_ends, test1,
               4, test1_ends, 4);
    OK(mojolearn_member_free(family, state));
    /* (LeavePOut(2).get_n_splits of 5 rows and LeavePOut(3) of 3 rows refused: member cases
       csmoke_c.p3split_rows_leave_p_out_*) */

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
    /* (TimeSeriesSplit(5) of 3 rows refused: member case csmoke_c.p3split_rows_time_series_5_of_3) */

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
    /* (get_n_splits 3: member case csmoke_c.p3split_rows_predefined) */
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
    /* (get_n_splits 3: member case csmoke_c.p3split_shuffle_split_n_splits) */
    OK(mojolearn_member_free(family, state));
    const char *k2[3] = {"n_splits", "test_size", "train_size"};
    double n2[3] = {2, 5, 10};
    int64_t i2[3] = {2, 5, 10};
    OK(p3s_new("ShuffleSplit", 3, k2, kk, n2, i2, NULL, &family, &state));
    p3s_sizes(p3s_split(family, state, 30, NULL, 0, 0, 0, NULL, 0), "ShuffleSplit int_both", 30, 2, 10, 5, NULL);
    OK(mojolearn_member_free(family, state));
    /* (sizes summing past n refused: member case csmoke_c.p3split_shuffle_split_sum_over_n) */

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
    p3s_sizes(p3s_split(family, state, 6, NULL, 0, 0, 0, NULL, 0), "RepeatedKFold(2, 2) of 6", 6, 4, 3, 3, NULL);
    OK(mojolearn_member_free(family, state));
    /* (get_n_splits 4, n_splits=1 refused at split, n_repeats=0 at construction: member cases
       csmoke_c.p3split_shuffle_repeated_kfold_*) */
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
    CHECK(p3s_len(family, state) == 6.0, "len(ParameterGrid): %s", last_error());
    int64_t result = p3s_iter(family, state, 0, 0);
    CHECK(result > 0, "iter(ParameterGrid) refused: %s", last_error());
    if (result > 0) {
        for (int i = 0; i < 6; i++) {
            CHECK(p3s_grid_value(result, i, "a") == 1 + i / 3 && p3s_grid_value(result, i, "b") == 1 + i % 3,
                  "ParameterGrid candidate %d differs from the fixture's two_keys order", i);
        }
        OK(mojolearn_result_free(result));
    }
    result = p3s_iter(family, state, 1, -1);
    CHECK(result > 0, "ParameterGrid[-1] refused: %s", last_error());
    if (result > 0) {
        CHECK(p3s_grid_value(result, -1, "a") == 2 && p3s_grid_value(result, -1, "b") == 3,
              "ParameterGrid[-1] is not the fixture's last candidate (a=2, b=3)");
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
    CHECK(p3s_len(family, state) == 2.0, "len(ParameterSampler(n_iter=2)): %s", last_error());
    int64_t picks[2][2] = {{0}};
    for (int round = 0; round < 2; round++) {
        result = p3s_iter(family, state, 0, 0);
        CHECK(result > 0, "iter(ParameterSampler) refused: %s", last_error());
        if (result <= 0) continue;
        for (int i = 0; i < 2; i++) picks[round][i] = p3s_grid_value(result, i, "alpha");
        CHECK(picks[round][0] != picks[round][1] && picks[round][0] >= 1 && picks[round][0] <= 4 &&
              picks[round][1] >= 1 && picks[round][1] <= 4,
              "ParameterSampler(n_iter=2) did not sample two distinct candidates of four");
        OK(mojolearn_result_free(result));
    }
    CHECK(picks[0][0] == picks[1][0] && picks[0][1] == picks[1][1], "ParameterSampler(random_state=0) draws differ");
    OK(mojolearn_member_free(family, state));
    ii[0] = 10;
    nn[0] = 10;
    OK(p3s_new("ParameterSampler", 2, k, kk, nn, ii, NULL, &family, &state));
    p3s_grid(state, 0, "alpha", 4);
    CHECK(p3s_len(family, state) == 4.0, "len(ParameterSampler(n_iter=10)) of four: %s", last_error());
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

/* (lane AUDIT-N-SPLIT's p3s_stored_values: p='a', p=None, p=2.0's get_n_splits, p=4.0 of 4 rows, C(70, 35) past
   2**63 - 1, LeavePGroupsOut's n_groups 3.0 / 1.5 / '1' and RepeatedKFold(n_repeats=True) are member cases
   csmoke_c.p3split_stored_values_* (lane csmoke2-c); the pairs form's split count of LeavePOut(p=2.0) and C(66, 33)
   exactly are cases2_p3split_leave_p_out_* (lane cases2). p3s_new_one and p3s_stored_values deleted (C at
   7346f9a9e9).) */

/* THE SEEDED FOLDS CHECKED BY THEIR DEFINITION (audit w425a, 2026-12-16): the rows of a shuffled splitter are checked
   against what the splitter promises, never against a stored copy: every split's train and test are disjoint rows of
   [0, n) (`cover`: together all n rows); the tests of each run of `per` splits (one repeat of a K-fold) are disjoint and
   together all n rows; with `y` (codes 0 .. classes - 1, classes <= 8) every test holds `share[c]` rows of class c;
   with `groups`, no group has rows on both sides of a split and every test holds `groups_per_test` groups (0: any).
   `splits` the expected count. The result is freed. */
static void p3s_folds(int64_t result, const char *what, int64_t n, int64_t splits, int64_t per, int cover,
                      const int32_t *y, int classes, const int64_t *share, const double *groups,
                      int64_t groups_per_test) {
    CHECK(result > 0, "%s: split refused: %s", what, last_error());
    if (result <= 0) return;
    int64_t train[P3S_CAP], test[P3S_CAP], train_ends[P3S_CAP], test_ends[P3S_CAP];
    int64_t s1 = 0, s2 = 0;
    int64_t nt = p3s_side(result, 0, train, train_ends, &s1), ne = p3s_side(result, 1, test, test_ends, &s2);
    OK(mojolearn_result_free(result));
    CHECK(nt >= 0 && ne >= 0 && s1 == splits && s2 == splits, "%s: %lld / %lld splits read (expected %lld)", what,
          (long long)s1, (long long)s2, (long long)splits);
    if (nt < 0 || ne < 0 || s1 != splits || s2 != splits || n > P3S_CAP || classes > 8) return;
    char tested[P3S_CAP];
    memset(tested, 0, sizeof tested);
    for (int64_t s = 0; s < splits; s++) {
        char side[P3S_CAP]; /* 0 neither, 1 train, 2 test */
        memset(side, 0, sizeof side);
        int64_t count[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int ok = 1, retested = 0;
        for (int64_t i = s ? train_ends[s - 1] : 0; i < train_ends[s]; i++) {
            int64_t r = train[i];
            ok = ok && r >= 0 && r < n && !side[r];
            if (r >= 0 && r < n) side[r] = 1;
        }
        int64_t test_rows = 0;
        for (int64_t i = s ? test_ends[s - 1] : 0; i < test_ends[s]; i++) {
            int64_t r = test[i];
            ok = ok && r >= 0 && r < n && !side[r];
            if (r < 0 || r >= n) continue;
            side[r] = 2;
            test_rows++;
            if (per > 0 && tested[r]) retested = 1;
            tested[r] = 1;
            if (y && y[r] >= 0 && y[r] < classes) count[y[r]]++;
        }
        if (cover)
            for (int64_t r = 0; r < n; r++) ok = ok && side[r] != 0;
        CHECK(ok, "%s: split %lld's train and test are not disjoint rows of [0, %lld)%s", what, (long long)s,
              (long long)n, cover ? " that together are every row" : "");
        CHECK(!retested, "%s: split %lld tests a row an earlier split of its repeat tested", what, (long long)s);
        if (share)
            for (int c = 0; c < classes; c++)
                CHECK(count[c] == share[c], "%s: split %lld's test holds %lld rows of class %d (expected %lld)", what,
                      (long long)s, (long long)count[c], c, (long long)share[c]);
        if (groups) {
            int intact = 1;
            int64_t distinct = 0;
            for (int64_t r = 0; r < n; r++) {
                for (int64_t q = r + 1; q < n; q++)
                    if (groups[q] == groups[r] && side[q] && side[r] && side[q] != side[r]) intact = 0;
                if (side[r] == 2) {
                    int first = 1;
                    for (int64_t q = 0; q < r; q++)
                        if (side[q] == 2 && groups[q] == groups[r]) first = 0;
                    distinct += first;
                }
            }
            CHECK(intact, "%s: split %lld puts rows of one group on both sides", what, (long long)s);
            CHECK(groups_per_test == 0 || distinct == groups_per_test,
                  "%s: split %lld's test holds %lld groups (expected %lld)", what, (long long)s, (long long)distinct,
                  (long long)groups_per_test);
        }
        CHECK(test_rows > 0, "%s: split %lld has an empty test", what, (long long)s);
        if (per > 0 && s % per == per - 1) {
            int all = 1;
            for (int64_t r = 0; r < n; r++) all = all && tested[r];
            CHECK(all, "%s: the tests of splits %lld .. %lld are not every row", what, (long long)(s - per + 1),
                  (long long)s);
            memset(tested, 0, sizeof tested);
        }
    }
}

/* the seeded splitters whose rows the deleted stored-rows comparison held (below), each checked by its definition
   here (their bits on every column are the verify tests named below); the seeded ParameterSampler's draws are checked
   in p3s_param_grid (two distinct candidates of four, the same for the same seed), KFold(shuffle) in p3s_kfold and
   ShuffleSplit, StratifiedShuffleSplit's sizes and RepeatedKFold in p3s_shuffle */
static void p3s_seeded_folds(void) {
    const char *kf[3] = {"n_splits", "shuffle", "random_state"};
    int64_t kfk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT};
    int64_t family = -1, state = 0;
    /* StratifiedKFold(3, shuffle=True, random_state=3) on the class_y fixture (verify test .stratified_shuffle): six
       rows of each class, so every test holds two of each */
    static const int32_t y12[12] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1};
    static const int64_t two_each[2] = {2, 2};
    double n3[3] = {3, 1, 3};
    int64_t i3[3] = {3, 1, 3};
    OK(p3s_new("StratifiedKFold", 3, kf, kfk, n3, i3, NULL, &family, &state));
    p3s_folds(p3s_split(family, state, 12, y12, 12, 1, MOJOLEARN_DTYPE_I32, NULL, 0),
              "StratifiedKFold(3, shuffle, 3) of six and six", 12, 3, 3, 1, y12, 2, two_each, NULL, 0);
    OK(mojolearn_member_free(family, state));
    /* GroupKFold(3, shuffle=True, random_state=5), groups 0 0 1 1 .. 5 5 (verify test .group_shuffle): the six groups
       dealt two to a test, never split */
    static const double g12[12] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5};
    double n5[3] = {3, 1, 5};
    int64_t i5[3] = {3, 1, 5};
    OK(p3s_new("GroupKFold", 3, kf, kfk, n5, i5, NULL, &family, &state));
    p3s_folds(p3s_split(family, state, 12, NULL, 0, 0, 0, g12, 12), "GroupKFold(3, shuffle, 5) of six pairs", 12, 3, 3,
              1, NULL, 0, NULL, g12, 2);
    OK(mojolearn_member_free(family, state));
    /* StratifiedGroupKFold(2, shuffle=True, random_state=1), each group one row of each class: groups never split */
    static const int32_t y_sg[10] = {0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
    static const double g_sg[10] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
    double n1[3] = {2, 1, 1};
    int64_t i1[3] = {2, 1, 1};
    OK(p3s_new("StratifiedGroupKFold", 3, kf, kfk, n1, i1, NULL, &family, &state));
    p3s_folds(p3s_split(family, state, 10, y_sg, 10, 1, MOJOLEARN_DTYPE_I32, g_sg, 10),
              "StratifiedGroupKFold(2, shuffle, 1) of five pairs", 10, 2, 2, 1, NULL, 0, NULL, g_sg, 0);
    OK(mojolearn_member_free(family, state));
    /* GroupShuffleSplit(2, test_size=0.5, random_state=2) over four groups: two groups tested, the rest trained */
    static const double g10[10] = {2, 2, 0, 0, 0, 3, 3, 3, 3, 1};
    const char *kg[3] = {"n_splits", "test_size", "random_state"};
    int64_t kgk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT};
    double g2[3] = {2, 0.5, 2};
    int64_t gi2[3] = {2, 0, 2};
    OK(p3s_new("GroupShuffleSplit", 3, kg, kgk, g2, gi2, NULL, &family, &state));
    p3s_folds(p3s_split(family, state, 10, NULL, 0, 0, 0, g10, 10), "GroupShuffleSplit(2, 0.5, 2) of four groups", 10, 2,
              0, 1, NULL, 0, NULL, g10, 2);
    OK(mojolearn_member_free(family, state));
    /* RepeatedStratifiedKFold(2, 2, random_state=4), four rows of each class: each repeat's two tests are every row,
       two of each class */
    static const int32_t y8[8] = {0, 0, 0, 1, 1, 1, 0, 1};
    const char *kr[3] = {"n_splits", "n_repeats", "random_state"};
    int64_t kint[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double r4[3] = {2, 2, 4};
    int64_t ri4[3] = {2, 2, 4};
    OK(p3s_new("RepeatedStratifiedKFold", 3, kr, kint, r4, ri4, NULL, &family, &state));
    p3s_folds(p3s_split(family, state, 8, y8, 8, 1, MOJOLEARN_DTYPE_I32, NULL, 0),
              "RepeatedStratifiedKFold(2, 2, 4) of four and four", 8, 4, 2, 1, y8, 2, two_each, NULL, 0);
    OK(mojolearn_member_free(family, state));
    /* StratifiedShuffleSplit(3, random_state=0) of 100 alternating rows: every test of ten holds five of each */
    int32_t y100[100];
    for (int i = 0; i < 100; i++) y100[i] = i % 2;
    static const int64_t five_each[2] = {5, 5};
    const char *ks[2] = {"n_splits", "random_state"};
    double s0[2] = {3, 0};
    int64_t si0[2] = {3, 0};
    OK(p3s_new("StratifiedShuffleSplit", 2, ks, kint, s0, si0, NULL, &family, &state));
    p3s_folds(p3s_split(family, state, 100, y100, 100, 1, MOJOLEARN_DTYPE_I32, NULL, 0),
              "StratifiedShuffleSplit(3, 0) of 50 and 50", 100, 3, 0, 1, y100, 2, five_each, NULL, 0);
    OK(mojolearn_member_free(family, state));
}

/* (2026-12-16) THE SHUFFLED SPLITTERS' STORED ROWS (lane AUDIT-N-SPLIT's p3s_stored_rows) are deleted: they compared
   the C library's rows with the old Python package's for the same random_state, through a header whose generator
   (tools/fixtures/gen_split_rows.py) needed that package and went with it (4deadb5338), so the comparison only ever
   printed a skip; and a comparison with another package's bits is not a check this version can make. What checks those
   rows now: their values by the splitters' definitions here (p3s_kfold, p3s_shuffle and p3s_param_grid: sizes,
   partition, the same rows from the same seed; p3s_seeded_folds: every test a partition of the rows, the class shares,
   the groups never split, for the stored cases StratifiedKFold, GroupKFold, StratifiedGroupKFold, GroupShuffleSplit,
   RepeatedStratifiedKFold and StratifiedShuffleSplit), and the verify tests that hold the
   rows' bits on every column: identity.x-metrics-splitters (KFold), .stratified_group, .stratified_shuffle
   (StratifiedKFold), .group_shuffle (GroupKFold), .sampler_seeded (ParameterSampler) in
   core/schema/verify_lanes.d/G5.json, and the seeded default lanes of ShuffleSplit, GroupShuffleSplit,
   StratifiedShuffleSplit, RepeatedKFold and RepeatedStratifiedKFold (core/schema/split.json conformance_verify). */

static void smoke_p3split(void) {
    p3s_kfold();
    p3s_stratified();
    p3s_groups();
    p3s_rows();
    p3s_shuffle();
    p3s_seeded_folds();
    p3s_param_grid();
    p3s_spec_values();
}

#endif /* MOJOLEARN_SMOKE_P3SPLIT_H */

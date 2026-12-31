/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_index_base.h: lane coverage (2026-12-08) THROUGH C: THE INDEX BASE (ABI 15, lane wiring-core,
 * `mojolearn_estimator_index_base`). Included by capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, REFUSED,
 * last_error) and called as `smoke_index_base();` from main. The base is applied only in the C library
 * (capi/mojolearn_core_capi.mojo `_add_base`, called by `mojolearn_estimator_attribute` for an attribute the schema
 * marks "positions"), so no native check reaches it: this part is its test.
 *
 * The fixture is the conformance one (12 rows x 3: two groups of six around 0 and 10). Two OPTICS(min_samples=3)
 * states fit the same fixture (the same values in both: OPTICS has no seed); state B is set to base 1. Its
 * "positions" attributes (core/schema/xcluster.json OPTICS ordering_ and predecessor_, I32 [n]) are read from both,
 * as stored (I32) and converted to I64 (dst_dtype), and every element of B must be A's plus one, except the core's
 * "none" word -1 (predecessor_ of the first row of the ordering), which is -1 in every base (DECIDED 4, 2026-12-09). A non-positions attribute (labels_) is the
 * same in both. Base 0 restores the core's values; a base other than 0 or 1 is refused.
 * Fault arm: capi/sabotage/c_index_base_not_applied.patch (the I32 and I64 branches of `_add_base` add 0) fails
 * every "B is A plus one" check here.
 * The function side (lane verify-forms): resample.resample_indices' "positions" output read at base 0 and with the
 * reserved "__index_base__" 1 (`ib_function_side`); the same fault arm fails it (its RESULT field is I32).
 */
#ifndef MOJOLEARN_SMOKE_INDEX_BASE_H
#define MOJOLEARN_SMOKE_INDEX_BASE_H

#define IB_ROWS MOJOLEARN_CONFORMANCE_ROWS
#define IB_COLS MOJOLEARN_CONFORMANCE_COLS

/* OPTICS(min_samples=3) made by name and fitted on the fixture; 0 in *state when refused (the refusal counted) */
static void ib_optics(const float *fx, int64_t *family, int64_t *state) {
    const char *keys[1] = {"min_samples"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {0.0};
    int64_t integers[1] = {3};
    const char *texts[1] = {NULL};
    const double *tuples[1] = {NULL};
    *family = -1;
    *state = 0;
    OK(mojolearn_estimator_new_named("OPTICS", 1, keys, kinds, numbers, integers, texts, tuples, family, state));
    if (*state == 0) return;
    int64_t rc = mojolearn_member_fit(*family, *state, fx, IB_ROWS, IB_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                                      0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                      NULL);
    CHECK(rc == 0, "OPTICS fit refused: %s", last_error());
    if (rc != 0) {
        OK(mojolearn_member_free(*family, *state));
        *state = 0;
    }
}

/* an [n] attribute read into int64 words: as stored (dst_dtype -1, I32 expected) or converted to I64; 0 when read */
static int ib_read(int64_t state, const char *name, int as_i64, int64_t *values) {
    int32_t narrow[IB_ROWS];
    int64_t r = 0, c = 0, t = -1;
    int64_t rc = as_i64 ? mojolearn_estimator_attribute("OPTICS", state, name, values, (int64_t)(IB_ROWS * sizeof(int64_t)),
                                                        MOJOLEARN_DTYPE_I64, &r, &c, &t)
                        : mojolearn_estimator_attribute("OPTICS", state, name, narrow, (int64_t)sizeof narrow, -1, &r,
                                                        &c, &t);
    CHECK(rc == 0, "OPTICS.%s (%s) refused: %s", name, as_i64 ? "I64" : "as stored", last_error());
    if (rc != 0) return 1;
    CHECK(r * (c > 0 ? c : 1) == IB_ROWS, "OPTICS.%s holds %lld x %lld values, not %d", name, (long long)r,
          (long long)c, IB_ROWS);
    CHECK(t == MOJOLEARN_DTYPE_I32, "OPTICS.%s is stored as dtype %lld, not I32", name, (long long)t);
    if (r * (c > 0 ? c : 1) != IB_ROWS) return 1;
    if (!as_i64)
        for (int i = 0; i < IB_ROWS; i++) values[i] = (int64_t)narrow[i];
    return 0;
}

/* B's read of a positions attribute is A's plus one, element by element; A's -1 "none" stays -1 in B (Andrew,
 * 2026-12-09, wave6_common DECIDED 4: "no position" is answered by the core as -1 in every language and every index
 * base, never a valid index in either base; lane fix-hand: this check still wanted the old 0, which the core no longer
 * answers) */
static void ib_plus_one(int64_t sa, int64_t sb, const char *name, int as_i64) {
    int64_t a[IB_ROWS], b[IB_ROWS];
    if (ib_read(sa, name, as_i64, a) || ib_read(sb, name, as_i64, b)) return;
    int none = 0, bad = 0;
    for (int i = 0; i < IB_ROWS; i++) {
        none += a[i] == -1;
        CHECK(a[i] >= -1 && a[i] < IB_ROWS, "OPTICS.%s[%d] = %lld at base 0 is no row position", name, i,
              (long long)a[i]);
        int64_t want = a[i] == -1 ? -1 : a[i] + 1;
        if (b[i] != want) {
            if (bad++ < 3)
                CHECK(0, "OPTICS.%s (%s) at base 1: [%d] is %lld, base 0 gave %lld (want %lld)", name,
                      as_i64 ? "I64" : "as stored", i, (long long)b[i], (long long)a[i], (long long)want);
        }
    }
    CHECK(bad == 0, "OPTICS.%s (%s): %d of %d positions not moved to base 1", name, as_i64 ? "I64" : "as stored", bad,
          IB_ROWS);
    printf("capi_smoke: index_base OPTICS.%s (%s): %d positions plus one at base 1 (%d none kept -1)\n", name,
           as_i64 ? "I64" : "as stored", IB_ROWS - bad, none);
}

/* lane verify-forms (2026-12-08): THE FUNCTION SIDE of the index base (capi `_take_index_base`, `_function_add_base`):
 * resample.resample_indices(n=IB_ROWS, replace=False, random_state=0) is a permutation of the rows; its output
 * "indices" is marked "positions" (core/schema/functions/resample.json, FunctionOutputSpec.positions). Called without
 * a base and with the reserved "__index_base__" 1, read from the RESULT by name (no dst: the RESULT path of
 * `_function_add_base`) as I64. Modelled on smoke_recipe.h `recipe_verify` (a function found by name, called with no
 * dst, its RESULT read by name). Returns 0 when read. */
static int ib_resample(int base, int64_t *values) {
    int64_t id = -1;
    OK(mojolearn_function_find("resample.resample_indices", &id));
    if (id < 0) return 1;
    const char *keys[4] = {"n", "replace", "random_state", "__index_base__"};
    int64_t kinds[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double numbers[4] = {(double)IB_ROWS, 0.0, 0.0, (double)base};
    int64_t integers[4] = {IB_ROWS, 0, 0, base};
    const char *texts[4] = {NULL, NULL, NULL, NULL};
    int64_t result = 0;
    int64_t rc = mojolearn_function_call(id, base ? 4 : 3, keys, kinds, numbers, integers, texts, NULL, NULL, 0, NULL,
                                         NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, &result);
    CHECK(rc == 0, "resample.resample_indices (base %d) refused: %s", base, last_error());
    if (rc != 0) return 1;
    int64_t r = 0, c = 0, t = -1;
    rc = mojolearn_result_get(result, "indices", values, (int64_t)(IB_ROWS * sizeof(int64_t)), MOJOLEARN_DTYPE_I64, &r,
                              &c, &t);
    CHECK(rc == 0, "resample.resample_indices (base %d) RESULT field indices refused: %s", base, last_error());
    CHECK(rc != 0 || r * (c > 0 ? c : 1) == IB_ROWS, "resample.resample_indices holds %lld x %lld values, not %d",
          (long long)r, (long long)c, IB_ROWS);
    if (result != 0) mojolearn_result_free(result);
    return rc != 0 || r * (c > 0 ? c : 1) != IB_ROWS;
}

static void ib_function_side(void) {
    int64_t a[IB_ROWS], b[IB_ROWS];
    if (ib_resample(0, a) || ib_resample(1, b)) return;
    int seen[IB_ROWS] = {0}, bad = 0;
    for (int i = 0; i < IB_ROWS; i++) {
        CHECK(a[i] >= 0 && a[i] < IB_ROWS, "resample_indices[%d] = %lld at base 0 is no row position", i,
              (long long)a[i]);
        if (a[i] >= 0 && a[i] < IB_ROWS) seen[a[i]]++;
        if (b[i] != a[i] + 1 && bad++ < 3)
            CHECK(0, "resample_indices at base 1: [%d] is %lld, base 0 gave %lld (want %lld)", i, (long long)b[i],
                  (long long)a[i], (long long)(a[i] + 1));
    }
    for (int i = 0; i < IB_ROWS; i++)
        CHECK(seen[i] == 1, "resample_indices(replace=False) at base 0 holds row %d %d times", i, seen[i]);
    CHECK(bad == 0, "resample_indices: %d of %d positions not moved to base 1", bad, IB_ROWS);
    printf("capi_smoke: index_base resample.resample_indices: %d positions plus one at base 1\n", IB_ROWS - bad);
}

/* lane w1222: one call of function `path` in base 1 on two tables, and with `r` above 0 on the array r of one number and the
 * value return_length too; field `field` read as float64 into `values` (room for `room`); the count read, -1 for a refusal
 * (counted) */
static int64_t ib_two(const char *path, const char *key_a, const double *a, const int64_t *shape_a, const char *key_b,
                      const void *b, const int64_t *shape_b, int64_t dtype_b, double r, int lengths, const char *field,
                      double *values, int64_t room) {
    int64_t id = -1;
    OK(mojolearn_function_find(path, &id));
    if (id < 0) return -1;
    const char *keys[2] = {"__index_base__", "return_length"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL};
    double numbers[2] = {1.0, (double)lengths};
    int64_t integers[2] = {1, lengths};
    const char *texts[2] = {NULL, NULL}, *akeys[3] = {key_a, key_b, "r"};
    const void *arrays[3] = {a, b, &r};
    const int64_t single[1] = {1};
    int64_t ranks[3] = {2, 2, 1}, dtypes[3] = {MOJOLEARN_DTYPE_F64, dtype_b, MOJOLEARN_DTYPE_F64};
    const int64_t *shapes[3] = {shape_a, shape_b, single};
    int64_t result = 0, rows = 0, cols = 0, t = -1;
    int64_t rc = mojolearn_function_call(id, r > 0.0 ? 2 : 1, keys, kinds, numbers, integers, texts, NULL, NULL, r > 0.0 ? 3 : 2,
                                         akeys, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL, NULL, 0, &result);
    CHECK(rc == 0, "%s at base 1 refused: %s", path, last_error());
    if (rc != 0) return -1;
    rc = mojolearn_result_get(result, field, values, room * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64, &rows, &cols, &t);
    CHECK(rc == 0, "%s at base 1: field %s refused: %s", path, field, last_error());
    if (result != 0) mojolearn_result_free(result);
    return rc != 0 ? -1 : rows * (cols > 0 ? cols : 1);
}

/* Positions GIVEN from 1 with a word for none, and an output that is rows in one call and counts in the next. By hand: the
 * one edge 1 -> 2 of length 1, node 1 before node 2 on the path from 1 (-9999 elsewhere); of the points 0, 1 and 3 on a line,
 * 0.75 has the first two within 1. */
static void ib_given_and_counted(void) {
    const double graph[4] = {0.0, 1.0, 0.0, 0.0}, points[6] = {0.0, 0.0, 1.0, 0.0, 3.0, 0.0}, asked[2] = {0.75, 0.0};
    const int32_t before[4] = {-9999, 1, -9999, -9999};
    const int64_t two[2] = {2, 2}, three[2] = {3, 2}, one[2] = {1, 2};
    double got[8] = {0.0};
    int64_t n = ib_two("sparse.csgraph.construct_dist_matrix", "graph", graph, two, "predecessors", before, two,
                       MOJOLEARN_DTYPE_I32, 0.0, 0, "dist_matrix", got, 8);
    CHECK(n == 4 && got[0] == 0.0 && got[1] == 1.0 && got[2] > 1e300 && got[3] == 0.0,
          "construct_dist_matrix of predecessors from 1: %lld values, %g %g %g %g", (long long)n, got[0], got[1], got[2], got[3]);
    n = ib_two("spatial.kdtree_query_ball_point", "data", points, three, "x", asked, one, MOJOLEARN_DTYPE_F64, 1.0, 0, "results",
               got, 8);
    CHECK(n == 2 && got[0] == 1.0 && got[1] == 2.0, "kdtree_query_ball_point at base 1: %lld rows, %g %g", (long long)n, got[0],
          got[1]);
    n = ib_two("spatial.kdtree_query_ball_point", "data", points, three, "x", asked, one, MOJOLEARN_DTYPE_F64, 1.0, 1, "results",
               got, 8);
    CHECK(n == 1 && got[0] == 2.0, "kdtree_query_ball_point's count at base 1: %lld values, %g", (long long)n, got[0]);
}

static void smoke_index_base(void) {
    ib_function_side();
    ib_given_and_counted();
    const float *fx = MOJOLEARN_CONFORMANCE_X;
    int64_t fa = -1, sa = 0, fb = -1, sb = 0;
    ib_optics(fx, &fa, &sa);
    ib_optics(fx, &fb, &sb);
    if (sa == 0 || sb == 0) {
        if (sa) OK(mojolearn_member_free(fa, sa));
        if (sb) OK(mojolearn_member_free(fb, sb));
        return;
    }
    /* the two fits are the same values before any base is set (OPTICS has no seed) */
    int64_t a0[IB_ROWS], b0[IB_ROWS];
    if (!ib_read(sa, "ordering_", 0, a0) && !ib_read(sb, "ordering_", 0, b0))
        CHECK(memcmp(a0, b0, sizeof a0) == 0, "OPTICS: two fits of the same fixture gave other ordering_ at base 0");
    OK(mojolearn_estimator_index_base(sa, 0));
    OK(mojolearn_estimator_index_base(sb, 1));
    ib_plus_one(sa, sb, "ordering_", 0);
    ib_plus_one(sa, sb, "predecessor_", 0);
    ib_plus_one(sa, sb, "ordering_", 1);
    ib_plus_one(sa, sb, "predecessor_", 1);
    /* labels_ is no positions attribute: the same at either base */
    int32_t la[IB_ROWS], lb[IB_ROWS];
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("OPTICS", sa, "labels_", la, sizeof la, -1, &r, &c, &t));
    OK(mojolearn_estimator_attribute("OPTICS", sb, "labels_", lb, sizeof lb, -1, &r, &c, &t));
    CHECK(memcmp(la, lb, sizeof la) == 0, "OPTICS.labels_ (no positions) changed at base 1");
    /* base 0 again: the core's values */
    OK(mojolearn_estimator_index_base(sb, 0));
    if (!ib_read(sb, "ordering_", 0, b0)) CHECK(memcmp(a0, b0, sizeof a0) == 0, "OPTICS.ordering_ at base 0 again differs");
    /* a base other than 0 or 1, and no state: refused */
    REFUSED(mojolearn_estimator_index_base(sb, 2), "index base 2");
    REFUSED(mojolearn_estimator_index_base(0, 1), "index base of state 0");
    OK(mojolearn_member_free(fa, sa));
    OK(mojolearn_member_free(fb, sb));
}

#endif /* MOJOLEARN_SMOKE_INDEX_BASE_H */

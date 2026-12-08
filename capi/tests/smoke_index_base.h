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
 * as stored (I32) and converted to I64 (dst_dtype), and every element of B must be A's plus one: the core's "none"
 * word -1 in A (predecessor_ of the first row of the ordering) is 0 in B. A non-positions attribute (labels_) is the
 * same in both. Base 0 restores the core's values; a base other than 0 or 1 is refused.
 * Fault arm: capi/sabotage/c_index_base_not_applied.patch (the I32 and I64 branches of `_add_base` add 0) fails
 * every "B is A plus one" check here.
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

/* B's read of a positions attribute is A's plus one, element by element (A's -1 "none" is B's 0) */
static void ib_plus_one(int64_t sa, int64_t sb, const char *name, int as_i64) {
    int64_t a[IB_ROWS], b[IB_ROWS];
    if (ib_read(sa, name, as_i64, a) || ib_read(sb, name, as_i64, b)) return;
    int none = 0, bad = 0;
    for (int i = 0; i < IB_ROWS; i++) {
        none += a[i] == -1;
        CHECK(a[i] >= -1 && a[i] < IB_ROWS, "OPTICS.%s[%d] = %lld at base 0 is no row position", name, i,
              (long long)a[i]);
        if (b[i] != a[i] + 1) {
            if (bad++ < 3)
                CHECK(0, "OPTICS.%s (%s) at base 1: [%d] is %lld, base 0 gave %lld (want %lld)", name,
                      as_i64 ? "I64" : "as stored", i, (long long)b[i], (long long)a[i], (long long)(a[i] + 1));
        }
    }
    CHECK(bad == 0, "OPTICS.%s (%s): %d of %d positions not moved to base 1", name, as_i64 ? "I64" : "as stored", bad,
          IB_ROWS);
    printf("capi_smoke: index_base OPTICS.%s (%s): %d positions plus one at base 1 (%d none -1 -> 0)\n", name,
           as_i64 ? "I64" : "as stored", IB_ROWS - bad, none);
}

static void smoke_index_base(void) {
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

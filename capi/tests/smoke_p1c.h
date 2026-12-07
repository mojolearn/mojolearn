/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p1c.h: the CROSS_VENDOR family (77) through the C library (lane P1c, pass 3 wave 2, 2026-12-07),
 * included by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part "p1c".
 *
 * THE DECIDING TEST (C_LIBRARY_PASS3_SPEC.md 7.1 row P1c): a LearningRateTable answers the rate of an absolute step
 * (bindings/cross_vendor_native_door.mojo:839-865: the rates kept as float32, step - start_step indexes them); a
 * BatchFeed answers the (batch, length + 1) block of (step, shard) at ((step - start) * shards + shard) * batch *
 * width (core/cross_vendor_native_run.mojo `cross_feed_address`); a Coordinator is made with the door's values and
 * refuses each wrong value in the door's words, in the door's order (bindings/cross_vendor_native_door.mojo:536-555;
 * door errors without a class are ValueError). A run needs worker processes on the network: the protocol itself is
 * checked by checks/native_tests/cross_vendor_loopback.mojo (the same core functions the member calls) and by
 * checks/native_tests/cross_vendor_c_check.mojo (the member's own UNPACK / PACK over a socket pair).
 *
 * Every method is mojolearn_member_call_named: op TRANSFORM, flags = query + 1, X-less, keywords, a RESULT. BatchFeed's
 * `batches` is fit's ARRAY BLOCK (rank 4, int32; docs/plans/C_LIBRARY_NN_SURFACE.md 6.2 D2).
 */
#ifndef MOJOLEARN_SMOKE_P1C_H
#define MOJOLEARN_SMOKE_P1C_H

#include <string.h>

/* up to 6 named values */
typedef struct {
    int64_t n;
    const char *keys[6];
    int64_t kinds[6];
    double numbers[6];
    int64_t integers[6];
    const char *texts[6];
    const double *tuples[6];
} p1c_values;

static void p1c_int(p1c_values *v, const char *key, int64_t x) {
    v->keys[v->n] = key;
    v->kinds[v->n] = MOJOLEARN_VALUE_INT;
    v->numbers[v->n] = (double)x;
    v->integers[v->n] = x;
    v->texts[v->n] = NULL;
    v->tuples[v->n] = NULL;
    v->n++;
}

static void p1c_float(p1c_values *v, const char *key, double x) {
    v->keys[v->n] = key;
    v->kinds[v->n] = MOJOLEARN_VALUE_FLOAT;
    v->numbers[v->n] = x;
    v->integers[v->n] = 0;
    v->texts[v->n] = NULL;
    v->tuples[v->n] = NULL;
    v->n++;
}

static void p1c_numbers(p1c_values *v, const char *key, const double *xs, int64_t count) {
    v->keys[v->n] = key;
    v->kinds[v->n] = MOJOLEARN_VALUE_NUMBERS;
    v->numbers[v->n] = 0.0;
    v->integers[v->n] = count;
    v->texts[v->n] = NULL;
    v->tuples[v->n] = xs;
    v->n++;
}

static int64_t p1c_new(const char *name, const p1c_values *v, int64_t *family, int64_t *state) {
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(name, v->n, v->n ? v->keys : NULL, v->n ? v->kinds : NULL,
                                         v->n ? v->numbers : NULL, v->n ? v->integers : NULL, v->texts, v->tuples,
                                         family, state);
}

/* one X-less TRANSFORM query with int keywords; *result the RESULT handle */
static int64_t p1c_query(int64_t family, int64_t state, int64_t query, const p1c_values *v, int64_t *result) {
    *result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                       0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, v->n,
                                       v->n ? v->keys : NULL, v->n ? v->kinds : NULL, v->n ? v->numbers : NULL,
                                       v->n ? v->integers : NULL, v->texts, v->tuples, NULL, 0, NULL, NULL, NULL, NULL,
                                       NULL, 0, NULL, NULL, NULL, NULL, query + 1, NULL, result);
}

/* the element count of RESULT field `name` (its dtype must be `want`), its values into buf (cap elements) */
static int64_t p1c_field(int64_t result, const char *name, void *buf, int64_t width, int64_t cap, int64_t want) {
    int64_t rows = -1, cols = -1, dtype = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return -1;
    int64_t count = rows * (cols > 0 ? cols : 1);
    CHECK(dtype == want, "RESULT field %s has dtype %lld (expected %lld)", name, (long long)dtype, (long long)want);
    if (dtype != want || count < 0 || count > cap) return -1;
    if (count > 0 && mojolearn_result_get(result, name, buf, count * width, -1, &rows, &cols, &dtype) != 0) return -1;
    return count;
}

static void p1c_rates(void) {
    int64_t family = -1, state = 0, result = 0;
    const double rates[3] = {0.5, 0.25, 0.1};
    p1c_values v = {0};
    p1c_numbers(&v, "rates", rates, 3);
    p1c_int(&v, "start_step", 10);
    OK(p1c_new("LearningRateTable", &v, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_CROSS_VENDOR, "LearningRateTable family %lld", (long long)family);
    /* step 11 is the second rate; the float32 of 0.1 comes back for step 12 (the door keeps float32 rates) */
    p1c_values call = {0};
    p1c_int(&call, "step", 11);
    OK(p1c_query(family, state, 0, &call, &result));
    double got = -1.0;
    CHECK(p1c_field(result, "rate", &got, 8, 1, MOJOLEARN_DTYPE_F64) == 1 && got == 0.25,
          "LearningRateTable([0.5, 0.25, 0.1], start_step=10)(11) is 0.25, got %g", got);
    mojolearn_result_free(result);
    p1c_values call12 = {0};
    p1c_int(&call12, "step", 12);
    OK(p1c_query(family, state, 0, &call12, &result));
    CHECK(p1c_field(result, "rate", &got, 8, 1, MOJOLEARN_DTYPE_F64) == 1 && got == (double)(float)0.1,
          "LearningRateTable(...)(12) is float32(0.1) = %.17g, got %.17g", (double)(float)0.1, got);
    mojolearn_result_free(result);
    /* core/cross_vendor_native_run.mojo cross_rate: a step outside the table */
    p1c_values call13 = {0};
    p1c_int(&call13, "step", 13);
    REFUSED(p1c_query(family, state, 0, &call13, &result), "a step past the table");
    EXPECT_TEXT("ValueError: LearningRateTable step falls outside its retained schedule");
    OK(mojolearn_member_free(family, state));

    /* bindings/cross_vendor_native_door.mojo:845-846: no rate */
    p1c_values none = {0};
    p1c_numbers(&none, "rates", rates, 0);
    REFUSED(p1c_new("LearningRateTable", &none, &family, &state), "an empty rate table");
    EXPECT_TEXT("ValueError: LearningRateTable requires at least one rate");
    /* :852-853: a rate that is not positive */
    const double negative[2] = {0.5, -1.0};
    p1c_values bad = {0};
    p1c_numbers(&bad, "rates", negative, 2);
    REFUSED(p1c_new("LearningRateTable", &bad, &family, &state), "a negative rate");
    EXPECT_TEXT("ValueError: learning rates must be positive");
    /* :854 cv_int: a float start_step */
    p1c_values fstart = {0};
    p1c_numbers(&fstart, "rates", rates, 1);
    p1c_float(&fstart, "start_step", 1.5);
    REFUSED(p1c_new("LearningRateTable", &fstart, &family, &state), "a float start_step");
    EXPECT_TEXT("ValueError: start_step requires a native int; Python conversion hooks are not accepted");
}

static void p1c_feed(void) {
    int64_t family = -1, state = 0, result = 0;
    p1c_values v = {0};
    p1c_int(&v, "start_step", 5);
    OK(p1c_new("BatchFeed", &v, &family, &state));
    /* int32[2 steps, 2 shards, 1 batch, 3 = length + 1]: 0 .. 11 */
    int32_t batches[12];
    for (int i = 0; i < 12; i++) batches[i] = i;
    const void *arrays[1] = {batches};
    int64_t ranks[1] = {4};
    int64_t extents[4] = {2, 2, 1, 3};
    const int64_t *shapes[1] = {extents};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_I32};
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_FIT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 1, NULL, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL, 0,
                                   NULL, &result));
    mojolearn_result_free(result);
    /* step 6 (the second row), shard 0: words ((6 - 5) * 2 + 0) * 3 = 6 .. 8 */
    p1c_values call = {0};
    p1c_int(&call, "step", 6);
    p1c_int(&call, "shard", 0);
    OK(p1c_query(family, state, 0, &call, &result));
    int32_t got[3] = {-1, -1, -1};
    CHECK(p1c_field(result, "batch", got, 4, 3, MOJOLEARN_DTYPE_I32) == 3 && got[0] == 6 && got[1] == 7 && got[2] == 8,
          "BatchFeed(start_step=5)(6, 0) is [6, 7, 8], got [%d, %d, %d]", got[0], got[1], got[2]);
    mojolearn_result_free(result);
    /* cross_feed_address: a step before the data */
    p1c_values early = {0};
    p1c_int(&early, "step", 4);
    p1c_int(&early, "shard", 0);
    REFUSED(p1c_query(family, state, 0, &early, &result), "a step before the feed's data");
    EXPECT_TEXT("ValueError: BatchFeed step or shard falls outside its retained data");
    OK(mojolearn_member_free(family, state));

    /* bindings/cross_vendor_native_door.mojo:805-806: a rank-3 block */
    OK(p1c_new("BatchFeed", &v, &family, &state));
    int64_t ranks3[1] = {3};
    REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_FIT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                        MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL,
                                        NULL, NULL, NULL, 1, NULL, arrays, ranks3, shapes, dtypes, 0, NULL, NULL, NULL,
                                        NULL, 0, NULL, &result), "a rank-3 batch block");
    EXPECT_TEXT("ValueError: BatchFeed requires int32[steps,logical_shards,batch,length+1]");
    OK(mojolearn_member_free(family, state));
}

static void p1c_coordinator(void) {
    int64_t family = -1, state = 0, result = 0;
    p1c_values v = {0};
    p1c_int(&v, "port", 0);
    p1c_int(&v, "workers", 1);
    p1c_int(&v, "logical_shards", 2);
    p1c_int(&v, "steps", 1);
    OK(p1c_new("Coordinator", &v, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_CROSS_VENDOR, "Coordinator family %lld", (long long)family);
    double port = 0.0;
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_estimator_attribute("Coordinator", state, "bound_port", &port, 8, MOJOLEARN_DTYPE_F64, &rows, &cols,
                                     &dtype));
    CHECK(port == -1.0, "Coordinator.bound_port before run is -1, got %g", port);
    /* drain_events before any run: no row */
    p1c_values none = {0};
    OK(p1c_query(family, state, 1, &none, &result));
    int64_t steps[4];
    CHECK(p1c_field(result, "step", steps, 8, 4, MOJOLEARN_DTYPE_I64) == 0, "drain_events before a run has no row");
    mojolearn_result_free(result);
    OK(mojolearn_member_free(family, state));

    /* bindings/cross_vendor_native_door.mojo:542-543: more workers than shards */
    p1c_values many = {0};
    p1c_int(&many, "port", 0);
    p1c_int(&many, "workers", 3);
    p1c_int(&many, "logical_shards", 2);
    p1c_int(&many, "steps", 1);
    REFUSED(p1c_new("Coordinator", &many, &family, &state), "workers above logical_shards");
    EXPECT_TEXT("ValueError: need 1 <= workers <= logical_shards");
    /* :546-547: a port out of range */
    p1c_values far = {0};
    p1c_int(&far, "port", 70000);
    p1c_int(&far, "workers", 1);
    p1c_int(&far, "logical_shards", 1);
    p1c_int(&far, "steps", 1);
    REFUSED(p1c_new("Coordinator", &far, &family, &state), "a port above 65535");
    EXPECT_TEXT("ValueError: coordinator requires port in [0,65535] and nonnegative steps");
    /* :552-553: a timeout that is not positive */
    p1c_values zero = {0};
    p1c_int(&zero, "port", 0);
    p1c_int(&zero, "workers", 1);
    p1c_int(&zero, "logical_shards", 1);
    p1c_int(&zero, "steps", 1);
    p1c_float(&zero, "timeout", 0.0);
    REFUSED(p1c_new("Coordinator", &zero, &family, &state), "a zero timeout");
    EXPECT_TEXT("ValueError: coordinator timeouts must be positive and byte limit nonnegative");
    /* :536-537: a callback (any value but None) */
    p1c_values step_cb = {0};
    p1c_int(&step_cb, "port", 0);
    p1c_int(&step_cb, "workers", 1);
    p1c_int(&step_cb, "logical_shards", 1);
    p1c_int(&step_cb, "steps", 1);
    p1c_int(&step_cb, "on_step", 1);
    REFUSED(p1c_new("Coordinator", &step_cb, &family, &state), "an on_step value");
    EXPECT_TEXT("ValueError: cross_vendor: on_step callbacks are not accepted; use drain_events or log_path");
    /* bindings/cross_vendor_admission_unpack.mojo:45-47 (cv_int): a float worker count */
    p1c_values fw = {0};
    p1c_int(&fw, "port", 0);
    p1c_float(&fw, "workers", 1.0);
    p1c_int(&fw, "logical_shards", 1);
    p1c_int(&fw, "steps", 1);
    REFUSED(p1c_new("Coordinator", &fw, &family, &state), "a float worker count");
    EXPECT_TEXT("ValueError: workers requires a native int; Python conversion hooks are not accepted");
}

static void smoke_p1c(void) {
    p1c_rates();
    p1c_feed();
    p1c_coordinator();
}

#endif

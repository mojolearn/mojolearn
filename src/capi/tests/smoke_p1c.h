/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p1c.h: the CROSS_VENDOR family (77) through the C library (lane P1c, pass 3 wave 2, 2026-12-07),
 * included by capi_smoke.c after its helpers (OK / CHECK). Part "p1c".
 *
 * Lane csmoke2-a (2026-12-09): LearningRateTable's rates and refusals, BatchFeed's batch block and refusals, and
 * Coordinator's bound_port, drain_events and construction refusals moved to member_cases_csmoke_a.json (p1c_p1c_*; C
 * recoverable at 830ccb6d3b). What stays is the C interface itself: the family code each constructor answers.
 * A run needs worker processes on the network: the protocol is checked by checks/native_tests/cross_vendor_loopback.mojo
 * and checks/native_tests/cross_vendor_c_check.mojo.
 */
#ifndef MOJOLEARN_SMOKE_P1C_H
#define MOJOLEARN_SMOKE_P1C_H

static void smoke_p1c(void) {
    int64_t family = -1, state = 0;
    {
        const char *keys[2] = {"rates", "start_step"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT};
        const double rates[3] = {0.5, 0.25, 0.1};
        double numbers[2] = {0, 10};
        int64_t integers[2] = {3, 10};
        const double *tuples[2] = {rates, NULL};
        OK(mojolearn_estimator_new_named("LearningRateTable", 2, keys, kinds, numbers, integers, NULL, tuples, &family,
                                         &state));
        CHECK(family == MOJOLEARN_FAMILY_CROSS_VENDOR, "LearningRateTable family %lld", (long long)family);
        OK(mojolearn_member_free(family, state));
    }
    {
        const char *keys[4] = {"port", "workers", "logical_shards", "steps"};
        int64_t kinds[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double numbers[4] = {0, 1, 2, 1};
        int64_t integers[4] = {0, 1, 2, 1};
        OK(mojolearn_estimator_new_named("Coordinator", 4, keys, kinds, numbers, integers, NULL, NULL, &family,
                                         &state));
        CHECK(family == MOJOLEARN_FAMILY_CROSS_VENDOR, "Coordinator family %lld", (long long)family);
        OK(mojolearn_member_free(family, state));
    }
}

#endif /* MOJOLEARN_SMOKE_P1C_H */

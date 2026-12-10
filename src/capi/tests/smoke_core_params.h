/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_core_params.h: lane core-params (2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md rows 11, 12,
 * 16-18, 20, 26, 27, 33, 35), part "core_params", included by capi_smoke.c after its helpers (OK / CHECK / REFUSED /
 * last_error) and after smoke_p3vote.h (it reuses that part's pv_* named-value helpers).
 *
 * Lane cases2 (2026-12-09): the nested set_params / get_param values ('lr__C', the 'drop' member, the unknown head's
 * words) and the parsnip framework constructions are member cases now (member_cases_csmoke_a.json
 * cases2_core_params_*; C recoverable at 7346f9a9e9). What stays here (KEPT, the C interface's own entries):
 *   nested     get_param('lr') of VotingClassifier(estimators=[('lr', LogisticRegression), ('nb', GaussianNB)])
 *              answers the member's own STATE HANDLE (handle identity)
 *   names      mojolearn_estimator_param_names(deep=1) lists 'estimators', 'lr', 'lr__C' (scikit-learn's
 *              get_params(deep=True) keys, _runtime.py:2769-2807); deep=0 lists neither 'lr' nor 'lr__C' (the names
 *              buffer of the C entry)
 *
 * This part is compiled once the entries exist (MOJOLEARN_HAS_CORE_PARAMS). One part, serial by nature.
 */
#ifndef MOJOLEARN_SMOKE_CORE_PARAMS_H
#define MOJOLEARN_SMOKE_CORE_PARAMS_H

#include <string.h>

#if defined(MOJOLEARN_EST_VOTINGCLASSIFIER) && defined(MOJOLEARN_HAS_CORE_PARAMS)

static int cp_has_name(const char *joined, const char *name) {
    size_t n = strlen(name);
    const char *at = joined;
    while (*at) {
        const char *end = strchr(at, '\x1f');
        size_t len = end ? (size_t)(end - at) : strlen(at);
        if (len == n && strncmp(at, name, n) == 0) return 1;
        if (!end) break;
        at = end + 1;
    }
    return 0;
}

static void core_params_nested(void) {
    int64_t f_lr = -1, f_nb = -1, family = -1, state = 0;
    int64_t lr = pv_leaf("LogisticRegression", &f_lr);
    int64_t nb = pv_leaf("GaussianNB", &f_nb);
    int64_t members[2] = {lr, nb};
    pv_args a;
    pv_init(&a);
    pv_list(&a, "estimators", 2, members, "lr\x1fnb");
    OK(pv_new("VotingClassifier", &a, &family, &state));

    int64_t kind = -1, handle = 0;
    OK(mojolearn_estimator_get_param(state, "lr", &kind, NULL, NULL, NULL, 0, NULL, &handle));
    CHECK(kind == MOJOLEARN_VALUE_ESTIMATOR && handle == lr, "get_param('lr') is the member's state");

    /* names (the lr__C key exists before any set_params: get_params(deep=True) lists every nested parameter) */
    char names[1024];
    int64_t length = 0, count = 0;
    OK(mojolearn_estimator_param_names(state, 1, names, (int64_t)sizeof names, &length, &count));
    CHECK(cp_has_name(names, "estimators") && cp_has_name(names, "lr") && cp_has_name(names, "lr__C"),
          "deep names: %s", names);
    OK(mojolearn_estimator_param_names(state, 0, names, (int64_t)sizeof names, &length, &count));
    CHECK(cp_has_name(names, "estimators") && !cp_has_name(names, "lr") && !cp_has_name(names, "lr__C"),
          "shallow names: %s", names);

    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(f_lr, lr));
    OK(mojolearn_member_free(f_nb, nb));
}

static void smoke_core_params(void) {
    core_params_nested();
}

#else
static void smoke_core_params(void) {}
#endif

#endif

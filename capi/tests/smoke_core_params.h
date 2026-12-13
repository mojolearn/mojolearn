/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_core_params.h: lane core-params (2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md rows 11, 12,
 * 16-18, 20, 26, 27, 33, 35), part "core_params", included by capi_smoke.c after its helpers (OK / CHECK / REFUSED /
 * last_error) and after smoke_p3vote.h (it reuses that part's pv_* named-value helpers). The cases reach the core
 * bodies that moved from the Python adapter and the R glue, through C only; expectations come from scikit-learn's
 * definitions and the old code's words (file:line beside each), never from this library:
 *
 *   nested     VotingClassifier(estimators=[('lr', LogisticRegression), ('nb', GaussianNB)]) (the nested handles kept
 *              alive: scikit-learn's set_params sets them on the caller's own estimators): set_params('lr__C'=0.5) is
 *              served (was refused in words before), get_param('lr__C') answers 0.5 and get_param('lr') the member's
 *              state; set_params('nb'='drop') replaces the member (get_param('nb') answers the text 'drop');
 *              an unknown head refused in scikit-learn's ValueError words (python_capi _runtime.py:2851)
 *   names      mojolearn_estimator_param_names(deep=1) lists 'estimators', 'lr', 'lr__C' (scikit-learn's
 *              get_params(deep=True) keys, _runtime.py:2769-2807); deep=0 lists neither 'lr' nor 'lr__C'
 *   parsnip    mojolearn_estimator_new_framework("parsnip", "logistic_reg", "classification", penalty=0.25) is a
 *              LogisticRegression with C = 4 (r/mojolearn/R/tidymodels.R:154, C = 1 / penalty); linear_reg with a
 *              mixture and no penalty refused in R's words (tidymodels.R:131)
 *
 * The entries mojolearn_estimator_param_names and mojolearn_estimator_new_framework are the WIRE lane's (WIRING of
 * ~/mojolearn-evidence/briefs-20261207/core-params-RESULT.md); this part is compiled once they exist
 * (MOJOLEARN_HAS_CORE_PARAMS, defined by the header they come with). One part, serial by nature (a few
 * constructions, no fit).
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

    /* lr__C = 0.5: set on the member, the vote made again from it */
    const char *k1[1] = {"lr__C"};
    int64_t kinds1[1] = {MOJOLEARN_VALUE_FLOAT};
    double half[1] = {0.5};
    OK(mojolearn_estimator_set_params(state, 1, k1, kinds1, half, NULL, NULL, NULL, NULL));
    int64_t kind = -1;
    double number = 0.0;
    int64_t handle = 0;
    OK(mojolearn_estimator_get_param(state, "lr__C", &kind, &number, NULL, NULL, 0, NULL, NULL));
    CHECK(kind == MOJOLEARN_VALUE_FLOAT && number == 0.5, "lr__C after set_params: kind %lld, %g", (long long)kind,
          number);
    OK(mojolearn_estimator_get_param(state, "lr", &kind, NULL, NULL, NULL, 0, NULL, &handle));
    CHECK(kind == MOJOLEARN_VALUE_ESTIMATOR && handle == lr, "get_param('lr') is the member's state");

    /* names */
    char names[1024];
    int64_t length = 0, count = 0;
    OK(mojolearn_estimator_param_names(state, 1, names, (int64_t)sizeof names, &length, &count));
    CHECK(cp_has_name(names, "estimators") && cp_has_name(names, "lr") && cp_has_name(names, "lr__C"),
          "deep names: %s", names);
    OK(mojolearn_estimator_param_names(state, 0, names, (int64_t)sizeof names, &length, &count));
    CHECK(cp_has_name(names, "estimators") && !cp_has_name(names, "lr") && !cp_has_name(names, "lr__C"),
          "shallow names: %s", names);

    /* nb = 'drop': the member replaced whole */
    const char *k2[1] = {"nb"};
    int64_t kinds2[1] = {MOJOLEARN_VALUE_TEXT};
    const char *drop[1] = {"drop"};
    double zero[1] = {0.0};
    OK(mojolearn_estimator_set_params(state, 1, k2, kinds2, zero, NULL, drop, NULL, NULL));
    char text[16];
    OK(mojolearn_estimator_get_param(state, "nb", &kind, NULL, NULL, text, (int64_t)sizeof text, NULL, NULL));
    CHECK(kind == MOJOLEARN_VALUE_TEXT && strcmp(text, "drop") == 0, "get_param('nb') after the drop: %s", text);

    /* an unknown head: scikit-learn's ValueError */
    const char *k3[1] = {"svm__C"};
    REFUSED(mojolearn_estimator_set_params(state, 1, k3, kinds1, half, NULL, NULL, NULL, NULL),
            "set_params of an unknown nested head");
    CHECK(strstr(last_error(), "Invalid parameter 'svm'") != NULL, "the unknown head's words: %s", last_error());

    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(f_lr, lr));
    OK(mojolearn_member_free(f_nb, nb));
}

static void core_params_parsnip(void) {
    int64_t family = -1, state = 0;
    const char *keys[1] = {"penalty"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
    double quarter[1] = {0.25};
    OK(mojolearn_estimator_new_framework("parsnip", "logistic_reg", "classification", 1, keys, kinds, quarter, NULL,
                                         NULL, NULL, NULL, &family, &state));
    int64_t kind = -1;
    double c = 0.0;
    OK(mojolearn_estimator_get_param(state, "C", &kind, &c, NULL, NULL, 0, NULL, NULL));
    CHECK(c == 4.0, "parsnip logistic_reg penalty 0.25 is C = 4 (got %g)", c);
    OK(mojolearn_member_free(family, state));

    const char *mk[1] = {"mixture"};
    double third[1] = {0.3};
    REFUSED(mojolearn_estimator_new_framework("parsnip", "linear_reg", "regression", 1, mk, kinds, third, NULL, NULL,
                                              NULL, NULL, &family, &state),
            "linear_reg with a mixture and no penalty");
    CHECK(strstr(last_error(), "needs a penalty") != NULL, "R's words: %s", last_error());
}

static void smoke_core_params(void) {
    core_params_nested();
    core_params_parsnip();
}

#else
static void smoke_core_params(void) {}
#endif

#endif

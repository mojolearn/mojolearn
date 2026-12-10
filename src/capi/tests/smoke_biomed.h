/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_biomed.h: THE BIOMED MEMBER FAMILY THROUGH C (lane NEW-BIOMED, 2026-12-06): CoxTimeVaryingFitter and ComBat.
 * Included by capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, last_error), and called as `smoke_biomed();` from
 * main. Every member is made with the library's default device, so the smoke linked against a GPU library runs every
 * case on that GPU.
 *
 * Lane csmoke2-a (2026-12-09): the member checks moved to src/capi/tests/member_cases_csmoke_a.json as data
 * (biomed_cox_tv_walk, biomed_cox_tv_stop_before_start, biomed_combat_walk: the fits, every attribute finite,
 * concordance in [0, 1], the partial hazard > 0, two fits one digest, transform = fit_transform, both refusals in
 * their exact words; C recoverable at 830ccb6d3b). What stays here waits on a member case form that does not exist
 * yet (csmoke2-a RESULT, FORM NEEDED): an element-wise function relation between two outputs (log of one output =
 * another; exp of an attribute = another) and an output equal to a SLICE (one row) of another output.
 *
 * CoxTimeVaryingFitter: constructed BY NAME (penalizer 0.01, ties 'breslow'), fitted on a ten-row start-stop table of
 * four subjects with the fit's keywords (event_col 2, start_col 0, stop_col 1, id_col 3, robust True);
 * log(predict_partial_hazard) = predict_log_partial_hazard (to 1e-12) and hazard_ratios_ = exp(params_) (to 1e-12).
 * ComBat: constructed BY NAME (batch_col 0, continuous_cols [1]), fitted with fit_transform on twelve subjects of two
 * sites; one training subject alone through transform gets its own fit_transform row (the fitted parameters, never
 * re-estimated from the rows given: combat/combat.mojo TRANSFORM).
 */
#ifndef MOJOLEARN_SMOKE_BIOMED_H
#define MOJOLEARN_SMOKE_BIOMED_H

/* the start-stop table: start, stop, event, id, x (exposure), z (a fixed covariate) */
#define BIOMED_TV_ROWS 10
#define BIOMED_TV_COLS 6
static const float biomed_tv_table[BIOMED_TV_ROWS * BIOMED_TV_COLS] = {
    0, 4, 0, 1, 0, 0.5f,   /* subject 1: exposure changes at t = 4 */
    4, 9, 1, 1, 1, 0.5f,
    0, 4, 1, 2, 1, -1.0f,  /* subject 2: an event exactly at subject 1's change (another interval's start) */
    0, 6, 0, 3, 0, 1.5f,   /* subject 3: censored at 6 */
    0, 3, 0, 4, 0, 0.2f,   /* subject 4: three intervals */
    3, 7, 0, 4, 1, 0.2f,
    7, 9, 1, 4, 0, 0.2f,   /* an event at t = 9, tied with subject 1's (another interval's stop) */
    0, 5, 1, 5, 0, -0.3f,
    0, 8, 0, 6, 1, 0.9f,
    0, 2, 1, 7, 1, -0.7f,
};

#define BIOMED_CB_ROWS 12
#define BIOMED_CB_COLS 4
/* site, age, feature 1, feature 2 */
static const float biomed_cb_table[BIOMED_CB_ROWS * BIOMED_CB_COLS] = {
    1, 30, 1.0f, 5.0f,  1, 42, 1.6f, 5.4f,  1, 55, 2.1f, 6.2f,  1, 61, 2.4f, 6.0f,  1, 35, 1.1f, 5.1f,  1, 48, 1.9f, 5.9f,
    2, 33, 2.2f, 7.1f,  2, 44, 2.9f, 7.6f,  2, 52, 3.1f, 8.3f,  2, 58, 3.6f, 8.0f,  2, 39, 2.5f, 7.4f,  2, 46, 3.0f, 7.9f,
};

static int64_t biomed_tv_fit(int64_t family, int64_t state, const float *table) {
    const char *keys[5] = {"event_col", "start_col", "stop_col", "id_col", "robust"};
    int64_t kinds[5] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT,
                        MOJOLEARN_VALUE_BOOL};
    double numbers[5] = {2, 0, 1, 3, 1};
    int64_t integers[5] = {2, 0, 1, 3, 1};
    return mojolearn_member_fit(family, state, table, BIOMED_TV_ROWS, BIOMED_TV_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 5, keys,
                                kinds, numbers, integers, NULL, NULL);
}

static int64_t biomed_tv_new(int64_t *family, int64_t *state) {
    const char *keys[2] = {"penalizer", "ties"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_TEXT};
    double numbers[2] = {0.01, 0};
    const char *texts[2] = {NULL, "breslow"};
    return mojolearn_estimator_new_named("CoxTimeVaryingFitter", 2, keys, kinds, numbers, NULL, texts, NULL, family,
                                         state);
}

/* WAITING (FORM NEEDED, a function relation between outputs): log(partial hazard) = log partial hazard;
   hazard_ratios_ = exp(params_) */
static void biomed_cox_tv(void) {
    const char *est = "CoxTimeVaryingFitter";
    int64_t family = -1, state = 0;
    OK(biomed_tv_new(&family, &state));
    if (state == 0) return;
    OK(biomed_tv_fit(family, state, biomed_tv_table));
    /* the covariates of every row (x, z), the fit's covariate order */
    float cov[BIOMED_TV_ROWS * 2];
    for (int i = 0; i < BIOMED_TV_ROWS; i++) {
        cov[2 * i] = biomed_tv_table[i * BIOMED_TV_COLS + 4];
        cov[2 * i + 1] = biomed_tv_table[i * BIOMED_TV_COLS + 5];
    }
    double ph[BIOMED_TV_ROWS], lph[BIOMED_TV_ROWS];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, cov, BIOMED_TV_ROWS, 2, MOJOLEARN_DTYPE_F32, NULL, 0,
                             0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, ph, BIOMED_TV_ROWS, 1, MOJOLEARN_DTYPE_F64, 0, NULL));
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, cov, BIOMED_TV_ROWS, 2, MOJOLEARN_DTYPE_F32, NULL, 0,
                             0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, lph, BIOMED_TV_ROWS, 1, MOJOLEARN_DTYPE_F64, 2, NULL));
    for (int i = 0; i < BIOMED_TV_ROWS; i++)
        CHECK(fabs(log(ph[i]) - lph[i]) <= 1e-12 * (1 + fabs(lph[i])), "%s: log partial hazard %d", est, i);
    double params[2], hr[2];
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, "params_", params, sizeof params, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    OK(mojolearn_estimator_attribute(est, state, "hazard_ratios_", hr, sizeof hr, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    for (int j = 0; j < 2; j++)
        CHECK(fabs(hr[j] - exp(params[j])) <= 1e-12 * hr[j], "%s: hazard_ratios_[%d] != exp(params_)", est, j);
    OK(mojolearn_member_free(family, state));
}

/* WAITING (FORM NEEDED, an output equal to a slice of another): a training subject transformed alone = its
   fit_transform row */
static void biomed_combat(void) {
    const char *est = "ComBat";
    int64_t family = -1, state = 0;
    const char *keys[2] = {"batch_col", "continuous_cols"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_NUMBERS};
    double numbers[2] = {0, 0};
    int64_t integers[2] = {0, 1};
    double cont[1] = {1};
    const double *tuples[2] = {NULL, cont};
    OK(mojolearn_estimator_new_named(est, 2, keys, kinds, numbers, integers, NULL, tuples, &family, &state));
    if (state == 0) return;
    float fitted[BIOMED_CB_ROWS * 2];
    OK(mojolearn_member_fit(family, state, biomed_cb_table, BIOMED_CB_ROWS, BIOMED_CB_COLS, MOJOLEARN_DTYPE_F32, NULL,
                            0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_TRANSFORM,
                            fitted, BIOMED_CB_ROWS, 2, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    float one[2];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, biomed_cb_table + BIOMED_CB_COLS, 1,
                             BIOMED_CB_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, one, 1, 2,
                             MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(memcmp(one, &fitted[2], sizeof(one)) == 0, "%s: a training subject transformed alone differs from its "
          "fit_transform row (%g %g vs %g %g)", est, one[0], one[1], fitted[2], fitted[3]);
    OK(mojolearn_member_free(family, state));
}

static void smoke_biomed(void) {
    biomed_cox_tv();
    biomed_combat();
}

#endif

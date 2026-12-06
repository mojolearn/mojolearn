/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_biomed.h: THE BIOMED MEMBER FAMILY THROUGH C (lane NEW-BIOMED, 2026-12-06): CoxTimeVaryingFitter and ComBat.
 * Included by capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, last_error) and its `digest_or_refused`, and
 * called as `smoke_biomed();` from main (the wiring lane adds both lines). Every member is made with the library's
 * default device, so the smoke linked against a GPU library runs every case on that GPU.
 *
 * CoxTimeVaryingFitter: constructed BY NAME with non-default values (penalizer 0.01, ties 'breslow'), fitted on a
 * ten-row start-stop table of four subjects (one changes exposure midway: subject 1's rows (0, 4] x=0 and (4, 9] x=1;
 * an event exactly at another interval's start, t = 4, and one at another interval's stop, t = 9) with the fit's
 * keywords by position (event_col 2, start_col 0, stop_col 1, id_col 3, robust True); then both predictions, every
 * attribute by index (finite; concordance in [0, 1]), the property hazard_ratios_ = exp(params_) (to 1e-12), the
 * digest of two equal fits, and one refusal with its exact text (a row whose stop precedes its start: lifelines'
 * words, survival/cox_tv.mojo _STOP_TEXT).
 * ComBat: constructed BY NAME (batch_col 0, continuous_cols [1]), fitted with fit_transform on twelve subjects of two
 * sites (an age covariate, two features); transform of the same table equals fit_transform's output exactly (the
 * fitted parameters applied to the training subjects: combat/combat.mojo TRANSFORM); every attribute by index; and
 * one refusal with its exact text: a held-out table with a site never seen at fit (neuroCombatFromTraining's words).
 * Expectations are properties and the core's own refusal texts (file:line above): the numeric references are the
 * oracle fixtures of checks/oracle_fixtures/biomed (RUN OWED: tools/oracle/gen_biomed.py).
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

static void biomed_attributes(const char *est, int64_t state) {
    int64_t count = 0, rank = -1, dt = -1;
    char name[64] = "";
    OK(mojolearn_estimator_attribute_info(est, NULL, 0, name, sizeof name, &count, &rank, &dt));
    for (int64_t a = 0; a < count; a++) {
        OK(mojolearn_estimator_attribute_info(est, NULL, a, name, sizeof name, NULL, &rank, &dt));
        int64_t r = 0, c = 0, t = -1;
        OK(mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t));
        size_t width = (t == MOJOLEARN_DTYPE_F64 || t == MOJOLEARN_DTYPE_I64) ? 8 : (t == MOJOLEARN_DTYPE_U8 ? 1 : 4);
        size_t bytes = (size_t)(r * c) * width;
        unsigned char *buf = (unsigned char *)calloc(bytes > 0 ? bytes : 1, 1);
        OK(mojolearn_estimator_attribute(est, state, name, buf, (int64_t)bytes, -1, &r, &c, &t));
        for (int64_t i = 0; i < r * c; i++) {
            double v = t == MOJOLEARN_DTYPE_F32 ? (double)((float *)buf)[i]
                       : (t == MOJOLEARN_DTYPE_F64 ? ((double *)buf)[i] : 0.0);
            CHECK(isfinite(v), "%s.%s[%lld] is not finite", est, name, (long long)i);
        }
        free(buf);
    }
}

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

static void biomed_cox_tv(void) {
    const char *est = "CoxTimeVaryingFitter";
    int64_t family = -1, state = 0, f2 = -1, s2 = 0;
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
    for (int i = 0; i < BIOMED_TV_ROWS; i++) {
        CHECK(ph[i] > 0 && isfinite(ph[i]), "%s: partial hazard %d = %g", est, i, ph[i]);
        CHECK(fabs(log(ph[i]) - lph[i]) <= 1e-12 * (1 + fabs(lph[i])), "%s: log partial hazard %d", est, i);
    }
    biomed_attributes(est, state);
    double params[2], hr[2], cidx = NAN;
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, "params_", params, sizeof params, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    OK(mojolearn_estimator_attribute(est, state, "hazard_ratios_", hr, sizeof hr, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    for (int j = 0; j < 2; j++)
        CHECK(fabs(hr[j] - exp(params[j])) <= 1e-12 * hr[j], "%s: hazard_ratios_[%d] != exp(params_)", est, j);
    OK(mojolearn_estimator_attribute(est, state, "concordance_index_", &cidx, sizeof cidx, MOJOLEARN_DTYPE_F64, &r, &c,
                                     &t));
    CHECK(cidx >= 0 && cidx <= 1, "%s: concordance_index_ %g", est, cidx);
    char a[65], b[65];
    (void)digest_or_refused(est, family, state, a);
    OK(biomed_tv_new(&f2, &s2));
    OK(biomed_tv_fit(f2, s2, biomed_tv_table));
    (void)digest_or_refused(est, f2, s2, b);
    CHECK(strcmp(a, b) == 0, "%s: two equal fits gave digests %s and %s", est, a, b);
    OK(mojolearn_member_free(f2, s2));
    /* the refusal: row 3's stop before its start */
    float bad[BIOMED_TV_ROWS * BIOMED_TV_COLS];
    memcpy(bad, biomed_tv_table, sizeof bad);
    bad[3 * BIOMED_TV_COLS + 0] = 7.0f; /* start 7 > stop 6 */
    CHECK(biomed_tv_fit(family, state, bad) != 0, "%s: a stop before its start was not refused", est);
    CHECK(strcmp(last_error(), "ValueError: There exist values in the `stop_col` column that are less than the "
                               "`start_col` column (stop < start); each interval must end after it starts.") == 0,
          "%s refusal text: %s", est, last_error());
    OK(mojolearn_member_free(family, state));
}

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
    float fitted[BIOMED_CB_ROWS * 2], again[BIOMED_CB_ROWS * 2];
    OK(mojolearn_member_fit(family, state, biomed_cb_table, BIOMED_CB_ROWS, BIOMED_CB_COLS, MOJOLEARN_DTYPE_F32, NULL,
                            0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_TRANSFORM,
                            fitted, BIOMED_CB_ROWS, 2, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, biomed_cb_table, BIOMED_CB_ROWS, BIOMED_CB_COLS,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, again, BIOMED_CB_ROWS, 2,
                             MOJOLEARN_DTYPE_F32, 0, NULL));
    for (int i = 0; i < BIOMED_CB_ROWS * 2; i++) {
        CHECK(isfinite(fitted[i]), "%s: fit_transform value %d is not finite", est, i);
        CHECK(memcmp(&fitted[i], &again[i], sizeof(float)) == 0, "%s: transform of the training table differs from "
              "fit_transform at %d (%g, %g)", est, i, fitted[i], again[i]);
    }
    biomed_attributes(est, state);
    char a[65];
    (void)digest_or_refused(est, family, state, a);
    /* held out: one training subject alone through transform gets its own fit_transform row (the fitted parameters,
       never re-estimated from the rows given: combat/combat.mojo TRANSFORM) */
    float one[2];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, biomed_cb_table + BIOMED_CB_COLS, 1,
                             BIOMED_CB_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, one, 1, 2,
                             MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(memcmp(one, &fitted[2], sizeof(one)) == 0, "%s: a training subject transformed alone differs from its "
          "fit_transform row (%g %g vs %g %g)", est, one[0], one[1], fitted[2], fitted[3]);
    /* the refusal: a held-out subject of a site never seen at fit */
    float held[BIOMED_CB_COLS] = {3, 40, 2.0f, 6.0f};
    float out[2];
    CHECK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, held, 1, BIOMED_CB_COLS, MOJOLEARN_DTYPE_F32,
                                NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, out, 1, 2, MOJOLEARN_DTYPE_F32, 0,
                                NULL) != 0, "%s: an unseen site was not refused", est);
    CHECK(strcmp(last_error(), "ValueError: The batches [3.0] are not part of the training dataset (ComBat applies "
                               "the fitted sites' parameters only; a site never seen at fit has none)") == 0,
          "%s refusal text: %s", est, last_error());
    OK(mojolearn_member_free(family, state));
}

static void smoke_biomed(void) {
    biomed_cox_tv();
    biomed_combat();
}

#endif

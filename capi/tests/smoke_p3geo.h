/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3geo.h: THE GEOSTAT FAMILY (51) FROM PLAIN C (lane N-GEO, pass 3 wave 1, 2026-12-06;
 * docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1, 7.1 row N-GEO). Included by capi_smoke.c (part `p3geo`); uses its CHECK / OK
 * / REFUSED / EXPECT_TEXT, int64_bits and digest_or_refused. Every expectation is a pinned oracle fixture of the repo
 * (checks/oracle_fixtures/geostat/<Name>.oracle, its case named beside each block: inputs as float32 bits, the
 * reference as float64 bits with the case's rtol / atol, compared as checks/native_tests/oracle_fixture.mojo
 * `_cell_ok` compares), the Python behaviour's source (file:line) or a property:
 *
 *   VariogramModel   spherical_variogram / spherical_covariance: an UNFITTED model's variogram(h) (PREDICT) and
 *                    covariance(h) (TRANSFORM) from its constructor parameters (bindings/geostat_door.mojo:350-368);
 *                    a fit (the class docstring's example, bindings/mojolearn/geostat.py:178) whose attributes agree
 *                    with each other (sill_ = psill_ + nugget_ in float32; variogram_model_parameters_ the float32 of
 *                    psill_, range_, nugget_: bindings/geostat_door.mojo:416-420), and its digest of two equal fits;
 *                    refusals: weights beside weight=True (geostat/door_run.mojo:305), a negative distance (:325),
 *                    an unknown model at construction (:123)
 *   OrdinaryKriging  spherical_global: construction with variogram_parameters, execute('points') (estimates and
 *                    variances); 'grid' gives the bits of 'points' at the grid's cells, x fastest (the same target
 *                    rows: geostat/door_run.mojo:505-515 `geo_target_rows`); moving_window: n_closest_points=8;
 *                    refusals: style 'masked' (:457), variogram_model 'linear' (:116), a variogram_parameters of two
 *                    entries (:388), n_iter_ of a model given its parameters (Python sets none:
 *                    bindings/geostat_door.mojo:603-607)
 *   SimpleKriging    known_mean: mean=3.5
 *   UniversalKriging linear_and_specified: drift_terms 'regional_linear' and 'specified' (joined by the unit
 *                    separator, the C form of a list of names), specified_drift and specified_drift_arrays
 *   OrdinaryKriging3D spherical_global
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3GEO_H
#define MOJOLEARN_SMOKE_P3GEO_H

#ifdef MOJOLEARN_EST_ORDINARYKRIGING

static float p3geo_f(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

/* the named values of one call (constructor or method keywords) */
typedef struct {
    int64_t n;
    const char *keys[24];
    int64_t kinds[24];
    double numbers[24];
    int64_t integers[24];
    const char *texts[24];
    const double *tuples[24];
} p3geo_named;

static void p3geo_put(p3geo_named *v, const char *key, int64_t kind, double number, int64_t integer, const char *text,
                      const double *tuple) {
    v->keys[v->n] = key;
    v->kinds[v->n] = kind;
    v->numbers[v->n] = number;
    v->integers[v->n] = integer;
    v->texts[v->n] = text;
    v->tuples[v->n] = tuple;
    v->n++;
}

/* a vector ARRAY (numbers 0: a vector; integers its element count) */
static void p3geo_array(p3geo_named *v, const char *key, const double *values, int64_t count) {
    p3geo_put(v, key, MOJOLEARN_VALUE_ARRAY, 0.0, count, NULL, values);
}

/* a list of numbers */
static void p3geo_numbers(p3geo_named *v, const char *key, const double *values, int64_t count) {
    p3geo_put(v, key, MOJOLEARN_VALUE_NUMBERS, 0.0, count, NULL, values);
}

static void p3geo_text(p3geo_named *v, const char *key, const char *text) {
    p3geo_put(v, key, MOJOLEARN_VALUE_TEXT, 0.0, 0, text, NULL);
}

static int64_t p3geo_new(const char *est, const p3geo_named *v, int64_t *family, int64_t *state) {
    return mojolearn_estimator_new_named(est, v->n, v->keys, v->kinds, v->numbers, v->integers, v->texts, v->tuples,
                                         family, state);
}

/* execute: PREDICT with no X, its keywords; the two outputs in a RESULT */
static int64_t p3geo_execute(int64_t family, int64_t state, const p3geo_named *v, int64_t *result) {
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, v->n, v->keys, v->kinds,
                                       v->numbers, v->integers, v->texts, v->tuples, NULL, 0, NULL, NULL, NULL, NULL,
                                       NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, result);
}

/* a float32 vector from its bits, widened (the oracle's "in" words) */
static void p3geo_widen(const uint32_t *bits, int64_t count, int64_t stride, int64_t at, double *dst) {
    for (int64_t i = 0; i < count; i++) dst[i] = (double)p3geo_f(bits[i * stride + at]);
}

/* the oracle's "out" slot (rtol bits, atol bits, then the values) against `got` (float32), as `_cell_ok` */
static void p3geo_compare(const char *what, const float *got, int64_t count, const int64_t *want) {
    double rtol = int64_bits(want[0]), atol = int64_bits(want[1]);
    for (int64_t i = 0; i < count; i++) {
        double w = int64_bits(want[2 + i]);
        double g = (double)got[i];
        CHECK(fabs(g - w) <= atol + rtol * fabs(w), "%s cell %lld: got %.9g, want %.9g (rtol %g atol %g)", what,
              (long long)i, g, w, rtol, atol);
    }
}

/* a RESULT field of `count` float32 values: read, shape checked, compared with the oracle slot */
static void p3geo_result(int64_t result, const char *name, int64_t count, const int64_t *want, const char *what,
                         float *got) {
    int64_t rows = -1, cols = -1, dtype = -1;
    OK(mojolearn_result_get(result, name, got, count * (int64_t)sizeof(float), -1, &rows, &cols, &dtype));
    CHECK(rows * (cols > 0 ? cols : 1) == count && dtype == MOJOLEARN_DTYPE_F32, "%s %s: %lld x %lld of dtype %lld, "
          "expected %lld float32", what, name, (long long)rows, (long long)cols, (long long)dtype, (long long)count);
    if (want) p3geo_compare(what, got, count, want);
}

/* a RESULT field's rank and extents: Python's shape of execute's outputs (bindings/geostat_door.mojo:697-706) */
static void p3geo_shape(int64_t result, const char *name, int64_t rank, int64_t e0, int64_t e1, int64_t e2,
                        const char *what) {
    int64_t got_rank = -1, shape[8] = {0};
    OK(mojolearn_result_shape(result, name, &got_rank, shape));
    CHECK(got_rank == rank && shape[0] == e0 && (rank < 2 || shape[1] == e1) && (rank < 3 || shape[2] == e2),
          "%s %s: rank %lld shape (%lld, %lld, %lld), Python's is rank %lld (%lld, %lld, %lld)", what, name,
          (long long)got_rank, (long long)shape[0], (long long)shape[1], (long long)shape[2], (long long)rank,
          (long long)e0, (long long)e1, (long long)e2);
}

/* the C refit (`fit(X, y)`: X n x d the data's coordinate columns, y its values) of a kriging state */
static int64_t p3geo_refit(int64_t family, int64_t state, const float *x, int64_t n, int64_t d, const float *z) {
    return mojolearn_member_fit(family, state, x, n, d, MOJOLEARN_DTYPE_F32, z, n, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* ---- VariogramModel.oracle spherical_variogram / spherical_covariance: KIND 1 (spherical), NU 1 (1.5), PSILL 1.5,
 * RANGE 2.0, NUGGET 0.1, 20 distances */
static const uint32_t P3GEO_VM_H[20] = {0u, 897988541u, 1048576000u, 1056964608u, 1065353216u, 1073733435u, 1073741824u,
    1073746018u, 1077936128u, 1089470464u, 1109393408u, 1036831949u, 1060529766u, 1068079514u, 1073217536u, 1076048691u,
    1078617702u, 1081186714u, 1082943078u, 1084227584u};
static const int64_t P3GEO_VM_VARIO[22] = {4521832792735477133, 4509644256474198645, 4591870180174331904,
    4591870261239124992, 4600513221097422848, 4604036935948697600, 4607773516257820672, 4609884576050061308,
    4609884578583150592, 4609884578583150592, 4609884578583150592, 4609884578583150592, 4609884578583150592,
    4596820762071278814, 4605990339640546032, 4608860205516549255, 4609874786057715712, 4609884578583150592,
    4609884578583150592, 4609884578583150592, 4609884578583150592, 4609884578583150592};
static const int64_t P3GEO_VM_COV[22] = {4521832792735477133, 4509644256474198645, 4609884578583150592,
    4609434213547153088, 4608174178288271360, 4606725021962862592, 4602115869219225600, 4513415500256509952, 0, 0, 0,
    0, 0, 4608927985860557668, 4604771618271014160, 4597363004823346118, 4567160195548971008, 0, 0, 0, 0, 0};

static void p3geo_variogram_case(void) {
    float h[20], got[20];
    for (int i = 0; i < 20; i++) h[i] = p3geo_f(P3GEO_VM_H[i]);
    p3geo_named v = {0};
    p3geo_text(&v, "model", "spherical");
    p3geo_put(&v, "psill", MOJOLEARN_VALUE_FLOAT, 1.5, 0, NULL, NULL);
    p3geo_put(&v, "range", MOJOLEARN_VALUE_FLOAT, 2.0, 0, NULL, NULL);
    p3geo_put(&v, "nugget", MOJOLEARN_VALUE_FLOAT, 0.1, 0, NULL, NULL);
    int64_t family = -1, state = 0;
    OK(p3geo_new(MOJOLEARN_EST_VARIOGRAMMODEL, &v, &family, &state));
    /* an unfitted model evaluates its constructor parameters (bindings/geostat_door.mojo:363-367) */
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, h, 20, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                             MOJOLEARN_DTYPE_F32, got, 20, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    p3geo_compare("VariogramModel spherical_variogram", got, 20, P3GEO_VM_VARIO);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, h, 20, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                             MOJOLEARN_DTYPE_F32, got, 20, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    p3geo_compare("VariogramModel spherical_covariance", got, 20, P3GEO_VM_COV);
    /* a negative distance (geostat/door_run.mojo:325) */
    float negative[1] = {-1.0f};
    REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, negative, 1, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                  0, NULL, 0, MOJOLEARN_DTYPE_F32, got, 1, 1, MOJOLEARN_DTYPE_F32, 0, NULL),
            "a negative distance");
    EXPECT_TEXT("ValueError: VariogramModel: distances must be non-negative");
    /* an unfitted model has no fitted attribute (Python: AttributeError) */
    float params[3];
    int64_t r = 0, c = 0, t = -1;
    REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_VARIOGRAMMODEL, state, "variogram_model_parameters_", params,
                                          (int64_t)sizeof params, -1, &r, &c, &t), "an unfitted model's parameters");
    EXPECT_TEXT("AttributeError: 'VariogramModel' object has no attribute 'variogram_model_parameters_'");
    OK(mojolearn_member_free(family, state));
    /* an unknown model (geostat/door_run.mojo:123). Python's constructor stores it and reads it at fit and at an
     * unfitted variogram / covariance (bindings/geostat_door.mojo:353, :387): the schema checks it at those stages
     * (core/schema/geostat.json model "stage": "fit", "also_stage": "unfitted_call"; audit-p3-n-geo S-A), so the
     * construction is served and the calls are refused (lane sfix-geo: this check still expected a refused NEW, the
     * contract before S-A) */
    p3geo_named bad = {0};
    p3geo_text(&bad, "model", "bogus");
    state = 0;
    OK(p3geo_new(MOJOLEARN_EST_VARIOGRAMMODEL, &bad, &family, &state));
    if (state != 0) {
        REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, h, 20, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                      NULL, 0, MOJOLEARN_DTYPE_F32, got, 20, 1, MOJOLEARN_DTYPE_F32, 0, NULL),
                "an unknown model's unfitted variogram");
        EXPECT_TEXT("ValueError: VariogramModel: unknown variogram_model 'bogus'; use 'spherical', 'exponential', "
                    "'gaussian', 'matern' or 'nugget'");
        float lags[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float sv[4] = {0.5f, 0.8f, 0.9f, 0.95f};
        REFUSED(mojolearn_member_fit(family, state, lags, 4, 1, MOJOLEARN_DTYPE_F32, sv, 4, 1, MOJOLEARN_DTYPE_F32, NULL,
                                     0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
                "an unknown model's fit");
        /* Python's fit says "VariogramModel.fit: unknown variogram_model ..." (geo_model_fit's who); the schema hook
         * (geostat/geostat_schema.mojo geo_model_hook) knows no stage and says "VariogramModel: ...": the words after
         * the name are checked (audit-p3-n-geo's recorded remaining difference) */
        CHECK(strstr(last_error(), "unknown variogram_model 'bogus'; use 'spherical', 'exponential', 'gaussian', "
                                   "'matern' or 'nugget'") != NULL,
              "an unknown model's fit refusal: %s", last_error());
        OK(mojolearn_member_free(family, state));
    }
}

/* the class docstring's example (bindings/mojolearn/geostat.py:178): exponential, four lags */
static void p3geo_variogram_fit_case(void) {
    float lags[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float sv[4] = {0.5f, 0.8f, 0.9f, 0.95f};
    char d1[65] = {0}, d2[65] = {0};
    double psill = 0, rng = 0, nugget = 0, sill = 0;
    for (int run = 0; run < 2; run++) {
        p3geo_named v = {0};
        p3geo_text(&v, "model", "exponential");
        int64_t family = -1, state = 0;
        OK(p3geo_new(MOJOLEARN_EST_VARIOGRAMMODEL, &v, &family, &state));
        OK(mojolearn_member_fit(family, state, lags, 4, 1, MOJOLEARN_DTYPE_F32, sv, 4, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        int64_t r = 0, c = 0, t = -1;
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_VARIOGRAMMODEL, state, "psill_", &psill, sizeof psill, -1, &r, &c,
                                         &t));
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_VARIOGRAMMODEL, state, "range_", &rng, sizeof rng, -1, &r, &c,
                                         &t));
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_VARIOGRAMMODEL, state, "nugget_", &nugget, sizeof nugget, -1, &r,
                                         &c, &t));
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_VARIOGRAMMODEL, state, "sill_", &sill, sizeof sill, -1, &r, &c,
                                         &t));
        float params[3] = {-1, -1, -1};
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_VARIOGRAMMODEL, state, "variogram_model_parameters_", params,
                                         (int64_t)sizeof params, -1, &r, &c, &t));
        CHECK((double)params[0] == psill && (double)params[1] == rng && (double)params[2] == nugget,
              "variogram_model_parameters_ [%g, %g, %g] against psill_ %g range_ %g nugget_ %g", params[0], params[1],
              params[2], psill, rng, nugget);
        CHECK(sill == (double)(params[0] + params[2]), "sill_ %g is not psill_ + nugget_ in float32 (%g)", sill,
              (double)(params[0] + params[2]));
        CHECK(rng > 0 && psill >= 0 && nugget >= 0, "fitted parameters psill %g range %g nugget %g", psill, rng, nugget);
        int64_t n_iter = -1;
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_VARIOGRAMMODEL, state, "n_iter_", &n_iter, sizeof n_iter, -1, &r,
                                         &c, &t));
        CHECK(n_iter >= 0, "n_iter_ %lld", (long long)n_iter);
        unsigned char converged = 2;
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_VARIOGRAMMODEL, state, "converged_", &converged,
                                         sizeof converged, -1, &r, &c, &t));
        CHECK(converged == 0 || converged == 1, "converged_ byte %d", converged);
        if (column_mode != MOJOLEARN_MODE_FAST) {
            /* served by the core's one rule (lane M-DIGEST; the conformance case says digest 1) */
            CHECK(digest_or_refused("VariogramModel", family, state, run == 0 ? d1 : d2) == 1,
                  "VariogramModel's digest is served by the core's rule");
        }
        OK(mojolearn_member_free(family, state));
    }
    CHECK(strcmp(d1, d2) == 0, "two equal VariogramModel fits give two digests: %s / %s", d1, d2);
    /* weights beside weight=True (geostat/door_run.mojo:305) */
    p3geo_named w = {0};
    p3geo_put(&w, "weight", MOJOLEARN_VALUE_BOOL, 1.0, 1, NULL, NULL);
    int64_t family = -1, state = 0;
    OK(p3geo_new(MOJOLEARN_EST_VARIOGRAMMODEL, &w, &family, &state));
    float weights[4] = {1, 1, 1, 1};
    REFUSED(mojolearn_member_fit(family, state, lags, 4, 1, MOJOLEARN_DTYPE_F32, sv, 4, 1, MOJOLEARN_DTYPE_F32, weights,
                                 4, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
            "weights beside weight=True");
    EXPECT_TEXT("ValueError: VariogramModel.fit: give weights or weight=True, not both");
    OK(mojolearn_member_free(family, state));
}

/* ---- OrdinaryKriging.oracle spherical_global: N 24, D 2, VKIND 1 (spherical), PSILL 1.5, RANGE 6.0, NUGGET 0.1,
 * exact, 9 targets */
static const uint32_t P3GEO_OK_POS[48] = {1078316592u, 1080281966u, 1089175541u, 1085513537u, 1077461934u, 1088076754u,
    1077222996u, 1087929672u, 1061447475u, 1090555439u, 1066751488u, 1089049612u, 1091465746u, 1078978545u, 1081733823u,
    1089769339u, 1088515358u, 1083435344u, 1091425950u, 1085166060u, 1083296783u, 1067357450u, 1091436478u, 1085322492u,
    1089778198u, 1092221400u, 1078523764u, 1089093452u, 1090614304u, 1090502198u, 1087820819u, 1085639392u, 1084687079u,
    1082347070u, 1080510190u, 1072368190u, 1091890593u, 1082869457u, 1086310718u, 1090612031u, 1086993314u, 1091777256u,
    1091392947u, 1089214120u, 1066770408u, 1091228363u, 1076773698u, 1064970450u};
static const uint32_t P3GEO_OK_Z[24] = {1071514612u, 1024328722u, 1076036245u, 1074237410u, 1074436462u, 1072681878u,
    3198685120u, 1075365006u, 1032018737u, 3194941269u, 1060400278u, 1058287884u, 1056550508u, 1075337441u, 1058423518u,
    1025145955u, 1059913181u, 1067194573u, 1053368678u, 1064446884u, 1066762365u, 1058178607u, 1075855748u, 1069662651u};
static const uint32_t P3GEO_OK_TG[18] = {1069970738u, 1092574302u, 1083223114u, 1092422708u, 1091646435u, 1071267774u,
    1085380033u, 1086255032u, 1065529854u, 1076646413u, 1090184454u, 1092451477u, 1077222996u, 1087929672u, 1091436478u,
    1085322492u, 1106247680u, 1106247680u};
static const int64_t P3GEO_OK_MEAN[11] = {4549091122551982776, 4554951116448834299, 4611861132184294775,
    4610345837282795610, 4599214093848656054, 4605710296323613701, 4609329989794415318, 4603427141514352464,
    4611952084135182335, 4603389247565594628, 4607675568906082667};
static const int64_t P3GEO_OK_VAR[11] = {4549091122551982776, 4552066581673074164, 4607072653284098444,
    4607268570779286754, 4607588219749381644, 4604034089610482046, 4608094317870895970, 4600661072137899844,
    4365815025647525181, 0, 4611157499681931363};

/* OrdinaryKriging.oracle moving_window: N 24, D 2, VKIND 2 (exponential), PSILL 1.0, RANGE 8.0, NUGGET 0.05, K 8 */
static const uint32_t P3GEO_MW_POS[48] = {1082170977u, 1049107616u, 1074294083u, 1088954821u, 1065476368u, 1090698210u,
    1039780956u, 1080591122u, 1076829768u, 1088067104u, 1092216599u, 1067938542u, 1088342653u, 1087475096u, 1089108308u,
    1043033376u, 1067039501u, 1079665302u, 1083786571u, 1087967565u, 1077073452u, 1092073758u, 1091398537u, 1082407689u,
    1065438451u, 1091948743u, 1089070282u, 1079649905u, 1091161026u, 1087577879u, 1074380939u, 1068431248u, 1080330277u,
    1041582034u, 1079821708u, 1084801340u, 1074495877u, 1084019517u, 1081291248u, 1076566853u, 1070264202u, 1059832119u,
    1090630589u, 1085439458u, 1081220351u, 1077507938u, 1089655560u, 1078066587u};
static const uint32_t P3GEO_MW_Z[24] = {1057070408u, 1075477190u, 1074857990u, 1055774471u, 1075312474u, 3190509458u,
    1056411649u, 3214988675u, 1069915828u, 1072936584u, 1076261779u, 1045531717u, 1074533371u, 3188964892u, 1050623452u,
    1067840333u, 1067769136u, 1073965336u, 1073295566u, 1070028639u, 1065997582u, 1012956481u, 1064009698u, 1016548053u};
static const uint32_t P3GEO_MW_TG[18] = {1086003285u, 1078776421u, 1074206913u, 1083573892u, 1073865580u, 1089022146u,
    1057487839u, 1077159648u, 1084529149u, 1071377603u, 1088375983u, 1043014670u, 1039780956u, 1080591122u, 1091398537u,
    1082407689u, 1106247680u, 1106247680u};
static const int64_t P3GEO_MW_MEAN[11] = {4543778774974864843, 4549758831294922582, 4601216347095464942,
    4610971977581308901, 4612565231088213208, 4607269038426848704, 4601555832854907611, -4616977007512582947,
    4602039869236051968, 4596540832554680320, 4607658443333887210};
static const int64_t P3GEO_MW_VAR[11] = {4543778774974864843, 4544171748251167038, 4603678921183668772,
    4597331389959755235, 4594985169033351486, 4601498073886107372, 4603652776669785928, 4599220480966344218, 0, 0,
    4609083809468326322};

/* a two-dimensional kriging object from an oracle case's data (pos n x 2, z n), variogram_parameters given */
static int64_t p3geo_krige2(const char *est, const uint32_t *pos, const uint32_t *zb, int64_t n, const char *model,
                            const double *vp, p3geo_named *extra, double *xs, double *ys, double *zs, int64_t *family,
                            int64_t *state) {
    p3geo_widen(pos, n, 2, 0, xs);
    p3geo_widen(pos, n, 2, 1, ys);
    p3geo_widen(zb, n, 1, 0, zs);
    p3geo_named v = {0};
    if (extra) v = *extra;
    p3geo_array(&v, "x", xs, n);
    p3geo_array(&v, "y", ys, n);
    p3geo_array(&v, "z", zs, n);
    p3geo_text(&v, "variogram_model", model);
    p3geo_numbers(&v, "variogram_parameters", vp, 3);
    return p3geo_new(est, &v, family, state);
}

static void p3geo_ordinary_case(void) {
    double xs[24], ys[24], zs[24], txp[9], typ[9];
    const double vp[3] = {1.5, 6.0, 0.1};
    int64_t family = -1, state = 0, result = 0;
    OK(p3geo_krige2(MOJOLEARN_EST_ORDINARYKRIGING, P3GEO_OK_POS, P3GEO_OK_Z, 24, "spherical", vp, NULL, xs, ys, zs,
                    &family, &state));
    p3geo_widen(P3GEO_OK_TG, 9, 2, 0, txp);
    p3geo_widen(P3GEO_OK_TG, 9, 2, 1, typ);
    p3geo_named e = {0};
    p3geo_text(&e, "style", "points");
    p3geo_array(&e, "xpoints", txp, 9);
    p3geo_array(&e, "ypoints", typ, 9);
    float zv[9], ss[9];
    OK(p3geo_execute(family, state, &e, &result));
    CHECK(result != 0, "OrdinaryKriging.execute kept no RESULT");
    p3geo_result(result, "zvalues", 9, P3GEO_OK_MEAN, "OrdinaryKriging spherical_global", zv);
    p3geo_result(result, "sigmasq", 9, P3GEO_OK_VAR, "OrdinaryKriging spherical_global", ss);
    p3geo_shape(result, "zvalues", 1, 9, 0, 0, "OrdinaryKriging points");
    OK(mojolearn_result_free(result));
    /* 'grid' over two target x and the first three target y: Python's (len(ypoints), len(xpoints)) = (3, 2), the
     * bits of 'points' at its cells, x fastest */
    double gx[2] = {txp[0], txp[1]}, gy[3] = {typ[0], typ[1], typ[2]};
    double px[6], py[6];
    for (int j = 0; j < 3; j++)
        for (int i = 0; i < 2; i++) {
            px[j * 2 + i] = gx[i];
            py[j * 2 + i] = gy[j];
        }
    p3geo_named g = {0};
    p3geo_text(&g, "style", "grid");
    p3geo_array(&g, "xpoints", gx, 2);
    p3geo_array(&g, "ypoints", gy, 3);
    float gz[6], gs[6], pz[6], ps[6];
    OK(p3geo_execute(family, state, &g, &result));
    p3geo_result(result, "zvalues", 6, NULL, "OrdinaryKriging grid", gz);
    p3geo_result(result, "sigmasq", 6, NULL, "OrdinaryKriging grid", gs);
    p3geo_shape(result, "zvalues", 2, 3, 2, 0, "OrdinaryKriging grid");
    p3geo_shape(result, "sigmasq", 2, 3, 2, 0, "OrdinaryKriging grid");
    OK(mojolearn_result_free(result));
    /* a grid of one row keeps Python's rank 2: (1, 2) */
    p3geo_named g1 = {0};
    p3geo_text(&g1, "style", "grid");
    p3geo_array(&g1, "xpoints", gx, 2);
    p3geo_array(&g1, "ypoints", gy, 1);
    float g1z[2];
    OK(p3geo_execute(family, state, &g1, &result));
    p3geo_result(result, "zvalues", 2, NULL, "OrdinaryKriging one-row grid", g1z);
    p3geo_shape(result, "zvalues", 2, 1, 2, 0, "OrdinaryKriging one-row grid");
    OK(mojolearn_result_free(result));
    p3geo_named p = {0};
    p3geo_text(&p, "style", "points");
    p3geo_array(&p, "xpoints", px, 6);
    p3geo_array(&p, "ypoints", py, 6);
    OK(p3geo_execute(family, state, &p, &result));
    p3geo_result(result, "zvalues", 6, NULL, "OrdinaryKriging grid as points", pz);
    p3geo_result(result, "sigmasq", 6, NULL, "OrdinaryKriging grid as points", ps);
    OK(mojolearn_result_free(result));
    CHECK(memcmp(gz, pz, sizeof gz) == 0 && memcmp(gs, ps, sizeof gs) == 0,
          "OrdinaryKriging 'grid' differs from 'points' at its cells");
    CHECK(memcmp(g1z, pz, sizeof g1z) == 0, "OrdinaryKriging one-row grid differs from its points");
    /* the data every execute reads, PyKrige's names (no anisotropy: X_ADJUSTED / Y_ADJUSTED are the data's x / y in
     * float32; Z the values as given) */
    {
        float col[24];
        int64_t r0 = 0, c0 = 0, t0 = -1;
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_ORDINARYKRIGING, state, "X_ADJUSTED", col, (int64_t)sizeof col,
                                         -1, &r0, &c0, &t0));
        for (int i = 0; i < 24; i++)
            CHECK(col[i] == p3geo_f(P3GEO_OK_POS[2 * i]), "X_ADJUSTED[%d] %g is not the data's x", i, col[i]);
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_ORDINARYKRIGING, state, "Y_ADJUSTED", col, (int64_t)sizeof col,
                                         -1, &r0, &c0, &t0));
        for (int i = 0; i < 24; i++)
            CHECK(col[i] == p3geo_f(P3GEO_OK_POS[2 * i + 1]), "Y_ADJUSTED[%d] %g is not the data's y", i, col[i]);
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_ORDINARYKRIGING, state, "Z", col, (int64_t)sizeof col, -1, &r0,
                                         &c0, &t0));
        for (int i = 0; i < 24; i++)
            CHECK(col[i] == p3geo_f(P3GEO_OK_Z[i]), "Z[%d] %g is not the data's value", i, col[i]);
    }
    /* the digest (the core's one rule, core/member_digest.mojo): a C refit on the construction's own data gives the
     * construction's digest; on other values, another one (the data is hashed through X_ADJUSTED / Y_ADJUSTED / Z).
     * A fast library has no digest (smoke_p3digest checks its words) */
    if (column_mode != MOJOLEARN_MODE_FAST) {
        char d0[65], d1[65], d2[65];
        float xy[48], zz[24];
        for (int i = 0; i < 48; i++) xy[i] = p3geo_f(P3GEO_OK_POS[i]);
        for (int i = 0; i < 24; i++) zz[i] = p3geo_f(P3GEO_OK_Z[i]);
        int64_t length = 0;
        OK(mojolearn_member_digest(family, state, d0, 65, &length));
        OK(p3geo_refit(family, state, xy, 24, 2, zz));
        OK(mojolearn_member_digest(family, state, d1, 65, &length));
        CHECK(strcmp(d0, d1) == 0, "OrdinaryKriging refit on its own data moved the digest: %s / %s", d0, d1);
        float other[24];
        memcpy(other, zz, sizeof other);
        other[0] = zz[0] + 1.0f;
        OK(p3geo_refit(family, state, xy, 24, 2, other));
        OK(mojolearn_member_digest(family, state, d2, 65, &length));
        CHECK(strcmp(d1, d2) != 0, "OrdinaryKriging refit on other values kept the digest %s", d2);
        OK(p3geo_refit(family, state, xy, 24, 2, zz));  /* back to the construction's data for the cases below */
    }
    /* the fitted attributes the door sets (bindings/geostat_door.mojo:638-642) */
    float params[3] = {-1, -1, -1};
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_ORDINARYKRIGING, state, "variogram_model_parameters", params,
                                     (int64_t)sizeof params, -1, &r, &c, &t));
    CHECK(params[0] == 1.5f && params[1] == 6.0f && params[2] == 0.1f, "variogram_model_parameters [%g, %g, %g]",
          params[0], params[1], params[2]);
    double centre = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_ORDINARYKRIGING, state, "XCENTER", &centre, sizeof centre, -1, &r, &c,
                                     &t));
    CHECK(centre == 0.0, "XCENTER %g without anisotropy", centre);
    int64_t n_iter = -1;
    REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_ORDINARYKRIGING, state, "n_iter_", &n_iter, sizeof n_iter, -1,
                                          &r, &c, &t), "n_iter_ of a model given its parameters");
    EXPECT_TEXT("AttributeError: 'OrdinaryKriging' object has no attribute 'n_iter_'");
    /* style 'masked' (geostat/door_run.mojo:457) */
    p3geo_named m = {0};
    p3geo_text(&m, "style", "masked");
    p3geo_array(&m, "xpoints", txp, 9);
    p3geo_array(&m, "ypoints", typ, 9);
    REFUSED(p3geo_execute(family, state, &m, &result), "style 'masked'");
    EXPECT_TEXT("ValueError: OrdinaryKriging.execute: style 'masked' returns masked arrays, which are not available; "
                "use 'grid' or 'points' and mask the result");
    OK(mojolearn_member_free(family, state));
    /* variogram_model 'linear' (geostat/door_run.mojo:116), at construction */
    REFUSED(p3geo_krige2(MOJOLEARN_EST_ORDINARYKRIGING, P3GEO_OK_POS, P3GEO_OK_Z, 24, "linear", vp, NULL, xs, ys, zs,
                         &family, &state), "variogram_model 'linear'");
    EXPECT_TEXT("ValueError: OrdinaryKriging: variogram_model 'linear' is unbounded or periodic and has no covariance; "
                "kriging here solves the covariance form. Use 'spherical', 'exponential', 'gaussian', 'matern' or "
                "'nugget'");
    /* variogram_parameters of two entries (geostat/door_run.mojo:388), after the experimental variogram */
    p3geo_widen(P3GEO_OK_POS, 24, 2, 0, xs);
    p3geo_widen(P3GEO_OK_POS, 24, 2, 1, ys);
    p3geo_widen(P3GEO_OK_Z, 24, 1, 0, zs);
    p3geo_named two = {0};
    p3geo_array(&two, "x", xs, 24);
    p3geo_array(&two, "y", ys, 24);
    p3geo_array(&two, "z", zs, 24);
    p3geo_numbers(&two, "variogram_parameters", vp, 2);
    REFUSED(p3geo_new(MOJOLEARN_EST_ORDINARYKRIGING, &two, &family, &state), "variogram_parameters of two entries");
    EXPECT_TEXT("ValueError: OrdinaryKriging: variogram_parameters is [psill, range, nugget] (and nu for 'matern')");
    /* a str variogram_parameters is the door's sequence of characters (bindings/geostat_door.mojo:479-488: len(), then
     * float() of each entry read): "162" is [1, 6, 2]; "1a2" refuses float('a') in Python's words */
    p3geo_named s = {0};
    p3geo_array(&s, "x", xs, 24);
    p3geo_array(&s, "y", ys, 24);
    p3geo_array(&s, "z", zs, 24);
    p3geo_text(&s, "variogram_parameters", "162");
    OK(p3geo_new(MOJOLEARN_EST_ORDINARYKRIGING, &s, &family, &state));
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_ORDINARYKRIGING, state, "variogram_model_parameters", params,
                                     (int64_t)sizeof params, -1, &r, &c, &t));
    CHECK(params[0] == 1.0f && params[1] == 6.0f && params[2] == 2.0f, "variogram_parameters '162' read as [%g, %g, %g]",
          params[0], params[1], params[2]);
    OK(mojolearn_member_free(family, state));
    s.n = 3;
    p3geo_text(&s, "variogram_parameters", "1a2");
    REFUSED(p3geo_new(MOJOLEARN_EST_ORDINARYKRIGING, &s, &family, &state), "variogram_parameters '1a2'");
    EXPECT_TEXT("ValueError: could not convert string to float: 'a'");
    /* the data's arrays admitted in admit_family's words (bindings/admitted_family_door.mojo:171-172): a scalar is
     * 0-D, a matrix 2-D with its shape */
    p3geo_named k0 = {0};
    p3geo_put(&k0, "x", MOJOLEARN_VALUE_FLOAT, 1.0, 0, NULL, NULL);
    p3geo_array(&k0, "y", ys, 24);
    p3geo_array(&k0, "z", zs, 24);
    REFUSED(p3geo_new(MOJOLEARN_EST_ORDINARYKRIGING, &k0, &family, &state), "a scalar x");
    EXPECT_TEXT("mojolearn: x must be 1-D, got 0-D shape ()");
    p3geo_named k2 = {0};
    p3geo_put(&k2, "x", MOJOLEARN_VALUE_ARRAY, 2.0, 24, NULL, xs);
    p3geo_array(&k2, "y", ys, 12);
    p3geo_array(&k2, "z", zs, 12);
    REFUSED(p3geo_new(MOJOLEARN_EST_ORDINARYKRIGING, &k2, &family, &state), "a 2-D x");
    EXPECT_TEXT("mojolearn: x must be 1-D, got 2-D shape (12, 2)");
}

static void p3geo_moving_window_case(void) {
    double xs[24], ys[24], zs[24], txp[9], typ[9];
    const double vp[3] = {1.0, 8.0, 0.05};
    int64_t family = -1, state = 0, result = 0;
    OK(p3geo_krige2(MOJOLEARN_EST_ORDINARYKRIGING, P3GEO_MW_POS, P3GEO_MW_Z, 24, "exponential", vp, NULL, xs, ys, zs,
                    &family, &state));
    p3geo_widen(P3GEO_MW_TG, 9, 2, 0, txp);
    p3geo_widen(P3GEO_MW_TG, 9, 2, 1, typ);
    p3geo_named e = {0};
    p3geo_text(&e, "style", "points");
    p3geo_array(&e, "xpoints", txp, 9);
    p3geo_array(&e, "ypoints", typ, 9);
    p3geo_put(&e, "n_closest_points", MOJOLEARN_VALUE_INT, 8.0, 8, NULL, NULL);
    float zv[9], ss[9];
    OK(p3geo_execute(family, state, &e, &result));
    p3geo_result(result, "zvalues", 9, P3GEO_MW_MEAN, "OrdinaryKriging moving_window", zv);
    p3geo_result(result, "sigmasq", 9, P3GEO_MW_VAR, "OrdinaryKriging moving_window", ss);
    OK(mojolearn_result_free(result));
    OK(mojolearn_member_free(family, state));
}

/* ---- SimpleKriging.oracle known_mean: N 24, D 2, VKIND 2 (exponential), PSILL 1.0, RANGE 8.0, NUGGET 0.05,
 * MEAN 3.5 */
static const uint32_t P3GEO_SK_POS[48] = {1087663659u, 1090687757u, 1090843406u, 1078388745u, 1076672183u, 1092226430u,
    1091965756u, 1087442557u, 1078497191u, 1087911392u, 1090709052u, 1076752864u, 1084997011u, 1076596636u, 1070673990u,
    1046755256u, 1089636656u, 1090540632u, 1071300322u, 1081413587u, 1063371421u, 1081521648u, 1074978674u, 1076827661u,
    1057451064u, 1083578273u, 1032174491u, 1076608907u, 1075798760u, 1080550160u, 1077882035u, 1070510361u, 1086832281u,
    1087347624u, 1067016105u, 1091562885u, 1092028141u, 1086293665u, 1085775956u, 1092015952u, 1082590831u, 1091228707u,
    1077452385u, 1080503414u, 1075306964u, 1076515879u, 1091278120u, 1068296156u};
static const uint32_t P3GEO_SK_Z[24] = {1082875286u, 1079521509u, 1087664554u, 1082824597u, 1085653629u, 1078226647u,
    1081334201u, 1082816535u, 1081745169u, 1084172824u, 1083466810u, 1084345791u, 1083115989u, 1082131586u, 1084648016u,
    1084158192u, 1082870809u, 1086657769u, 1083100659u, 1084969164u, 1085980537u, 1084434729u, 1083747478u, 1078018070u};
static const uint32_t P3GEO_SK_TG[18] = {1091231825u, 1089677955u, 1090702646u, 1088558341u, 1090587032u, 1078583696u,
    1088626257u, 1089514641u, 1086878708u, 1089107975u, 1063585256u, 1034593950u, 1091965756u, 1087442557u, 1074978674u,
    1076827661u, 1106247680u, 1106247680u};
static const int64_t P3GEO_SK_MEAN[11] = {4549409000841776071, 4561897520661314182, 4616249402066163882,
    4616296151897411241, 4614765230788449287, 4616357968477834140, 4616710298783433086, 4616341130491472604,
    4616562295051386880, 4617378979861495808, 4615063751611646719};
static const int64_t P3GEO_SK_VAR[11] = {4549409000841776071, 4549672849683023352, 4602716060614535087,
    4602259203673364756, 4597335649901741472, 4599944787818256158, 4600538562370283450, 4602553288044252658,
    4372995238176751616, 0, 4607407598784275642};

static void p3geo_simple_case(void) {
    double xs[24], ys[24], zs[24], txp[9], typ[9];
    const double vp[3] = {1.0, 8.0, 0.05};
    int64_t family = -1, state = 0, result = 0;
    p3geo_named extra = {0};
    p3geo_put(&extra, "mean", MOJOLEARN_VALUE_FLOAT, 3.5, 0, NULL, NULL);
    OK(p3geo_krige2(MOJOLEARN_EST_SIMPLEKRIGING, P3GEO_SK_POS, P3GEO_SK_Z, 24, "exponential", vp, &extra, xs, ys, zs,
                    &family, &state));
    p3geo_widen(P3GEO_SK_TG, 9, 2, 0, txp);
    p3geo_widen(P3GEO_SK_TG, 9, 2, 1, typ);
    p3geo_named e = {0};
    p3geo_text(&e, "style", "points");
    p3geo_array(&e, "xpoints", txp, 9);
    p3geo_array(&e, "ypoints", typ, 9);
    float zv[9], ss[9];
    OK(p3geo_execute(family, state, &e, &result));
    p3geo_result(result, "zvalues", 9, P3GEO_SK_MEAN, "SimpleKriging known_mean", zv);
    p3geo_result(result, "sigmasq", 9, P3GEO_SK_VAR, "SimpleKriging known_mean", ss);
    OK(mojolearn_result_free(result));
    /* Z: the values as given, not the z - mean the kriging works on */
    float col[24];
    int64_t r0 = 0, c0 = 0, t0 = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_SIMPLEKRIGING, state, "Z", col, (int64_t)sizeof col, -1, &r0, &c0,
                                     &t0));
    for (int i = 0; i < 24; i++)
        CHECK(col[i] == p3geo_f(P3GEO_SK_Z[i]), "SimpleKriging Z[%d] %g is not the value given", i, col[i]);
    OK(mojolearn_member_free(family, state));
}

/* ---- UniversalKriging.oracle linear_and_specified: N 24, D 2, VKIND 2 (exponential), PSILL 0.5, RANGE 8.0,
 * NUGGET 0.05, regional linear and one specified drift */
static const uint32_t P3GEO_UK_POS[48] = {1081577524u, 1092474389u, 1079695844u, 1084451018u, 1066684848u, 1077116581u,
    1075833167u, 1091916062u, 1091486881u, 1042942675u, 1084950080u, 1089030213u, 1035919307u, 1091985078u, 1076218703u,
    1087078717u, 1057002082u, 1083454037u, 1073225606u, 1088133208u, 1076631951u, 1081402277u, 1088425704u, 1088009851u,
    1086191385u, 1083917032u, 1060231917u, 1079223021u, 1080353998u, 1083039615u, 1083954964u, 1090027180u, 1070621529u,
    1091088319u, 1078892162u, 1076050069u, 1076988489u, 1069082015u, 1083502713u, 1078361060u, 1091271884u, 1068623934u,
    1050740797u, 1091966482u, 1087042836u, 1092044469u, 1074439702u, 1084068234u};
static const uint32_t P3GEO_UK_Z[24] = {1075620053u, 1073659506u, 1065952288u, 1078224240u, 3213773236u, 1070782570u,
    1073699051u, 1076057753u, 1066494091u, 1074930237u, 1072398413u, 1055709894u, 1059694970u, 1064369813u, 1071558999u,
    1073054710u, 1076607308u, 1066286140u, 1067270640u, 1063919543u, 3209829759u, 1075084309u, 1067532620u, 1074572430u};
static const uint32_t P3GEO_UK_TG[18] = {1068551471u, 1089965428u, 1057992060u, 1084864121u, 1087395609u, 1077014633u,
    1087263428u, 1061072744u, 1084374214u, 1087169491u, 1075174696u, 1087943501u, 1075833167u, 1091916062u, 1088425704u,
    1088009851u, 1106247680u, 1106247680u};
static const uint32_t P3GEO_UK_SPEC[24] = {1061525869u, 1046434702u, 3194634349u, 3214317766u, 3198948698u, 1057320011u,
    3213985991u, 1072983452u, 1040749288u, 3206687640u, 3197087836u, 1075102566u, 1061916995u, 1074009730u, 3204420478u,
    3206265934u, 1067935448u, 3216980782u, 1042235303u, 1039335042u, 1063574588u, 3214391719u, 3211430102u, 3193802603u};
static const uint32_t P3GEO_UK_SPEC_T[9] = {1045580537u, 3209560265u, 1057386349u, 3212756734u, 1067343844u,
    3205917149u, 1067205759u, 1057988367u, 3213195570u};
static const int64_t P3GEO_UK_MEAN[11] = {4546151566527165268, 4553640000950293712, 4612627600523628678,
    4610026436773198616, 4595127914551646850, -4625981521460376288, 4609418088886777034, 4612615806277115907,
    4614052126809177313, 4602242757135257430, 4604865942826136395};
static const int64_t P3GEO_UK_VAR[11] = {4546151566527165268, 4542300281113565303, 4597775272792380481,
    4598333685491512781, 4600472468437603814, 4602078945889623820, 4598452123472347152, 4595261143712551564,
    4588583960723515975, 4584718098146571337, 4623911377013251298};

static void p3geo_universal_case(void) {
    double xs[24], ys[24], zs[24], spec[24], spec_t[9], txp[9], typ[9];
    const double vp[3] = {0.5, 8.0, 0.05};
    int64_t family = -1, state = 0, result = 0;
    p3geo_widen(P3GEO_UK_SPEC, 24, 1, 0, spec);
    p3geo_widen(P3GEO_UK_SPEC_T, 9, 1, 0, spec_t);
    p3geo_named extra = {0};
    p3geo_text(&extra, "drift_terms", "regional_linear\x1fspecified");
    p3geo_array(&extra, "specified_drift", spec, 24);
    OK(p3geo_krige2(MOJOLEARN_EST_UNIVERSALKRIGING, P3GEO_UK_POS, P3GEO_UK_Z, 24, "exponential", vp, &extra, xs, ys, zs,
                    &family, &state));
    p3geo_widen(P3GEO_UK_TG, 9, 2, 0, txp);
    p3geo_widen(P3GEO_UK_TG, 9, 2, 1, typ);
    p3geo_named e = {0};
    p3geo_text(&e, "style", "points");
    p3geo_array(&e, "xpoints", txp, 9);
    p3geo_array(&e, "ypoints", typ, 9);
    p3geo_array(&e, "specified_drift_arrays", spec_t, 9);
    float zv[9], ss[9];
    OK(p3geo_execute(family, state, &e, &result));
    p3geo_result(result, "zvalues", 9, P3GEO_UK_MEAN, "UniversalKriging linear_and_specified", zv);
    p3geo_result(result, "sigmasq", 9, P3GEO_UK_VAR, "UniversalKriging linear_and_specified", ss);
    OK(mojolearn_result_free(result));
    /* the specified drift's values at the targets left out (geostat/door_run.mojo:520) */
    p3geo_named no_spec = {0};
    p3geo_text(&no_spec, "style", "points");
    p3geo_array(&no_spec, "xpoints", txp, 9);
    p3geo_array(&no_spec, "ypoints", typ, 9);
    REFUSED(p3geo_execute(family, state, &no_spec, &result), "no specified_drift_arrays");
    EXPECT_TEXT("ValueError: UniversalKriging.execute: give one specified_drift_arrays entry per specified drift (1)");
    OK(mojolearn_member_free(family, state));
}

/* ---- OrdinaryKriging3D.oracle spherical_global: N 24, D 3, VKIND 1 (spherical), PSILL 1.5, RANGE 6.0,
 * NUGGET 0.1 */
static const uint32_t P3GEO_3D_POS[72] = {1081676685u, 1088901699u, 1087294417u, 1074280681u, 1087341721u, 1075933196u,
    1091893321u, 1088914322u, 1092341783u, 1092176333u, 1084302539u, 1077633804u, 1089965421u, 1092206239u, 1091106939u,
    1083760705u, 1092130288u, 1065669872u, 1076384568u, 1088839458u, 1091362848u, 1075459849u, 1091986516u, 1091335094u,
    1053856099u, 1043898647u, 1088790476u, 1085383194u, 1083931217u, 1089309392u, 1063062154u, 1090674477u, 1080710696u,
    1077779730u, 1092061913u, 1086149501u, 1058784728u, 1044980752u, 1092260107u, 1090140833u, 1090735396u, 1089458437u,
    1077446711u, 1080851515u, 1087869367u, 1084264572u, 1091990703u, 1089063515u, 1088570360u, 1076582093u, 1086333444u,
    1091001188u, 1069047390u, 1073642199u, 1075699054u, 1088429184u, 1077224076u, 1091495058u, 1055638355u, 1088616172u,
    1003837828u, 1079172790u, 1072761847u, 1071126672u, 1066095476u, 1074855859u, 1092483012u, 1092018686u, 1092389994u,
    1092382821u, 1075600277u, 1053456173u};
static const uint32_t P3GEO_3D_VAL[24] = {1073070057u, 1073999256u, 1055811868u, 1052839665u, 1061198198u, 1073007460u,
    1075225418u, 1076568496u, 1047415103u, 1059283485u, 1075740571u, 1079705126u, 1057169448u, 1058408296u, 1072233181u,
    1073806538u, 3200076646u, 3204063884u, 1074470930u, 3209549560u, 1054809181u, 1062193628u, 1068645198u, 1001049929u};
static const uint32_t P3GEO_3D_TG[27] = {1090693315u, 1087769110u, 1087482736u, 1080132789u, 1088323342u, 1091209787u,
    1064251295u, 1087104032u, 1083537103u, 1089960615u, 1087993456u, 1079097541u, 1082429168u, 1086631446u, 1074633504u,
    1082488602u, 1086461036u, 1084811900u, 1092176333u, 1084302539u, 1077633804u, 1077779730u, 1092061913u, 1086149501u,
    1106247680u, 1106247680u, 1106247680u};
static const int64_t P3GEO_3D_MEAN[11] = {4537801410724455603, 4545770645921756923, 4602207247000014932,
    4611669600885878140, 4611518615952869527, 4605766718339827958, 4609641944497560749, 4609692106245878719,
    4600464257262288897, 4614887541810659330, 4606993201421316953};
static const int64_t P3GEO_3D_VAR[11] = {4537801410724455603, 4540868973233878774, 4607479124426682922,
    4604255233440921964, 4607574468863850210, 4608919399543153466, 4607881209646242013, 4606762975623904620,
    4363242980407155139, 0, 4610450514401357539};

static void p3geo_ordinary3d_case(void) {
    double xs[24], ys[24], zs[24], vs[24], tx[9], ty[9], tz[9];
    const double vp[3] = {1.5, 6.0, 0.1};
    p3geo_widen(P3GEO_3D_POS, 24, 3, 0, xs);
    p3geo_widen(P3GEO_3D_POS, 24, 3, 1, ys);
    p3geo_widen(P3GEO_3D_POS, 24, 3, 2, zs);
    p3geo_widen(P3GEO_3D_VAL, 24, 1, 0, vs);
    p3geo_named v = {0};
    p3geo_array(&v, "x", xs, 24);
    p3geo_array(&v, "y", ys, 24);
    p3geo_array(&v, "z", zs, 24);
    p3geo_array(&v, "val", vs, 24);
    p3geo_text(&v, "variogram_model", "spherical");
    p3geo_numbers(&v, "variogram_parameters", vp, 3);
    int64_t family = -1, state = 0, result = 0;
    OK(p3geo_new(MOJOLEARN_EST_ORDINARYKRIGING3D, &v, &family, &state));
    p3geo_widen(P3GEO_3D_TG, 9, 3, 0, tx);
    p3geo_widen(P3GEO_3D_TG, 9, 3, 1, ty);
    p3geo_widen(P3GEO_3D_TG, 9, 3, 2, tz);
    p3geo_named e = {0};
    p3geo_text(&e, "style", "points");
    p3geo_array(&e, "xpoints", tx, 9);
    p3geo_array(&e, "ypoints", ty, 9);
    p3geo_array(&e, "zpoints", tz, 9);
    float kv[9], ss[9];
    OK(p3geo_execute(family, state, &e, &result));
    p3geo_result(result, "kvalues", 9, P3GEO_3D_MEAN, "OrdinaryKriging3D spherical_global", kv);
    p3geo_result(result, "sigmasq", 9, P3GEO_3D_VAR, "OrdinaryKriging3D spherical_global", ss);
    OK(mojolearn_result_free(result));
    /* 'grid' of 2 x, 3 y and 1 z: Python's (len(zpoints), len(ypoints), len(xpoints)) = (1, 3, 2), rank 3, the bits of
     * 'points' at its cells, x fastest (geostat/door_run.mojo:505-515) */
    double gx[2] = {tx[0], tx[1]}, gy[3] = {ty[0], ty[1], ty[2]}, gz1[1] = {tz[0]};
    double px[6], py[6], pz[6];
    for (int j = 0; j < 3; j++)
        for (int i = 0; i < 2; i++) {
            px[j * 2 + i] = gx[i];
            py[j * 2 + i] = gy[j];
            pz[j * 2 + i] = gz1[0];
        }
    p3geo_named g = {0};
    p3geo_text(&g, "style", "grid");
    p3geo_array(&g, "xpoints", gx, 2);
    p3geo_array(&g, "ypoints", gy, 3);
    p3geo_array(&g, "zpoints", gz1, 1);
    float gk[6], gks[6], pk[6], pks[6];
    OK(p3geo_execute(family, state, &g, &result));
    p3geo_result(result, "kvalues", 6, NULL, "OrdinaryKriging3D grid", gk);
    p3geo_result(result, "sigmasq", 6, NULL, "OrdinaryKriging3D grid", gks);
    p3geo_shape(result, "kvalues", 3, 1, 3, 2, "OrdinaryKriging3D grid");
    p3geo_shape(result, "sigmasq", 3, 1, 3, 2, "OrdinaryKriging3D grid");
    OK(mojolearn_result_free(result));
    p3geo_named p = {0};
    p3geo_text(&p, "style", "points");
    p3geo_array(&p, "xpoints", px, 6);
    p3geo_array(&p, "ypoints", py, 6);
    p3geo_array(&p, "zpoints", pz, 6);
    OK(p3geo_execute(family, state, &p, &result));
    p3geo_result(result, "kvalues", 6, NULL, "OrdinaryKriging3D grid as points", pk);
    p3geo_result(result, "sigmasq", 6, NULL, "OrdinaryKriging3D grid as points", pks);
    OK(mojolearn_result_free(result));
    CHECK(memcmp(gk, pk, sizeof gk) == 0 && memcmp(gks, pks, sizeof gks) == 0,
          "OrdinaryKriging3D 'grid' differs from 'points' at its cells");
    /* VALUES: the data's values as given */
    float col[24];
    int64_t r0 = 0, c0 = 0, t0 = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_ORDINARYKRIGING3D, state, "VALUES", col, (int64_t)sizeof col, -1, &r0,
                                     &c0, &t0));
    for (int i = 0; i < 24; i++)
        CHECK(col[i] == p3geo_f(P3GEO_3D_VAL[i]), "OrdinaryKriging3D VALUES[%d] %g is not the data's value", i, col[i]);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_ORDINARYKRIGING3D, state, "Z_ADJUSTED", col, (int64_t)sizeof col, -1,
                                     &r0, &c0, &t0));
    for (int i = 0; i < 24; i++)
        CHECK(col[i] == p3geo_f(P3GEO_3D_POS[3 * i + 2]), "OrdinaryKriging3D Z_ADJUSTED[%d] %g is not the data's z", i,
              col[i]);
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3geo(void) {
    p3geo_variogram_case();
    p3geo_variogram_fit_case();
    p3geo_ordinary_case();
    p3geo_moving_window_case();
    p3geo_simple_case();
    p3geo_universal_case();
    p3geo_ordinary3d_case();
}

#else

static void smoke_p3geo(void) {
    /* lane AUDIT-W2-CAPI: core/schema/geostat.json is in the tree and family 51 is routed, so a header without it is
       stale: a FAIL (the part never passes having run nothing) */
    CHECK(0, "p3geo: no OrdinaryKriging in capi/mojolearn_estimators.h: regenerate (tools/ops/gen_member_schema.py)");
}

#endif /* MOJOLEARN_EST_ORDINARYKRIGING */

#endif /* MOJOLEARN_SMOKE_P3GEO_H */

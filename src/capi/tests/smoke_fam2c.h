/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_fam2c.h: THE TREE FAMILIES FROM PLAIN C (lane fam2-c, family wave pass 2, 2026-12-06). Included by
 * capi/tests/capi_smoke.c after its helpers (it uses OK, CHECK, last_error and the conformance arrays of
 * conformance.h; put the include just before `int main`), and run by `smoke_fam2c()` from main, after devices_case.
 *
 * Lane csmoke2-a (2026-12-09): the member checks moved to member_cases_csmoke_a.json as data (fam2c_*; C recoverable
 * at 830ccb6d3b). Lane conv-a (2026-12-09): the checks that waited on version 2 moved to member_cases_conv_a.json
 * (fam2c_*: DARTClassifier's score = the accuracy of its own predict, the regressors' group order,
 * IsolationForest's decision_function = score_samples - offset_; C recoverable at 5962180d95). What stays here:
 *   - the C interface's route and capability entries: the four tree families route on this library's column and serve
 *     exactly its device;
 *   - FORM NEEDED (conv-a RESULT): IsolationForest's predict = -1 where decision_function < 0, else 1 (a sign
 *     relation between two outputs: no version-2 token).
 */

#define FAM2C_N MOJOLEARN_CONFORMANCE_ROWS
#define FAM2C_D MOJOLEARN_CONFORMANCE_COLS

static int64_t fam2c_column_device = -1, fam2c_column_mode = -1;

/* op over the fixture's rows into dst (FAM2C_N x cols of dtype) */
static int64_t fam2c_apply(int64_t family, int64_t state, int64_t op, void *dst, int64_t cols, int64_t dtype) {
    return mojolearn_member_call(family, state, op, MOJOLEARN_CONFORMANCE_X, FAM2C_N, FAM2C_D, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, 0, NULL, 0, 0, dst, FAM2C_N, cols, dtype, 0, NULL);
}

static void fam2c_routes(void) {
    /* the four tree families of these rows, on either column (Gbdt moved to core/member_route_rows_p3gbdt.mojo with lane
       M-GBDT: routed on both columns, its cases in smoke_p3gbdt.h) */
    const int64_t families[4] = {MOJOLEARN_FAMILY_TREE, MOJOLEARN_FAMILY_EXTRA_TREES, MOJOLEARN_FAMILY_DART,
                                 MOJOLEARN_FAMILY_ISOLATION_FOREST};
    int routed = 4;
    for (int f = 0; f < routed; f++) {
        OK(mojolearn_member_route_check(families[f], MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
        OK(mojolearn_member_route_check(families[f], fam2c_column_device, fam2c_column_mode));
        int64_t devices = -1, modes = -1;
        OK(mojolearn_member_capabilities(families[f], 0, NULL, &devices, &modes));
        CHECK(devices == ((int64_t)1 << fam2c_column_device), "family %lld devices mask %lld", (long long)families[f],
              (long long)devices);
        CHECK((modes & ((int64_t)1 << fam2c_column_mode)) != 0, "family %lld modes mask %lld", (long long)families[f],
              (long long)modes);
    }
}

/* FORM NEEDED: IsolationForest(n_estimators=10, random_state=0): predict is -1 where decision_function < 0, else 1 */
static void fam2c_iforest_sign(void) {
    const char *est = MOJOLEARN_EST_ISOLATIONFOREST;
    const char *k[2] = {"n_estimators", "random_state"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[2] = {10, 0};
    double nn[2] = {0, 0};
    int64_t family = -1, state = 0;
    int32_t fitted[FAM2C_N], labels[FAM2C_N];
    double decision[FAM2C_N];
    OK(mojolearn_estimator_new_named(est, 2, k, kk, nn, ii, NULL, NULL, &family, &state));
    if (state == 0) return;
    OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, FAM2C_N, FAM2C_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                            MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_PREDICT, fitted,
                            FAM2C_N, 1, MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(fam2c_apply(family, state, MOJOLEARN_OP_DECISION, decision, 1, MOJOLEARN_DTYPE_F64));
    OK(fam2c_apply(family, state, MOJOLEARN_OP_PREDICT, labels, 1, MOJOLEARN_DTYPE_I32));
    for (int i = 0; i < FAM2C_N; i++)
        CHECK(labels[i] == (decision[i] < 0.0 ? -1 : 1), "IsolationForest.predict[%d] %d, decision %g", i,
              (int)labels[i], decision[i]);
    OK(mojolearn_member_free(family, state));
}

static void smoke_fam2c(void) {
    int64_t vendor = -1;
    OK(mojolearn_core_column(&fam2c_column_device, &vendor, &fam2c_column_mode));
    fam2c_routes();
    fam2c_iforest_sign();
}

/* SPDX-License-Identifier: Apache-2.0
 *
 * capi_smoke.c: THE CORE FROM PLAIN C (lane CAPI, 2026-12-05). No Python, no Mojo in this program: it links
 * build/capi/libmojolearn_core (tools/ops/capi_build.sh) and calls the flat API of capi/mojolearn_core.h.
 *
 *   StandardScaler  fit + transform of the 8 x 3 fixture of core/tests/core_member_smoke.mojo, checked against
 *                   the float64 oracle (mean, population std) computed here, as that test does.
 *   KMeans          fit + predict + centers on the smoke test's two groups of 6 rows (params n_clusters 2,
 *                   k-means++, n_init 1, max_iter 300, tol 1e-4, seed 7, euclidean, oversampling 2): the groups
 *                   split, the two query rows follow them, the centers are the group means.
 *   LinearRegression  fit + predict + coefficients on an exact system y = 1 + 2 x0 - 3 x1 (6 rows).
 *   (Ridge alpha 1 without intercept, MinMaxScaler's feature_range: member cases of member_cases_proof.json)
 *   RandomForestClassifier  the library's constructor defaults with 10 trees, on 20 rows split by x0 >= 10;
 *                   predicts the two extremes.
 * Also: KMeans fit_predict (fit_output), fitted shapes, a LinearRegression save (export by index) and restore
 * (import) that predicts the same, and the admission's NaN refusal in the Python door's words.
 * Each family also exercises one refusal (a wrong column count) and checks that the error text arrives;
 * an unrouted family is refused at NEW with its text. named_case makes the schema estimators BY NAME
 * (mojolearn_estimator_new_named) and checks one refusal text per estimator against the Python door's words.
 * schema_case (ABI 5): the schema hash; methods and attributes by name (one attribute read per estimator, the
 * refusals of an unknown name, an unfitted state, a short buffer and another kind's state); exact integers (a
 * forest random_state of 2**53 + 1 fits; a KMeans n_clusters of 2**53 + 1 and of 0 are refused at fit).
 * core_admit_case (ABI 6, lane CORE-ADMIT): numeric class labels encoded by the core (float64 and int64; classes_,
 * labels predicted and scored, an unseen label a miss, the target checks' words), the fit keyword
 * feature_importances (and an unknown keyword's words), float64 weights and float64 / column-major outputs equal to
 * the float32 ones, a multi-target Ridge (predict width, intercept_ per target), the KMeans check order, an exact
 * max_features count.
 * devices_case / column_conformance_case (ABI 7, lane CAPI-DEVICES): the loaded library's column (mojolearn_core_column), the
 * device and numeric-mode rule (the other column refused in words; fast on an identical library answered, on every platform),
 * the devices / modes of mojolearn_member_capabilities, the fitted digest (64 hex digits, two equal fits one digest,
 * printed per estimator for a cross-column comparison; its refusals). Every member is made with MOJOLEARN_DEVICE_DEFAULT,
 * so the smoke linked against a GPU library runs every case on that GPU (tools/ops/capi_smoke.sh --target --mode).
 *
 *   bash tools/ops/capi_build.sh && bash tools/ops/capi_smoke.sh      (prints capi_smoke: PASS)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mojolearn_core.h"
/* lane thin2-core: the estimator cases are READ from capi/tests/conformance.cases at startup (conformance_load.h; the
   generated conformance.h is deleted). A case passes only when the library's answer equals the record's: a refusal by
   its exact text (strcmp), a fit / digest / device / mode answer as the record states it; a sabotaged copy named by
   $MOJOLEARN_CASES with one expected text altered fails the run. */
#include "conformance_load.h"

static int failures = 0;

#define CHECK(cond, ...)                                                                    \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            fflush(stdout); /* stdout is block-buffered in a pipe: never split its line */  \
            fprintf(stderr, "capi_smoke: FAIL %s:%d: ", __FILE__, __LINE__);                \
            fprintf(stderr, __VA_ARGS__);                                                   \
            fprintf(stderr, "\n");                                                          \
            failures++;                                                                     \
        }                                                                                   \
    } while (0)

static const char *last_error(void) {
    static char text[2048];
    mojolearn_core_last_error(text, (int64_t)sizeof text);
    return text;
}

/* a call that must succeed: on a refusal print its text and count it */
#define OK(call)                                                                            \
    do {                                                                                    \
        int64_t rc_ = (call);                                                               \
        CHECK(rc_ == 0, "%s returned %lld: %s", #call, (long long)rc_, last_error());       \
    } while (0)

/* a call that must be refused with a nonempty error text */
#define REFUSED(call, what)                                                                 \
    do {                                                                                    \
        int64_t rc_ = (call);                                                               \
        int64_t len_ = mojolearn_core_last_error(NULL, 0);                                  \
        CHECK(rc_ != 0, "%s was not refused (%s)", #call, what);                            \
        CHECK(len_ > 0, "%s: refused with no error text (%s)", #call, what);                \
        if (rc_ != 0) printf("capi_smoke: refused as expected (%s): %s\n", what, last_error()); \
    } while (0)

static double int64_bits(int64_t v) {
    double d;
    memcpy(&d, &v, sizeof d);
    return d;
}

/* ---- StandardScaler */

enum { SN = 8, SD = 3 };

static void scaler_case(void) {
    float x[SN * SD], dst[SN * SD];
    for (int i = 0; i < SN; i++) {
        x[i * SD] = (float)i * 0.5f;
        x[i * SD + 1] = (float)((i * 3) % 5) - 2.0f;
        x[i * SD + 2] = 10.0f + (float)((i % 2) * 4);
    }
    double params[6] = {0.0, 1.0, 1.0, 0.0, 0.0, 1.0};
    int64_t state = 0;
    OK(mojolearn_member_new(MOJOLEARN_FAMILY_SCALER, params, 6, MOJOLEARN_DEVICE_DEFAULT, &state));
    if (state == 0) return;
    OK(mojolearn_member_fit(MOJOLEARN_FAMILY_SCALER, state, x, SN, SD, MOJOLEARN_DTYPE_F32,
                            NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t cols = -1, dtype = -2;
    int64_t out_rows = -1;
    OK(mojolearn_member_outputs(MOJOLEARN_FAMILY_SCALER, state, MOJOLEARN_OP_TRANSFORM, 0, SN, SD, 0, &out_rows, &cols,
                                &dtype));
    CHECK(cols == SD, "StandardScaler transform width %lld", (long long)cols);
    /* the two-call protocol (lane P3-W1B): a row-wise output has the call's rows */
    CHECK(out_rows == SN, "StandardScaler transform rows %lld (expected the call's %d)", (long long)out_rows, SN);
    OK(mojolearn_member_call(MOJOLEARN_FAMILY_SCALER, state, MOJOLEARN_OP_TRANSFORM, x, SN, SD, MOJOLEARN_DTYPE_F32,
                             NULL, 0, 0, 0, NULL, 0, 0, dst, SN, SD, MOJOLEARN_DTYPE_F32, 0, NULL));
    for (int j = 0; j < SD; j++) {
        double mean = 0.0, var = 0.0;
        for (int i = 0; i < SN; i++) mean += x[i * SD + j];
        mean /= SN;
        for (int i = 0; i < SN; i++) var += (x[i * SD + j] - mean) * (x[i * SD + j] - mean);
        double sd = sqrt(var / SN);
        for (int i = 0; i < SN; i++) {
            double want = (x[i * SD + j] - mean) / sd, got = dst[i * SD + j];
            CHECK(fabs(got - want) <= 1e-5 + 1e-5 * fabs(want), "StandardScaler [%d,%d] %g expected %g", i, j, got, want);
        }
    }
    REFUSED(mojolearn_member_call(MOJOLEARN_FAMILY_SCALER, state, MOJOLEARN_OP_TRANSFORM, x, SN, SD - 1,
                                  MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, dst, SN, SD - 1, MOJOLEARN_DTYPE_F32, 0, NULL),
            "StandardScaler transform with 2 columns after a 3-column fit");
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_SCALER, state));
    REFUSED(mojolearn_member_call(MOJOLEARN_FAMILY_SCALER, state, MOJOLEARN_OP_TRANSFORM, x, SN, SD,
                                  MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, dst, SN, SD, MOJOLEARN_DTYPE_F32, 0, NULL),
            "a freed StandardScaler state");
}

/* ---- KMeans */

enum { KG = 6, KD = 3, KK = 2 };

static void kmeans_case(void) {
    enum { rows = 2 * KG };
    float x[rows * KD];
    for (int g = 0; g < 2; g++)
        for (int i = 0; i < KG; i++)
            for (int j = 0; j < KD; j++)
                x[(g * KG + i) * KD + j] = (float)(g * 10) + (float)(((i + j) % 3) - 1) * 0.25f;
    double params[8] = {KK, 0.0, 1.0, 300.0, 1e-4, int64_bits(7), 0.0, 2.0};
    int64_t state = 0;
    OK(mojolearn_member_new(MOJOLEARN_FAMILY_KMEANS, params, 8, MOJOLEARN_DEVICE_DEFAULT, &state));
    if (state == 0) return;
    int32_t labels[rows];
    for (int i = 0; i < rows; i++) labels[i] = -1;
    /* fit_predict: the training labels written by the fit itself (fit_output PREDICT) */
    OK(mojolearn_member_fit(MOJOLEARN_FAMILY_KMEANS, state, x, rows, KD, MOJOLEARN_DTYPE_F32,
                            NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_PREDICT, labels, rows, 1, MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int32_t first = labels[0], second = labels[KG];
    CHECK(first != second && (first == 0 || first == 1) && (second == 0 || second == 1),
          "KMeans labels of the two groups: %d, %d", first, second);
    for (int i = 0; i < rows; i++)
        CHECK(labels[i] == (i < KG ? first : second), "KMeans label of row %d: %d", i, labels[i]);
    float query[2 * KD] = {9.5f, 10.25f, 10.0f, 0.25f, -0.5f, 0.0f};
    int32_t predicted[2] = {-1, -1};
    OK(mojolearn_member_call(MOJOLEARN_FAMILY_KMEANS, state, MOJOLEARN_OP_PREDICT, query, 2, KD, MOJOLEARN_DTYPE_F32,
                             NULL, 0, 0, 0, NULL, 0, 0, predicted, 2, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
    CHECK(predicted[0] == second && predicted[1] == first, "KMeans predict: %d, %d", predicted[0], predicted[1]);
    /* an output buffer of one row for two rows of X: refused by its shape, nothing written */
    int32_t one_row[1] = {-1};
    REFUSED(mojolearn_member_call(MOJOLEARN_FAMILY_KMEANS, state, MOJOLEARN_OP_PREDICT, query, 2, KD, MOJOLEARN_DTYPE_F32,
                                  NULL, 0, 0, 0, NULL, 0, 0, one_row, 1, 1, MOJOLEARN_DTYPE_I32,
                                  MOJOLEARN_CALL_CHECK_DST, NULL), "KMeans predict of two rows into one");
    CHECK(strstr(last_error(), "ValueError: the output buffer has shape (1, 1), the answer has shape (2, ") == last_error()
              && one_row[0] == -1, "KMeans predict into one row refused in other words: %s", last_error());
    int64_t crow = 0, ccol = 0, cdt = -1;
    OK(mojolearn_member_export(MOJOLEARN_FAMILY_KMEANS, state, MOJOLEARN_BLOCK_FAMILY, 0, NULL, 0, &crow, &ccol, &cdt, NULL, NULL));
    CHECK(crow == KK && ccol == KD && cdt == MOJOLEARN_DTYPE_F32, "KMeans centers shape %lld x %lld dtype %lld",
          (long long)crow, (long long)ccol, (long long)cdt);
    float centers[KK * KD];
    REFUSED(mojolearn_member_export(MOJOLEARN_FAMILY_KMEANS, state, MOJOLEARN_BLOCK_FAMILY, 0, centers, 4, &crow,
                                    &ccol, &cdt, NULL, NULL), "KMeans centers into a 4-byte buffer");
    /* a block the class has not: the refusal says so and where its blocks are read, never an error of the library */
    REFUSED(mojolearn_member_export(MOJOLEARN_FAMILY_KMEANS, state, 7777, 0, NULL, 0, &crow, &ccol, &cdt, NULL, NULL),
            "KMeans block 7777");
    CHECK(strstr(last_error(), "ValueError: mojolearn core C API: mojolearn_member_*: a KMeans member has no fitted block 7777; "
                               "mojolearn_member_export with MOJOLEARN_BLOCK_BY_INDEX answers each block") == last_error(),
          "KMeans block 7777 refused in other words: %s", last_error());
    OK(mojolearn_member_export(MOJOLEARN_FAMILY_KMEANS, state, MOJOLEARN_BLOCK_FAMILY, 0, centers, (int64_t)sizeof centers,
                               &crow, &ccol, &cdt, NULL, NULL));
    for (int g = 0; g < 2; g++) {
        int label = g == 0 ? first : second;
        for (int j = 0; j < KD; j++) {
            double mean = 0.0;
            for (int i = 0; i < KG; i++) mean += x[(g * KG + i) * KD + j];
            mean /= KG;
            CHECK(fabs(centers[label * KD + j] - mean) <= 1e-5, "KMeans center %d column %d: %g expected %g", label, j,
                  centers[label * KD + j], mean);
        }
    }
    int64_t kf = 0, ko = 0, kc = -1;
    OK(mojolearn_member_shape(MOJOLEARN_FAMILY_KMEANS, state, &kf, &ko, &kc));
    CHECK(kf == KD && ko == 1 && kc == 0, "KMeans shape %lld %lld %lld", (long long)kf, (long long)ko, (long long)kc);
    REFUSED(mojolearn_member_call(MOJOLEARN_FAMILY_KMEANS, state, MOJOLEARN_OP_PREDICT, query, 3, KD - 1,
                                  MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, predicted, 2, 1, MOJOLEARN_DTYPE_I32, 0, NULL),
            "KMeans predict with 2 columns after a 3-column fit");
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_KMEANS, state));
}

/* ---- LinearRegression and Ridge */

static void linear_case(void) {
    enum { n = 6, d = 2 };
    float x[n * d] = {0, 0, 1, 0, 0, 1, 1, 1, 2, 1, 1, 3};
    float y[n];
    for (int i = 0; i < n; i++) y[i] = 1.0f + 2.0f * x[i * d] - 3.0f * x[i * d + 1];
    double params[3] = {0.0, 1.0, 0.0};
    int64_t state = 0;
    OK(mojolearn_member_new(MOJOLEARN_FAMILY_LINEAR, params, 3, MOJOLEARN_DEVICE_DEFAULT, &state));
    if (state == 0) return;
    OK(mojolearn_member_fit(MOJOLEARN_FAMILY_LINEAR, state, x, n, d, MOJOLEARN_DTYPE_F32,
                            y, n, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    float query[4] = {2, 2, 3, 0}, got[2] = {0, 0};
    OK(mojolearn_member_call(MOJOLEARN_FAMILY_LINEAR, state, MOJOLEARN_OP_PREDICT, query, 2, d, MOJOLEARN_DTYPE_F32,
                             NULL, 0, 0, 0, NULL, 0, 0, got, 2, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(fabs(got[0] - (-1.0)) <= 1e-4 && fabs(got[1] - 7.0) <= 1e-4, "LinearRegression predict %g, %g (expected -1, 7)",
          got[0], got[1]);
    float coef[d];
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_member_export(MOJOLEARN_FAMILY_LINEAR, state, MOJOLEARN_BLOCK_COEF, 0, coef, (int64_t)sizeof coef,
                               &r, &c, &t, NULL, NULL));
    CHECK(r == 1 && c == d && fabs(coef[0] - 2.0) <= 1e-4 && fabs(coef[1] + 3.0) <= 1e-4,
          "LinearRegression coef %lld x %lld [%g, %g] (expected [2, -3])", (long long)r, (long long)c, coef[0], coef[1]);
    double scalars[2];
    OK(mojolearn_member_export(MOJOLEARN_FAMILY_LINEAR, state, MOJOLEARN_BLOCK_SCALARS, 0, scalars,
                               (int64_t)sizeof scalars, &r, &c, &t, NULL, NULL));
    CHECK(t == MOJOLEARN_DTYPE_F64 && fabs(scalars[0] - 1.0) <= 1e-4, "LinearRegression intercept %g (expected 1)",
          scalars[0]);
    int64_t lf = 0, lo = 0, lc = -1;
    OK(mojolearn_member_shape(MOJOLEARN_FAMILY_LINEAR, state, &lf, &lo, &lc));
    CHECK(lf == d && lo == 1 && lc == 0, "LinearRegression shape %lld %lld %lld", (long long)lf, (long long)lo, (long long)lc);
    /* SAVE every block by index, RESTORE into a new state, predict the same */
    {
        int64_t count = 0, name = 0, br = 0, bc = 0, bt = 0;
        OK(mojolearn_member_export(MOJOLEARN_FAMILY_LINEAR, state, 0, MOJOLEARN_BLOCK_BY_INDEX, NULL, 0, &br, &bc, &bt,
                                   &name, &count));
        CHECK(count >= 2, "LinearRegression block count %lld", (long long)count);
        int64_t restored = 0;
        OK(mojolearn_member_new(MOJOLEARN_FAMILY_LINEAR, params, 3, MOJOLEARN_DEVICE_DEFAULT, &restored));
        for (int64_t i = 0; i < count && restored; i++) {
            OK(mojolearn_member_export(MOJOLEARN_FAMILY_LINEAR, state, i, MOJOLEARN_BLOCK_BY_INDEX, NULL, 0, &br, &bc,
                                       &bt, &name, NULL));
            size_t bytes = (size_t)(br * bc) * (bt == MOJOLEARN_DTYPE_F64 || bt == MOJOLEARN_DTYPE_I64 ? 8 : 4);
            void *block = malloc(bytes ? bytes : 1);
            OK(mojolearn_member_export(MOJOLEARN_FAMILY_LINEAR, state, i, MOJOLEARN_BLOCK_BY_INDEX, block,
                                       (int64_t)bytes, &br, &bc, &bt, &name, NULL));
            OK(mojolearn_member_import(MOJOLEARN_FAMILY_LINEAR, restored, name, i == count - 1 ? MOJOLEARN_IMPORT_DONE : 0,
                                       block, br, bc, bt, 0));
            free(block);
        }
        float again[2] = {0, 0};
        OK(mojolearn_member_call(MOJOLEARN_FAMILY_LINEAR, restored, MOJOLEARN_OP_PREDICT, query, 2, d, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, 0, NULL, 0, 0, again, 2, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
        CHECK(again[0] == got[0] && again[1] == got[1], "restored LinearRegression predicts %g, %g (saved %g, %g)",
              again[0], again[1], got[0], got[1]);
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_LINEAR, restored));
    }
    /* THE ADMISSION: a NaN in X is refused in the Python door's words */
    {
        float bad[4] = {1.0f, NAN, 0.0f, 1.0f};
        REFUSED(mojolearn_member_call(MOJOLEARN_FAMILY_LINEAR, state, MOJOLEARN_OP_PREDICT, bad, 2, d, MOJOLEARN_DTYPE_F32,
                                      NULL, 0, 0, 0, NULL, 0, 0, got, 2, 1, MOJOLEARN_DTYPE_F32, 0, NULL), "a NaN in X");
        /* decision (n): Python's exception class first (lane W2-CORE's sweep of core/admitted_rows_plan.mojo) */
        CHECK(strcmp(last_error(), "ValueError: Input X contains NaN or infinity (LinearRegression).") == 0,
              "NaN refusal text: %s", last_error());
    }
    REFUSED(mojolearn_member_call(MOJOLEARN_FAMILY_LINEAR, state, MOJOLEARN_OP_PREDICT, query, 1, 3,
                                  MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, got, 1, 1, MOJOLEARN_DTYPE_F32, 0, NULL),
            "LinearRegression predict with 3 columns after a 2-column fit");
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_LINEAR, state));
    /* (Ridge alpha 1 without intercept, predict [7/8, 11/8]: the member case ridge_without_intercept of
       capi/tests/member_cases_proof.json, every language's runner; lane cases-m) */
}

/* ---- RandomForestClassifier */

static void forest_case(void) {
    enum { n = 20, d = 2, slots = 16, head = 13 };
    float x[n * d];
    int32_t y[n];
    for (int i = 0; i < n; i++) {
        x[i * d] = (float)i;
        x[i * d + 1] = (float)((i * 7) % 5);
        y[i] = i >= 10 ? 1 : 0;
    }
    /* the RandomForestClassifier constructor defaults from the library (core/member_host_surface.mojo), then
       n_estimators (slot 3: word FM_HEAD + 3 * 3 holds its int bits, the next its double) set to 10 */
    double params[head + 3 * slots];
    int64_t nwords = 0;
    OK(mojolearn_member_defaults(MOJOLEARN_FAMILY_FOREST, 0, NULL, 0, &nwords));
    CHECK(nwords == head + 3 * slots, "RandomForest default word count %lld", (long long)nwords);
    OK(mojolearn_member_defaults(MOJOLEARN_FAMILY_FOREST, 0, params, head + 3 * slots, &nwords));
    params[head + 3 * 3] = int64_bits(10);
    params[head + 3 * 3 + 1] = 10.0;
    int64_t state = 0;
    OK(mojolearn_member_new(MOJOLEARN_FAMILY_FOREST, params, head + 3 * slots, MOJOLEARN_DEVICE_DEFAULT, &state));
    if (state == 0) return;
    OK(mojolearn_member_fit(MOJOLEARN_FAMILY_FOREST, state, x, n, d, MOJOLEARN_DTYPE_F32,
                            y, n, 1, MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    float query[4] = {1.0f, 2.0f, 18.0f, 2.0f};
    int32_t got[2] = {-1, -1};
    OK(mojolearn_member_call(MOJOLEARN_FAMILY_FOREST, state, MOJOLEARN_OP_PREDICT, query, 2, d, MOJOLEARN_DTYPE_F32,
                             NULL, 0, 0, 0, NULL, 0, 0, got, 2, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
    CHECK(got[0] == 0 && got[1] == 1, "RandomForest predict %d, %d (expected 0, 1)", got[0], got[1]);
    int64_t ff = 0, fo = 0, fc = -1;
    OK(mojolearn_member_shape(MOJOLEARN_FAMILY_FOREST, state, &ff, &fo, &fc));
    CHECK(ff == d && fc == 2, "RandomForest shape features %lld classes %lld", (long long)ff, (long long)fc);
    REFUSED(mojolearn_member_call(MOJOLEARN_FAMILY_FOREST, state, MOJOLEARN_OP_PREDICT, query, 1, 3,
                                  MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, got, 1, 1, MOJOLEARN_DTYPE_I32, 0, NULL),
            "RandomForest predict with 3 columns after a 2-column fit");
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_FOREST, state));
}

/* ---- the schema estimators BY NAME (the core schema, ABI 3; MinMaxScaler: minmax_case) */

/* lane SFIX-CORE: a NULL `want` (a case field the generator left 0) is a FAIL in words, never strcmp(.., NULL): the
   three exit-139 crashes of the 2026-12-06 smoke (HostGBDT, OrderedRMSE, ExperimentalTwoLevelFeatureFreq) were this
   macro reading a whole-skip case's unknown_keyword 0.
   lane fix-hand (2026-12-10): `want` is the WHOLE recorded text, its class word first ("ValueError: ..."): the core
   records a refusal that names no class with the old package's default class (capi/capi_error.mojo
   `capi_error_classed`, CAPI_DEFAULT_CLASS), so a hand test's bare words never match */
#define EXPECT_TEXT(want)                                                                 \
    do {                                                                                    \
        const char *want_ = (want);                                                         \
        CHECK(want_ != NULL, "refusal text: the case gives no expected text (got: %s)", last_error()); \
        if (want_ != NULL)                                                                  \
            CHECK(strcmp(last_error(), want_) == 0, "refusal text\n  got:  %s\n  want: %s", last_error(), want_); \
    } while (0)

static void named_case(void) {
    int64_t family = -1, state = 0;
    CHECK(mojolearn_estimator_count() == MOJOLEARN_ESTIMATOR_COUNT, "estimator count %lld",
          (long long)mojolearn_estimator_count());
    int64_t fam = -1, kind = -1, np = -1;
    OK(mojolearn_estimator_describe(MOJOLEARN_EST_RANDOMFORESTREGRESSOR, &fam, &kind, &np));
    CHECK(fam == MOJOLEARN_FAMILY_FOREST && kind == 1 && np == MOJOLEARN_EST_RANDOMFORESTREGRESSOR_PARAMS,
          "describe RandomForestRegressor: %lld %lld %lld", (long long)fam, (long long)kind, (long long)np);
    char pname[64];
    int64_t reads = -1, dkind = -1;
    double dnum = 0;
    /* ABI 8 (spec C5 / C15, core/schema/kmeans.json FILE FIX array_into): init_centroids is listed first, before
     * init: it refuses no kind and is read only under init='array' (bindings/kmeans_native_unpack.mojo:204-206), so
     * the door's refusal order is unchanged, and its matrix words must be laid out before init's array form writes
     * the same words (an unread init_centroids packs "not given" into them). init is parameter 1, a union (reads 14).
     * Lane w694: init_centroids is gone (lane w520-s3, 61aeee0b37: an array given AS init is scikit-learn's one form;
     * docs/MIGRATION_0.9.2.md KMeans row). Lane w696: Mojolearn's own devices (lane w520-d2, 681e05c859: the state's
     * named value, no pack word, default None) is the table's LAST parameter, after scikit-learn's, for every row
     * (tools/ops/gen_member_schema.py `own_params_last`), so parameter 0 is scikit-learn's init again: a union
     * (reads 14) */
    OK(mojolearn_estimator_param(MOJOLEARN_EST_KMEANS, 0, pname, sizeof pname, &reads, &dkind, &dnum, NULL, 0));
    CHECK(strcmp(pname, "init") == 0 && dkind == MOJOLEARN_VALUE_TEXT && reads == 14, "KMeans parameter 0: %s reads %lld",
          pname, (long long)reads);
    OK(mojolearn_estimator_param(MOJOLEARN_EST_KMEANS, MOJOLEARN_EST_KMEANS_PARAMS - 1, pname, sizeof pname, &reads,
                                 &dkind, &dnum, NULL, 0));
    CHECK(strcmp(pname, "devices") == 0 && dkind == MOJOLEARN_VALUE_NONE, "KMeans last parameter: %s", pname);

    /* StandardScaler: defaults; then with_mean=1 (an int) is refused as the door refuses it */
    float x[SN * SD], dst[SN * SD];
    for (int i = 0; i < SN; i++) {
        x[i * SD] = (float)i * 0.5f;
        x[i * SD + 1] = (float)((i * 3) % 5) - 2.0f;
        x[i * SD + 2] = 10.0f + (float)((i % 2) * 4);
    }
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_SCALER, "StandardScaler family %lld", (long long)family);
    OK(mojolearn_member_fit(family, state, x, SN, SD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                            MOJOLEARN_OP_TRANSFORM, dst, SN, SD, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    double mean0 = 0;
    for (int i = 0; i < SN; i++) mean0 += dst[i * SD];
    CHECK(fabs(mean0) <= 1e-4, "StandardScaler by name: transformed column mean %g", mean0);
    OK(mojolearn_member_free(family, state));
    {
        const char *k[1] = {"with_mean"};
        int64_t kk[1] = {MOJOLEARN_VALUE_INT};
        double nn[1] = {1};
        /* ONE TIMING: Python checks it at fit, so creation succeeds and the fit refuses */
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        REFUSED(mojolearn_member_fit(family, state, x, SN, SD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0,
                                     NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL), "StandardScaler(with_mean=1).fit");
        EXPECT_TEXT("ValueError: copy, with_mean and with_std must be bools");
        OK(mojolearn_member_free(family, state));
        /* infinity in X is refused as Python refuses it (the scaler core's own test) */
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
        float xi[SN * SD];
        memcpy(xi, x, sizeof xi);
        xi[4] = INFINITY;
        REFUSED(mojolearn_member_fit(family, state, xi, SN, SD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0,
                                     NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL), "StandardScaler.fit with an infinite X");
        OK(mojolearn_member_free(family, state));
    }

    /* KMeans(n_clusters=2, random_state=7): the two groups; then metric='cosine' */
    {
        const char *k[2] = {"n_clusters", "random_state"};
        int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double nn[2] = {2, 7};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 2, k, kk, nn, NULL, NULL, NULL, &family, &state));
        enum { rows = 2 * KG };
        float kx[rows * KD];
        int32_t labels[rows];
        for (int g = 0; g < 2; g++)
            for (int i = 0; i < KG; i++)
                for (int j = 0; j < KD; j++)
                    kx[(g * KG + i) * KD + j] = (float)(g * 10) + (float)(((i + j) % 3) - 1) * 0.25f;
        OK(mojolearn_member_fit(family, state, kx, rows, KD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                                MOJOLEARN_OP_PREDICT, labels, rows, 1, MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        CHECK(labels[0] != labels[KG], "KMeans by name: the groups share label %d", labels[0]);
        OK(mojolearn_member_free(family, state));
        const char *bk[1] = {"metric"};
        int64_t bkk[1] = {MOJOLEARN_VALUE_TEXT};
        double bnn[1] = {0};
        const char *bt[1] = {"cosine"};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 1, bk, bkk, bnn, NULL, bt, NULL, &family, &state));
        REFUSED(mojolearn_member_fit(family, state, kx, rows, KD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0,
                                     NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL), "KMeans(metric='cosine').fit");
        EXPECT_TEXT("ValueError: mojolearn: metric must be one of ['euclidean', 'l2_expanded', 'l2_sqrt_expanded'], got 'cosine'");
        OK(mojolearn_member_free(family, state));
    }

    /* LinearRegression(fit_intercept=True): the exact system; then an unknown keyword */
    {
        enum { n = 6, d = 2 };
        float lx[n * d] = {0, 0, 1, 0, 0, 1, 1, 1, 2, 1, 1, 3}, ly[n], q[2] = {2, 2}, got[1] = {0};
        for (int i = 0; i < n; i++) ly[i] = 1.0f + 2.0f * lx[i * d] - 3.0f * lx[i * d + 1];
        const char *k[1] = {"fit_intercept"};
        int64_t kk[1] = {MOJOLEARN_VALUE_BOOL};
        double nn[1] = {1};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_LINEARREGRESSION, 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, lx, n, d, MOJOLEARN_DTYPE_F32, ly, n, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                                0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, 1, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, got, 1,
                                 1, MOJOLEARN_DTYPE_F32, 0, NULL));
        CHECK(fabs(got[0] + 1.0) <= 1e-4, "LinearRegression by name predicts %g (expected -1)", got[0]);
        OK(mojolearn_member_free(family, state));
        const char *bk[1] = {"alpha"};
        int64_t bkk[1] = {MOJOLEARN_VALUE_FLOAT};
        double bnn[1] = {1.0};
        REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_LINEARREGRESSION, 1, bk, bkk, bnn, NULL, NULL, NULL, &family, &state),
                "LinearRegression(alpha=1.0)");
        EXPECT_TEXT("TypeError: LinearRegression.__init__() got an unexpected keyword argument 'alpha'");
    }

    /* Ridge(alpha=1.0, fit_intercept=False): coef [7/8, 11/8]; then alpha=-1.0 */
    {
        float rx[6] = {1, 0, 0, 1, 1, 1}, ry[3] = {1, 2, 3}, rq[2] = {1, 0}, rgot[1] = {0};
        const char *k[2] = {"alpha", "fit_intercept"};
        int64_t kk[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_BOOL};
        double nn[2] = {1.0, 0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RIDGE, 2, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, rx, 3, 2, MOJOLEARN_DTYPE_F32, ry, 3, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                                0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, rq, 1, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, rgot, 1,
                                 1, MOJOLEARN_DTYPE_F32, 0, NULL));
        CHECK(fabs(rgot[0] - 0.875) <= 1e-5, "Ridge by name predicts %g (expected 0.875)", rgot[0]);
        OK(mojolearn_member_free(family, state));
        double bnn[1] = {-1.0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RIDGE, 1, k, kk, bnn, NULL, NULL, NULL, &family, &state));
        REFUSED(mojolearn_member_fit(family, state, rx, 3, 2, MOJOLEARN_DTYPE_F32, ry, 3, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                                     0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL), "Ridge(alpha=-1.0).fit");
        EXPECT_TEXT("ValueError: alpha must be non-negative, got -1.0");
        OK(mojolearn_member_free(family, state));
    }

    /* RandomForestClassifier(n_estimators=10) / RandomForestRegressor(n_estimators=10) on x0 */
    {
        enum { n = 20, d = 2 };
        float fx[n * d], fyr[n];
        int32_t fy[n];
        for (int i = 0; i < n; i++) {
            fx[i * d] = (float)i;
            fx[i * d + 1] = (float)((i * 7) % 5);
            fy[i] = i >= 10 ? 1 : 0;
            fyr[i] = (float)i;
        }
        float q[4] = {1.0f, 2.0f, 18.0f, 2.0f};
        const char *k[1] = {"n_estimators"};
        int64_t kk[1] = {MOJOLEARN_VALUE_INT};
        double nn[1] = {10};
        int32_t codes[2] = {-1, -1};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, fy, n, 1, MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0,
                                0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, 2, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, codes, 2,
                                 1, MOJOLEARN_DTYPE_I32, 0, NULL));
        CHECK(codes[0] == 0 && codes[1] == 1, "RandomForestClassifier by name predicts %d, %d", codes[0], codes[1]);
        OK(mojolearn_member_free(family, state));
        float values[2] = {0, 0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTREGRESSOR, 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, fyr, n, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                                0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, 2, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, values, 2,
                                 1, MOJOLEARN_DTYPE_F32, 0, NULL));
        CHECK(values[0] < 6.0f && values[1] > 13.0f, "RandomForestRegressor by name predicts %g, %g", values[0], values[1]);
        OK(mojolearn_member_free(family, state));
        const char *ck[2] = {"oob_score", "bootstrap"};
        int64_t ckk[2] = {MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_BOOL};
        double cnn[2] = {1, 0};
        REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, 2, ck, ckk, cnn, NULL, NULL, NULL, &family, &state),
                "RandomForestClassifier(oob_score=True, bootstrap=False)");
        EXPECT_TEXT("ValueError: oob_score=True requires bootstrap=True");   /* construct stage, as the Python constructor */
        const char *rk[1] = {"max_samples"};
        int64_t rkk[1] = {MOJOLEARN_VALUE_FLOAT};
        double rnn[1] = {1.5};
        REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTREGRESSOR, 1, rk, rkk, rnn, NULL, NULL, NULL, &family, &state),
                "RandomForestRegressor(max_samples=1.5)");
        EXPECT_TEXT("ValueError: max_samples=1.5 is outside (0, 1]");
    }
}

/* ---- ABI 5: the schema hash, methods and attributes by name, exact integers (lane ADAPTER-GEN) */

static int64_t attr_i64(const char *est, int64_t state, const char *name) {
    int64_t r = 0, c = 0, t = -1, v = -1;
    OK(mojolearn_estimator_attribute(est, state, name, &v, (int64_t)sizeof v, -1, &r, &c, &t));
    CHECK(r == 1 && c == 1 && t == MOJOLEARN_DTYPE_I64, "%s.%s: %lld x %lld dtype %lld", est, name, (long long)r,
          (long long)c, (long long)t);
    return v;
}

/* a fitted attribute that is one state (Isomap's nbrs_ and kernel_pca_, KernelDensity's tree_, an imputer's indicator_):
 * mojolearn_estimator_attribute just refused it, naming mojolearn_estimator_result, which hands a new state (0 of family
 * -1 for None), freed here. Answers 0 when the refusal was another one. */
static int state_attribute(int64_t state, const char *name) {
    if (strstr(last_error(), "is a RESULT: read it with mojolearn_estimator_result") == NULL) return 0;
    int64_t result = 0, held = -1, family = -2, r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_result(state, name, &result));
    if (result == 0) return 1;
    OK(mojolearn_result_get(result, name, &held, (int64_t)sizeof held, MOJOLEARN_DTYPE_I64, &r, &c, &t));
    OK(mojolearn_result_get(result, "family", &family, (int64_t)sizeof family, MOJOLEARN_DTYPE_I64, &r, &c, &t));
    OK(mojolearn_result_free(result));
    CHECK((held > 0 && family >= 0) || (held == 0 && family == -1), "%s: state %lld of family %lld", name, (long long)held,
          (long long)family);
    if (held > 0) OK(mojolearn_member_free(family, held));
    return 1;
}

static void schema_case(void) {
    CHECK(mojolearn_core_schema_hash() == MOJOLEARN_SCHEMA_HASH, "schema hash %lld, header %lld",
          (long long)mojolearn_core_schema_hash(), (long long)MOJOLEARN_SCHEMA_HASH);

    /* methods: KMeans fit_predict by name, then the count and method 0 by index. Six methods (core/schema/kmeans.json:
     * fit, predict, fit_predict, transform, fit_transform, score; scikit-learn's KMeans has the six): lane fam1-d
     * added fit_transform (e56fed451f) after the ABI 7 table was generated (edeac8bf1e) (lane AUDIT-GEN). Seven
     * since pass 3 (lane SFIX-CORE): get_feature_names_out (scikit-learn's KMeans has it, ClassNamePrefixFeaturesOutMixin;
     * core/schema/kmeans.json "op": "NAMES") */
    int64_t count = -1, op = -1, fo = -1, in = -1, out = -1, dt = -2, role = -1;
    char mname[64];
    int64_t query = -2;
    OK(mojolearn_estimator_method(MOJOLEARN_EST_KMEANS, "fit_predict", 0, mname, sizeof mname, &count, &op, &fo, &in,
                                  &out, &dt, &role, &query));
    /* ABI 8 (spec C24): a method that is no query reads -1. fit_predict fits, so it changes its estimator (lane w937a) */
    CHECK(query == -1, "KMeans.fit_predict query %lld (expected -1)", (long long)query);
    CHECK(strcmp(mname, "fit_predict") == 0 && op == MOJOLEARN_OP_FIT && fo == MOJOLEARN_OP_PREDICT &&
              /* (a sparse X is taken, made dense once, since lane w1096) */
              in == (MOJOLEARN_INPUT_X | MOJOLEARN_INPUT_WEIGHTS | MOJOLEARN_INPUT_SPARSE | MOJOLEARN_INPUT_CHANGES_STATE) &&
              out == MOJOLEARN_OUTPUT_ROWS &&
              dt == MOJOLEARN_DTYPE_I32 && role == MOJOLEARN_ROLE_CLUSTER_LABELS && count == 7,
          "KMeans.fit_predict: op %lld fit_output %lld inputs %lld output %lld dtype %lld role %lld count %lld",
          (long long)op, (long long)fo, (long long)in, (long long)out, (long long)dt, (long long)role, (long long)count);
    count = -1;
    OK(mojolearn_estimator_method(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, NULL, -1, NULL, 0, &count, NULL, NULL, NULL,
                                  NULL, NULL, NULL, NULL));
    /* seven (lane SFIX-CORE): fit, predict, predict_proba, score and the forest protocol's apply, staged_predict,
       predict_with_leaves (bindings/mojolearn/_forest_protocol.py:120-132; core/schema/forest.json, lane M-TREES);
       nine since lane w520-s4 (c6f7d55609): scikit-learn's decision_path and predict_log_proba */
    CHECK(count == 9, "RandomForestClassifier method count %lld", (long long)count);
    OK(mojolearn_estimator_method(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, "predict", 0, NULL, 0, NULL, &op, NULL, &in,
                                  &out, &dt, &role, NULL));
    CHECK(op == MOJOLEARN_OP_PREDICT && role == MOJOLEARN_ROLE_CLASS_CODES && dt == MOJOLEARN_DTYPE_I32,
          "RandomForestClassifier.predict: op %lld role %lld dtype %lld", (long long)op, (long long)role, (long long)dt);
    OK(mojolearn_estimator_method(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, "fit", 0, NULL, 0, NULL, NULL, NULL, &in, &out,
                                  NULL, NULL, NULL));
    /* MOJOLEARN_INPUT_Y_VECTOR (ABI 15, lane old-python-core r2): the fit's y is "y:labels[n]", one axis; the check
       predated the bit (lane fix-trees-meta, smoke 2afcec3334 "inputs 32799" = these five bits | Y_VECTOR); a fit
       changes its estimator (lane w937a) */
    CHECK(in == (MOJOLEARN_INPUT_X | MOJOLEARN_INPUT_Y | MOJOLEARN_INPUT_Y_CODES | MOJOLEARN_INPUT_Y_LABELS |
                 MOJOLEARN_INPUT_WEIGHTS | MOJOLEARN_INPUT_Y_VECTOR | MOJOLEARN_INPUT_CHANGES_STATE) &&
              out == MOJOLEARN_OUTPUT_SELF, "RandomForestClassifier.fit inputs %lld output %lld", (long long)in,
          (long long)out);
    REFUSED(mojolearn_estimator_method(MOJOLEARN_EST_RIDGE, "transform", 0, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL,
                                       NULL, NULL), "Ridge.transform");
    EXPECT_TEXT("AttributeError: 'Ridge' object has no attribute 'transform'");
    /* a name buffer too short for the whole name is refused, nothing written (never a silent truncation) */
    char shortname[4] = {'x', 'y', 'z', '\0'};
    count = -1;
    REFUSED(mojolearn_estimator_method(MOJOLEARN_EST_KMEANS, "fit_predict", 0, shortname, sizeof shortname, &count,
                                       NULL, NULL, NULL, NULL, NULL, NULL, NULL), "a 4-byte method name buffer");
    EXPECT_TEXT("ValueError: mojolearn core C API: the method name 'fit_predict' needs 12 bytes, the buffer holds 4");
    CHECK(strcmp(shortname, "xyz") == 0 && count == -1, "a refused short buffer was written: '%s', count %lld",
          shortname, (long long)count);

    /* attribute info: Ridge.coef_ is a float32 matrix */
    int64_t rank = -1;
    count = -1;
    OK(mojolearn_estimator_attribute_info(MOJOLEARN_EST_RIDGE, "coef_", 0, NULL, 0, &count, &rank, &dt));
    /* five attributes (lane SFIX-CORE): coef_, intercept_, solver_ (scikit-learn's Ridge sets solver_ at fit, 'eig'
       here; lane M-NB d1621961f4), n_features_in_ and input_copied_ (the Python package's, W1C-GEN 1e1b046d36); six
       since lane w520-s1 (ab56b05f10): n_iter_, None as scikit-learn's closed-form solvers answer it */
    CHECK(rank == 2 && dt == MOJOLEARN_DTYPE_F32 && count == 6, "Ridge.coef_ rank %lld dtype %lld count %lld",
          (long long)rank, (long long)dt, (long long)count);
    char aname[64];
    OK(mojolearn_estimator_attribute_info(MOJOLEARN_EST_KMEANS, NULL, 0, aname, sizeof aname, NULL, &rank, &dt));
    CHECK(strcmp(aname, "cluster_centers_") == 0 && rank == 2, "KMeans attribute 0: %s rank %lld", aname,
          (long long)rank);

    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;

    /* StandardScaler: mean_ (row 0 of the stats block) and n_features_in_ */
    {
        float x[SN * SD], m[SD];
        for (int i = 0; i < SN; i++) {
            x[i * SD] = (float)i * 0.5f;
            x[i * SD + 1] = (float)((i * 3) % 5) - 2.0f;
            x[i * SD + 2] = 10.0f + (float)((i % 2) * 4);
        }
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
        REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_STANDARDSCALER, state, "mean_", NULL, 0, -1, &r, &c, &t),
                "mean_ of an unfitted StandardScaler");
        OK(mojolearn_member_fit(family, state, x, SN, SD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0,
                                0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_STANDARDSCALER, state, "mean_", NULL, 0, -1, &r, &c, &t));
        CHECK(r == 1 && c == SD && t == MOJOLEARN_DTYPE_F32, "StandardScaler.mean_ %lld x %lld dtype %lld",
              (long long)r, (long long)c, (long long)t);
        REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_STANDARDSCALER, state, "mean_", m, 4, -1, &r, &c, &t),
                "mean_ into a 4-byte buffer");
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_STANDARDSCALER, state, "mean_", m, (int64_t)sizeof m, -1, &r, &c, &t));
        for (int j = 0; j < SD; j++) {
            double mean = 0.0;
            for (int i = 0; i < SN; i++) mean += x[i * SD + j];
            mean /= SN;
            CHECK(fabs(m[j] - mean) <= 1e-5 + 1e-5 * fabs(mean), "StandardScaler.mean_[%d] %g expected %g", j, m[j], mean);
        }
        CHECK(attr_i64(MOJOLEARN_EST_STANDARDSCALER, state, "n_features_in_") == SD, "StandardScaler.n_features_in_");
        REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_STANDARDSCALER, state, "coef_", NULL, 0, -1, &r, &c, &t),
                "StandardScaler.coef_");
        EXPECT_TEXT("AttributeError: 'StandardScaler' object has no attribute 'coef_'");
        OK(mojolearn_member_free(family, state));
    }

    /* KMeans: cluster_centers_ (2 x 3); n_clusters=0 is refused at fit, not at construction (the Python timing) */
    {
        enum { rows = 2 * KG };
        float kx[rows * KD], centers[KK * KD];
        for (int g = 0; g < 2; g++)
            for (int i = 0; i < KG; i++)
                for (int j = 0; j < KD; j++)
                    kx[(g * KG + i) * KD + j] = (float)(g * 10) + (float)(((i + j) % 3) - 1) * 0.25f;
        const char *k[2] = {"n_clusters", "random_state"};
        int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        int64_t ii[2] = {KK, 7};
        double nn[2] = {0, 0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 2, k, kk, nn, ii, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, kx, rows, KD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL,
                                0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_KMEANS, state, "cluster_centers_", centers, (int64_t)sizeof centers, -1,
                                         &r, &c, &t));
        CHECK(r == KK && c == KD && t == MOJOLEARN_DTYPE_F32, "KMeans.cluster_centers_ %lld x %lld", (long long)r,
              (long long)c);
        CHECK((fabs(centers[0]) < 1.0f) != (fabs(centers[KD]) < 1.0f), "KMeans.cluster_centers_ rows %g, %g", centers[0],
              centers[KD]);
        CHECK(attr_i64(MOJOLEARN_EST_KMEANS, state, "n_features_in_") == KD, "KMeans.n_features_in_");
        /* a KMeans state read as a StandardScaler: refused (another family's store) */
        REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_STANDARDSCALER, state, "mean_", NULL, 0, -1, &r, &c, &t),
                "a KMeans state read as a StandardScaler");
        OK(mojolearn_member_free(family, state));
        int64_t zero[1] = {0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 1, k, kk, nn, zero, NULL, NULL, &family, &state));
        REFUSED(mojolearn_member_fit(family, state, kx, rows, KD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0,
                                     NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL), "KMeans(n_clusters=0).fit");
        EXPECT_TEXT("ValueError: n_clusters must be at least 1, got 0");
        OK(mojolearn_member_free(family, state));
        /* INTEGERS STAY INTEGERS: n_clusters = 2**53 + 1 is not held by the member's float64 word: refused, never
           rounded, at its stage (fit) */
        int64_t big[1] = {9007199254740993LL};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 1, k, kk, nn, big, NULL, NULL, &family, &state));
        REFUSED(mojolearn_member_fit(family, state, kx, rows, KD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0,
                                     NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL), "KMeans(n_clusters=2**53+1).fit");
        EXPECT_TEXT("ValueError: mojolearn core: n_clusters=9007199254740993 is not exactly representable: the member "
                    "reads n_clusters as a float64 word, exact for whole numbers up to 2**53 in magnitude");
        OK(mojolearn_member_free(family, state));
    }

    /* LinearRegression: coef_ [2, -3], intercept_ 1 (float64), n_features_in_ 2; Ridge's state is not a
       LinearRegression's */
    {
        enum { n = 6, d = 2 };
        float lx[n * d] = {0, 0, 1, 0, 0, 1, 1, 1, 2, 1, 1, 3}, ly[n], coef[d];
        for (int i = 0; i < n; i++) ly[i] = 1.0f + 2.0f * lx[i * d] - 3.0f * lx[i * d + 1];
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_LINEARREGRESSION, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                         &state));
        OK(mojolearn_member_fit(family, state, lx, n, d, MOJOLEARN_DTYPE_F32, ly, n, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                                0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_LINEARREGRESSION, state, "coef_", coef, (int64_t)sizeof coef, -1, &r,
                                         &c, &t));
        CHECK(r == 1 && c == d && fabs(coef[0] - 2.0) <= 1e-4 && fabs(coef[1] + 3.0) <= 1e-4,
              "LinearRegression.coef_ %lld x %lld [%g, %g]", (long long)r, (long long)c, coef[0], coef[1]);
        double intercept = 0;
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_LINEARREGRESSION, state, "intercept_", &intercept,
                                         (int64_t)sizeof intercept, -1, &r, &c, &t));
        CHECK(r == 1 && c == 1 && t == MOJOLEARN_DTYPE_F64 && fabs(intercept - 1.0) <= 1e-4,
              "LinearRegression.intercept_ %g", intercept);
        CHECK(attr_i64(MOJOLEARN_EST_LINEARREGRESSION, state, "n_features_in_") == d, "LinearRegression.n_features_in_");
        REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_RIDGE, state, "coef_", NULL, 0, -1, &r, &c, &t),
                "a LinearRegression state read as a Ridge");
        EXPECT_TEXT("ValueError: mojolearn core: this state is a LinearRegression, not a Ridge");
        OK(mojolearn_member_free(family, state));
        /* the same system as an R / Julia matrix: column-major float64 X and a float64 y, cast once by the core */
        double cx[n * d], cy[n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) cx[i + j * n] = lx[i * d + j];
            cy[i] = ly[i];
        }
        double cq[d] = {2.0, 2.0}; /* one row: column-major is row-major */
        float cgot[1] = {0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_LINEARREGRESSION, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                         &state));
        OK(mojolearn_member_fit(family, state, cx, n, d, MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR, cy, n, 1,
                                MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, cq, 1, d, MOJOLEARN_DTYPE_F64, NULL, 0, 0, 0, NULL, 0, 0, cgot, 1,
                                 1, MOJOLEARN_DTYPE_F32, 0, NULL));
        CHECK(fabs(cgot[0] + 1.0) <= 1e-4, "LinearRegression on a column-major float64 X predicts %g (expected -1)",
              cgot[0]);
        OK(mojolearn_member_free(family, state));

        float rx[6] = {1, 0, 0, 1, 1, 1}, ry[3] = {1, 2, 3}, rc[2] = {0, 0};
        const char *k[2] = {"alpha", "fit_intercept"};
        int64_t kk[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_BOOL};
        double nn[2] = {1.0, 0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RIDGE, 2, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, rx, 3, 2, MOJOLEARN_DTYPE_F32, ry, 3, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                                0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RIDGE, state, "coef_", rc, (int64_t)sizeof rc, -1, &r, &c, &t));
        CHECK(r == 1 && c == 2 && fabs(rc[0] - 0.875) <= 1e-5 && fabs(rc[1] - 1.375) <= 1e-5, "Ridge.coef_ [%g, %g]",
              rc[0], rc[1]);
        OK(mojolearn_member_free(family, state));
    }

    /* RandomForestClassifier / Regressor: n_classes_, n_features_in_; random_state = 2**53 + 1 travels exact */
    {
        enum { n = 20, d = 2 };
        float fx[n * d], fyr[n];
        int32_t fy[n];
        for (int i = 0; i < n; i++) {
            fx[i * d] = (float)i;
            fx[i * d + 1] = (float)((i * 7) % 5);
            fy[i] = i >= 10 ? 1 : 0;
            fyr[i] = (float)i;
        }
        const char *k[2] = {"n_estimators", "random_state"};
        int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        int64_t ii[2] = {10, 9007199254740993LL};
        double nn[2] = {0, 0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, 2, k, kk, nn, ii, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, fy, n, 1, MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0,
                                0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        CHECK(attr_i64(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, state, "n_classes_") == 2, "RandomForestClassifier.n_classes_");
        CHECK(attr_i64(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, state, "n_features_in_") == d,
              "RandomForestClassifier.n_features_in_");
        OK(mojolearn_member_free(family, state));
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTREGRESSOR, 2, k, kk, nn, ii, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, fyr, n, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                                0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        CHECK(attr_i64(MOJOLEARN_EST_RANDOMFORESTREGRESSOR, state, "n_features_in_") == d,
              "RandomForestRegressor.n_features_in_");
        OK(mojolearn_member_free(family, state));
    }
}

/* ---- MinMaxScaler BY NAME: a tuple value (MOJOLEARN_VALUE_NUMBERS, feature_range), its checks at fit, attributes */

static void minmax_case(void) {
    enum { n = 4, d = 2 };
    float x[n * d] = {0, 10, 1, 20, 2, 30, 3, 40};
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    const char *k[1] = {"feature_range"};
    int64_t kk[1] = {MOJOLEARN_VALUE_NUMBERS}, len2[1] = {2};
    double nn[1] = {0.0}, range23[2] = {2.0, 3.0};
    const double *t23[1] = {range23};
    /* the defaults: feature_range (0, 1) */
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_MINMAXSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_SCALER, "MinMaxScaler family %lld", (long long)family);
    OK(mojolearn_member_free(family, state));
    /* (feature_range = (2, 3): its transform, data_max_ and n_features_in_, and the four configurations refused at fit
       are the member cases minmax_* of capi/tests/member_cases_proof.json, every language's runner; lane cases-m) */
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_MINMAXSCALER, 1, k, kk, nn, len2, NULL, t23, &family, &state));
    OK(mojolearn_member_fit(family, state, x, n, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                            0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_STANDARDSCALER, state, "mean_", NULL, 0, -1, &r, &c, &t),
            "a MinMaxScaler state read as a StandardScaler");
    OK(mojolearn_member_free(family, state));
    /* a NUMBERS value with no tuples array: the arguments are refused, nothing made */
    REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_MINMAXSCALER, 1, k, kk, nn, len2, NULL, NULL, &family, &state),
            "a NUMBERS value without tuples");
}

/* ---- ABI 6 (lane CORE-ADMIT): float64 weights, outputs in the caller's dtype and layout, numeric labels in core,
 * fit keywords, a multi-target Ridge, the KMeans check order, an exact max_features count */

static void core_admit_case(void) {
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    enum { n = 20, d = 2 };
    float fx[n * d];
    double labels[n], fyr[n];
    int64_t ilabels[n];
    for (int i = 0; i < n; i++) {
        fx[i * d] = (float)i;
        fx[i * d + 1] = (float)((i * 7) % 5);
        labels[i] = i >= 10 ? 20.0 : 10.0;
        ilabels[i] = i >= 10 ? 7 : -3;
        fyr[i] = (double)i;
    }
    float q[4] = {1.0f, 2.0f, 18.0f, 2.0f};
    const char *k[1] = {"n_estimators"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT}, ii[1] = {10};
    double nn[1] = {0};

    /* NUMERIC LABELS: float64 labels {10, 20}, encoded by the core; predict writes labels; classes_ is float64 */
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, 1, k, kk, nn, ii, NULL, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, labels, n, 1, MOJOLEARN_DTYPE_F64, NULL, 0,
                            MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL,
                            NULL, NULL));
    int64_t oc = -1, od = -2;
    OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_PREDICT, 0, 0, d, 0, NULL, &oc, &od));
    CHECK(oc == 1 && od == MOJOLEARN_DTYPE_F64, "labelled RandomForestClassifier predict: %lld cols dtype %lld",
          (long long)oc, (long long)od);
    double got[2] = {0, 0};
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, 2, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, got, 2, 1,
                             MOJOLEARN_DTYPE_F64, 0, NULL));
    CHECK(got[0] == 10.0 && got[1] == 20.0, "labelled predict %g, %g (expected 10, 20)", got[0], got[1]);
    double classes[2] = {0, 0};
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, state, "classes_", classes,
                                     (int64_t)sizeof classes, -1, &r, &c, &t));
    CHECK(r == 1 && c == 2 && t == MOJOLEARN_DTYPE_F64 && classes[0] == 10.0 && classes[1] == 20.0,
          "classes_ %lld x %lld dtype %lld [%g, %g]", (long long)r, (long long)c, (long long)t, classes[0], classes[1]);
    /* score is the accuracy of the estimator's own predict on the same rows (scikit-learn ClassifierMixin.score:
       accuracy_score(y, self.predict(X))). A bootstrapped 10-tree forest need not fit every training row, so the
       expected value is counted from predict, never assumed 1 (the first ABI 6 run scored 0.95: 19 of 20). */
    double fitted[n];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, fx, n, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, fitted,
                             n, 1, MOJOLEARN_DTYPE_F64, 0, NULL));
    int hits = 0, valid = 1;
    for (int i = 0; i < n; i++) {
        valid = valid && (fitted[i] == 10.0 || fitted[i] == 20.0);
        hits += fitted[i] == labels[i];
    }
    CHECK(valid, "labelled predict on the fit rows returned a value that is not a class label");
    double score = -1;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, fx, n, d, MOJOLEARN_DTYPE_F32, labels, n, 1,
                             MOJOLEARN_DTYPE_F64, NULL, 0, 0, NULL, 0, 0, 0, 0, &score));
    CHECK(score == (double)hits / n && hits >= n - 2, "labelled score %g (predict matches %d of %d)", score, hits,
          (int)n);
    double unseen[2] = {10.0, 99.0}; /* 99 was never a class: a miss, as scikit-learn's accuracy counts it */
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, q, 2, d, MOJOLEARN_DTYPE_F32, unseen, 2, 1,
                             MOJOLEARN_DTYPE_F64, NULL, 0, 0, NULL, 0, 0, 0, 0, &score));
    CHECK(score == 0.5, "score with an unseen label %g (expected 0.5)", score);
    /* SAVE / RESTORE of a labelled classifier (lane AUDIT-ADMIT): the blocks hold codes only, so the save keeps
       classes_ and the restore hands it back after the import; until then the restored state predicts codes */
    {
        int64_t count = 0, name = 0, br = 0, bc = 0, bt = 0, rf = -1, restored = 0;
        OK(mojolearn_member_export(family, state, 0, MOJOLEARN_BLOCK_BY_INDEX, NULL, 0, &br, &bc, &bt, &name, &count));
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, 1, k, kk, nn, ii, NULL, NULL, &rf,
                                         &restored));
        for (int64_t i = 0; i < count && restored; i++) {
            OK(mojolearn_member_export(family, state, i, MOJOLEARN_BLOCK_BY_INDEX, NULL, 0, &br, &bc, &bt, &name, NULL));
            size_t bytes = (size_t)(br * bc) * (bt == MOJOLEARN_DTYPE_F64 || bt == MOJOLEARN_DTYPE_I64 ? 8
                                                : (bt == MOJOLEARN_DTYPE_U8 ? 1 : 4));
            void *block = malloc(bytes ? bytes : 1);
            OK(mojolearn_member_export(family, state, i, MOJOLEARN_BLOCK_BY_INDEX, block, (int64_t)bytes, &br, &bc, &bt,
                                       &name, NULL));
            OK(mojolearn_member_import(rf, restored, name, i == count - 1 ? MOJOLEARN_IMPORT_DONE : 0, block, br, bc,
                                       bt, i == count - 1 ? 2 : 0));
            free(block);
        }
        int32_t before[2] = {-1, -1};
        double after[2] = {0, 0};
        OK(mojolearn_member_call(rf, restored, MOJOLEARN_OP_PREDICT, q, 2, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, before,
                                 2, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
        CHECK(before[0] == 0 && before[1] == 1, "restored before its labels: codes %d, %d", before[0], before[1]);
        double three[3] = {10.0, 20.0, 30.0}, falling[2] = {20.0, 10.0};
        REFUSED(mojolearn_member_labels_restore(rf, restored, three, 3, MOJOLEARN_DTYPE_F64), "three labels for 2 classes");
        REFUSED(mojolearn_member_labels_restore(rf, restored, falling, 2, MOJOLEARN_DTYPE_F64), "labels not increasing");
        OK(mojolearn_member_labels_restore(rf, restored, classes, 2, MOJOLEARN_DTYPE_F64));
        OK(mojolearn_member_call(rf, restored, MOJOLEARN_OP_PREDICT, q, 2, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, after,
                                 2, 1, MOJOLEARN_DTYPE_F64, 0, NULL));
        CHECK(after[0] == 10.0 && after[1] == 20.0, "restored labelled predict %g, %g (expected 10, 20)", after[0],
              after[1]);
        int32_t narrow[2] = {0, 0};
        OK(mojolearn_member_call(rf, restored, MOJOLEARN_OP_PREDICT, q, 2, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, narrow,
                                 2, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
        CHECK(narrow[0] == 10 && narrow[1] == 20, "labelled predict as int32 %d, %d", narrow[0], narrow[1]);
        OK(mojolearn_member_free(rf, restored));
    }
    OK(mojolearn_member_free(family, state));
    /* int64 labels: classes_ int64, predictions written as int64 */
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, 1, k, kk, nn, ii, NULL, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, ilabels, n, 1, MOJOLEARN_DTYPE_I64, NULL, 0,
                            MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL,
                            NULL, NULL));
    int64_t igot[2] = {0, 0}, iclasses[2] = {0, 0};
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, 2, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, igot, 2, 1,
                             MOJOLEARN_DTYPE_I64, 0, NULL));
    CHECK(igot[0] == -3 && igot[1] == 7, "int64-labelled predict %lld, %lld", (long long)igot[0], (long long)igot[1]);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, state, "classes_", iclasses,
                                     (int64_t)sizeof iclasses, -1, &r, &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_I64 && iclasses[0] == -3 && iclasses[1] == 7, "int64 classes_ dtype %lld [%lld, %lld]",
          (long long)t, (long long)iclasses[0], (long long)iclasses[1]);
    /* an int64 label int32 cannot hold: an int32 predict is REFUSED, never wrapped (lane AUDIT-ADMIT) */
    {
        int64_t wide[n];
        for (int i = 0; i < n; i++) wide[i] = i >= 10 ? 5000000000LL : -3;
        int32_t i32got[2] = {0, 0};
        OK(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, wide, n, 1, MOJOLEARN_DTYPE_I64, NULL, 0,
                                MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                                NULL, NULL, NULL));
        REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, 2, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                      NULL, 0, 0, i32got, 2, 1, MOJOLEARN_DTYPE_I32, 0, NULL), "an int64 label 5e9 written as int32");
        EXPECT_TEXT("OverflowError: mojolearn core: a value does not fit the integer dtype the caller asked for "
                    "(refused, never wrapped): ask int64 or float64");
    }
    OK(mojolearn_member_free(family, state));
    /* the classifier target checks, in the Python door's words: a non-integral label, then NaN */
    double bad[n];
    memcpy(bad, labels, sizeof bad);
    bad[3] = 10.5;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, 1, k, kk, nn, ii, NULL, NULL, &family, &state));
    REFUSED(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, bad, n, 1, MOJOLEARN_DTYPE_F64, NULL, 0,
                                 MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                                 NULL, NULL, NULL), "a continuous label");
    EXPECT_TEXT("ValueError: Unknown label type: continuous. Maybe you are trying to fit a classifier, which expects discrete "
                "classes on a regression target with continuous values.");
    bad[3] = NAN;
    REFUSED(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, bad, n, 1, MOJOLEARN_DTYPE_F64, NULL, 0,
                                 MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                                 NULL, NULL, NULL), "a NaN label");
    /* decision (n) (lane W2-CORE's sweep): the core's refusal names Python's exception class first */
    EXPECT_TEXT("ValueError: Input y contains NaN or infinity (RandomForestClassifier).");

    /* FIT KEYWORDS: an unknown keyword is refused with Python's words; feature_importances_ (1 x d float32) is served
       by every fit (folded from the split gains at its first read, lane w520-s4a) */
    const char *bogus[1] = {"bogus"};
    int64_t fkk[1] = {MOJOLEARN_VALUE_BOOL};
    double yes[1] = {1};
    REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, state, "feature_importances_", NULL, 0, -1,
                                          &r, &c, &t), "feature_importances_ before a fit");
    REFUSED(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, labels, n, 1, MOJOLEARN_DTYPE_F64, NULL, 0,
                                 MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 1, bogus, fkk, yes,
                                 NULL, NULL, NULL), "fit(bogus=True)");
    EXPECT_TEXT("TypeError: RandomForestClassifier.fit() got an unexpected keyword argument 'bogus'");
    OK(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, labels, n, 1, MOJOLEARN_DTYPE_F64, NULL, 0,
                            MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL,
                            NULL, NULL));
    float importances[d] = {0, 0};
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, state, "feature_importances_", importances,
                                     (int64_t)sizeof importances, -1, &r, &c, &t));
    CHECK(r == 1 && c == d && t == MOJOLEARN_DTYPE_F32 && fabs(importances[0] + importances[1] - 1.0) <= 1e-4,
          "feature_importances_ %lld x %lld [%g, %g]", (long long)r, (long long)c, importances[0], importances[1]);
    OK(mojolearn_member_free(family, state));

    /* FLOAT64 WEIGHTS and FLOAT64 COLUMN-MAJOR OUTPUTS: a weighted forest regressor fitted with float32 weights and
       with the same weights as float64 predicts the same bits; its predictions written as float64 */
    float w32[n];
    double w64[n];
    for (int i = 0; i < n; i++) {
        w32[i] = (float)(1 + i % 3);
        w64[i] = (double)(1 + i % 3);
    }
    float p32[2] = {0, 0};
    double p64[2] = {0, 0};
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTREGRESSOR, 1, k, kk, nn, ii, NULL, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, fyr, n, 1, MOJOLEARN_DTYPE_F64, w32, n,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, 2, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, p32, 2, 1,
                             MOJOLEARN_DTYPE_F32, 0, NULL));
    OK(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, fyr, n, 1, MOJOLEARN_DTYPE_F64, w64, n,
                            MOJOLEARN_DTYPE_F64, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, 2, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, p64, 2, 1,
                             MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR, 0, NULL));
    CHECK(p64[0] == (double)p32[0] && p64[1] == (double)p32[1], "float64 weights / float64 output %g, %g vs %g, %g",
          p64[0], p64[1], p32[0], p32[1]);
    OK(mojolearn_member_free(family, state));
    /* a StandardScaler transform written as a float64 column-major matrix equals the float32 row-major one */
    {
        float x[SN * SD], z32[SN * SD];
        double z64[SN * SD];
        for (int i = 0; i < SN; i++) {
            x[i * SD] = (float)i * 0.5f;
            x[i * SD + 1] = (float)((i * 3) % 5) - 2.0f;
            x[i * SD + 2] = 10.0f + (float)((i % 2) * 4);
        }
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                         &state));
        OK(mojolearn_member_fit(family, state, x, SN, SD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32,
                                0, 0, MOJOLEARN_OP_TRANSFORM, z64, SN, SD, MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR,
                                0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, x, SN, SD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, z32,
                                 SN, SD, MOJOLEARN_DTYPE_F32, 0, NULL));
        for (int i = 0; i < SN; i++)
            for (int j = 0; j < SD; j++)
                CHECK(z64[i + j * SN] == (double)z32[i * SD + j], "column-major float64 fit_transform [%d,%d] %g vs %g",
                      i, j, z64[i + j * SN], z32[i * SD + j]);
        OK(mojolearn_member_free(family, state));
    }

    /* A MULTI-TARGET Ridge by name: predict is rows x 2, intercept_ one per target */
    {
        float rx[8] = {1, 0, 0, 1, 1, 1, 2, 1}, ry[8] = {1, 10, 2, 20, 3, 30, 4, 40}, rq[2] = {1, 0}, rp[2] = {0, 0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RIDGE, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, rx, 4, 2, MOJOLEARN_DTYPE_F32, ry, 4, 2, MOJOLEARN_DTYPE_F32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_PREDICT, 0, 0, 2, 2, NULL, &oc, &od));
        CHECK(oc == 2, "multi-target Ridge predict width %lld (expected 2)", (long long)oc);
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, rq, 1, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, rp, 1,
                                 2, MOJOLEARN_DTYPE_F32, 0, NULL));
        CHECK(fabs(rp[1] - 10.0 * rp[0]) <= 1e-3 * fabs(rp[1]), "multi-target Ridge predict [%g, %g] (the second is 10x)",
              rp[0], rp[1]);
        double intercepts[2] = {0, 0};
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RIDGE, state, "intercept_", intercepts, (int64_t)sizeof intercepts, -1,
                                         &r, &c, &t));
        CHECK(r == 1 && c == 2 && t == MOJOLEARN_DTYPE_F64 && fabs(intercepts[1] - 10.0 * intercepts[0]) <= 1e-3 * (1 + fabs(intercepts[1])),
              "multi-target Ridge.intercept_ %lld x %lld [%g, %g]", (long long)r, (long long)c, intercepts[0], intercepts[1]);
        /* an attribute in the caller's dtype and layout: coef_ (2 x 2) as a float64 column-major matrix */
        float coef32[4];
        double coef64[4];
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RIDGE, state, "coef_", coef32, (int64_t)sizeof coef32, -1, &r, &c,
                                         &t));
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RIDGE, state, "coef_", coef64, (int64_t)sizeof coef64,
                                         MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR, &r, &c, &t));
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                CHECK(coef64[i + j * 2] == (double)coef32[i * 2 + j], "coef_ as float64 column-major [%d,%d] %g vs %g",
                      i, j, coef64[i + j * 2], coef32[i * 2 + j]);
        int32_t features = -1;
        OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RIDGE, state, "n_features_in_", &features, (int64_t)sizeof features,
                                         MOJOLEARN_DTYPE_I32, &r, &c, &t));
        CHECK(features == 2 && t == MOJOLEARN_DTYPE_I64, "n_features_in_ as int32 %d (stored dtype %lld)", features,
              (long long)t);
        OK(mojolearn_member_free(family, state));
    }

    /* KMeans: n_clusters=0 AND max_iter='x': max_iter's kind is reported first (the Python door's order: the
       member's n_clusters >= 1 comes after the three integers' kind checks) */
    {
        enum { rows = 2 * KG };
        float kx[rows * KD];
        for (int g = 0; g < 2; g++)
            for (int i = 0; i < KG; i++)
                for (int j = 0; j < KD; j++)
                    kx[(g * KG + i) * KD + j] = (float)(g * 10) + (float)(((i + j) % 3) - 1) * 0.25f;
        const char *ok2[2] = {"n_clusters", "max_iter"}, *ot[2] = {NULL, "x"};
        int64_t okk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT}, oii[2] = {0, 0};
        double onn[2] = {0, 0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 2, ok2, okk, onn, oii, ot, NULL, &family, &state));
        REFUSED(mojolearn_member_fit(family, state, kx, rows, KD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                     MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
                "KMeans(n_clusters=0, max_iter='x').fit");
        EXPECT_TEXT("TypeError: 'str' object cannot be interpreted as an integer");
        OK(mojolearn_member_free(family, state));
    }

    /* max_features = 2**53 + 1: refused at fit against X's width with the EXACT count (never a rounded one) */
    {
        const char *mk[2] = {"n_estimators", "max_features"};
        int64_t mkk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, mii[2] = {5, 9007199254740993LL};
        double mnn[2] = {0, 0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, 2, mk, mkk, mnn, mii, NULL, NULL, &family,
                                         &state));
        REFUSED(mojolearn_member_fit(family, state, fx, n, d, MOJOLEARN_DTYPE_F32, labels, n, 1, MOJOLEARN_DTYPE_F64, NULL,
                                     0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                                     NULL, NULL, NULL, NULL), "RandomForestClassifier(max_features=2**53+1).fit");
        EXPECT_TEXT("ValueError: max_features=9007199254740993 is outside [1, 2]");
        OK(mojolearn_member_free(family, state));
    }
}

/* ---- the language-neutral conformance cases (capi/tests/conformance.cases, read by conformance_load.h) */

/* One estimator per process (tools/ops/capi_smoke_each.sh): a crash in one estimator's case then costs that
   estimator only. NULL = every estimator (the whole-smoke run). */
static const char *smoke_only = NULL;

/* ---- what every generic conformance case shares (lane cfix-shared; capi/tests/conformance_load.h) */

/* C29: an estimator the C path does not serve yet (skip kind c_pending, or its family unrouted) is refused by name at
 * NEW; any other estimator is served (skip kind no_refusal: every case runs but the parameter refusal). The kind is
 * read as its code, never as a text (lanes cfix-d, cfix-e: AgglomerativeClustering, PolynomialCountSketch, Isomap,
 * LocallyLinearEmbedding, MDS and ClassicalMDS construct, and were expected refused) */
static int case_refused_by_name(const mojolearn_conformance_case *k) {
    return k->skip_kind == MOJOLEARN_CONFORMANCE_SKIP_C_PENDING || k->skip_kind == MOJOLEARN_CONFORMANCE_SKIP_UNROUTED;
}

/* ABI 9 (lane R2's skip kind "spec", wired by lane P3-W1): a SPEC estimator (role spec or splitter: a make_scorer
 * specification, a splitter given as cv, a kernel object) has no fit to replay: its case is construction by name only
 * (a fit would run with NULL texts). conformance_load.h defines MOJOLEARN_CONFORMANCE_SKIP_SPEC. */
static int case_spec_only(const mojolearn_conformance_case *k) {
#ifdef MOJOLEARN_CONFORMANCE_SKIP_SPEC
    return k->skip_kind == MOJOLEARN_CONFORMANCE_SKIP_SPEC;
#else
    (void)k;
    return 0;
#endif
}

/* ABI 10 (lane W1C-GEN's skip kinds, wired by W1C-CAPI): a META whose case needs nested estimators (NESTED 5: an
 * estimator list, an estimator param that is not a spec, a required estimator) and a case the generic replay cannot
 * run (OWN_SMOKE 6: no fit method, HostGBDT fitted at NEW; a required value neither conformance_construct nor
 * conformance_fit gives, Sum / Product's kernel operands) are WHOLE skips of the generic replay: their own smoke
 * parts test them. */
static int case_nested_only(const mojolearn_conformance_case *k) {
    int skipped = 0;
#ifdef MOJOLEARN_CONFORMANCE_SKIP_NESTED
    skipped = skipped || k->skip_kind == MOJOLEARN_CONFORMANCE_SKIP_NESTED;
#endif
#ifdef MOJOLEARN_CONFORMANCE_SKIP_OWN_SMOKE
    /* lane SFIX-CORE: the generator names this kind OWN_SMOKE (tools/ops/gen_member_schema.py SKIP_KINDS 6); the
       NO_FIT this tested was never defined, so HostGBDT was driven through the fit case and crashed the smoke */
    skipped = skipped || k->skip_kind == MOJOLEARN_CONFORMANCE_SKIP_OWN_SMOKE;
#endif
    (void)k;
    return skipped;
}

/* the library's column (main reads it once, mojolearn_core_column; devices_case checks it) */
static int64_t column_device = -1, column_vendor = -1, column_mode = -1;

/* ABI 10: an estimator whose kernels exist on a GPU column only (the case's `gpu_only`; IVFIndex was, until its CPU
 * build was served, lane nf-pa): on the CPU library
 * the case constructs and its fit is refused in Python's ImportError words (core/neighbors_member.mojo), nothing after
 * (audit-p3-m-nbr SHARED NEED 3). */
static int case_gpu_only_here(const mojolearn_conformance_case *k) {
#ifdef MOJOLEARN_CONFORMANCE_FIT_LABEL_COUNTS
    return k->gpu_only && column_device == MOJOLEARN_DEVICE_CPU;
#else
    (void)k;
    return 0;
#endif
}

/* the case's construct values (conformance_construct: CNNClassifier's input_shape, MLP*'s random_state, ...) and, when
 * `key` is given, the case's one value for it; a key both name is passed once, with the case's value */
#define CONFORMANCE_MAX_NAMED (MOJOLEARN_CONFORMANCE_CONSTRUCT_MAX + 1)
typedef struct {
    int64_t n;
    const char *keys[CONFORMANCE_MAX_NAMED];
    int64_t kinds[CONFORMANCE_MAX_NAMED];
    double numbers[CONFORMANCE_MAX_NAMED];
    int64_t integers[CONFORMANCE_MAX_NAMED];
    const char *texts[CONFORMANCE_MAX_NAMED];
    const double *tuples[CONFORMANCE_MAX_NAMED];
} case_named;

static void case_values(const mojolearn_conformance_case *k, const char *key, int64_t kind, double number,
                        int64_t integer, const char *text, case_named *v) {
    v->n = 0;
    for (int64_t i = 0; i < k->construct_count && v->n < CONFORMANCE_MAX_NAMED - 1; i++) {
        if (key && !strcmp(key, k->construct_keys[i])) continue;
        v->keys[v->n] = k->construct_keys[i];
        v->kinds[v->n] = k->construct_kinds[i];
        v->numbers[v->n] = k->construct_numbers[i];
        v->integers[v->n] = k->construct_integers[i];
        v->texts[v->n] = k->construct_texts[i];
        v->tuples[v->n] = k->construct_tuples[i];
        v->n++;
    }
    if (key) {
        v->keys[v->n] = key;
        v->kinds[v->n] = kind;
        v->numbers[v->n] = number;
        v->integers[v->n] = integer;
        v->texts[v->n] = text;
        v->tuples[v->n] = NULL;
        v->n++;
    }
}

/* mojolearn_estimator_new_named of the case's estimator with the named values `v` */
static int64_t case_new(const mojolearn_conformance_case *k, const case_named *v, int64_t *family, int64_t *state) {
    return mojolearn_estimator_new_named(k->estimator, v->n, v->keys, v->kinds, v->numbers, v->integers, v->texts,
                                         v->tuples, family, state);
}

/* the case's fixture as its estimator's fit takes it: X rows x cols, y as the fit's inputs name it (int32 class codes
 * with their count, float32 targets, or none), X's step count for a rank-3 X (lane PASS2-WIRE: the recurrent
 * estimators read the fixture as n sequences of cols steps of one feature). Lane cfix-g SHARED FIX 1: a SERIES-MAJOR
 * fit (no X and a float y: the forecasters' "y:F32[s,o]", core/schema/forecast*.json) takes NO X and the fixture's y as
 * ONE series of `rows` observations; the label-only transformers (y codes / labels, no X) are left as they were. */
/* Lane SFIX-CORE: THE CASE'S CONFORMANCE FIT (schema conformance_fit / conformance_before_fit, tools/ops/
 * gen_member_schema.py `check_conformance_fit`): `k` keeps the case, so every fit of it (case_fit_call: the refusal
 * at its fit stage, the unknown keyword, the digest's fixture fits; the labels and targets fits) passes the case's
 * fit keywords (OrderedRMSE's permutation) after its X-less partial fit (AutoARIMA's search), and the fit forms
 * Y_COLUMN / Y_PAIRS give y as the estimator's fit reads it. */
typedef struct {
    const mojolearn_conformance_fixture *f;
    const float *x;
    int64_t x_rows, x_cols;
    const void *y;
    int64_t y_rows, y_cols, y_dtype, classes, x_flags;
    const mojolearn_conformance_case *k;
} case_fit;

#ifdef MOJOLEARN_CONFORMANCE_FIT_Y_PAIRS
/* Y_PAIRS: rows x 2 float32, each row's (class code, float y) (RandomSurvivalForest's (event, time)) */
static float case_y_pairs[2 * MOJOLEARN_CONFORMANCE_MAX_ROWS];
#endif

static case_fit case_fit_of(const mojolearn_conformance_case *k) {
    const mojolearn_conformance_fixture *f = &MOJOLEARN_CONFORMANCE_FIXTURES[k->fixture];
    case_fit c = {f, f->x, f->rows, f->cols, NULL, 0, 0, MOJOLEARN_DTYPE_F32, 0, 0, k};
    int64_t inputs = 0;
    OK(mojolearn_estimator_method(k->estimator, "fit", 0, NULL, 0, NULL, NULL, NULL, &inputs, NULL, NULL, NULL, NULL));
    if (inputs & MOJOLEARN_INPUT_Y_CODES) {
        c.y = f->y_codes;
        c.y_rows = f->rows;
        c.y_cols = 1;
        c.y_dtype = MOJOLEARN_DTYPE_I32;
        c.classes = f->classes;
    } else if (inputs & MOJOLEARN_INPUT_Y) {
        c.y = f->y;
        c.y_rows = f->rows;
        c.y_cols = 1;
    }
    if ((inputs & MOJOLEARN_INPUT_NO_X) && !(inputs & MOJOLEARN_INPUT_X) && (inputs & MOJOLEARN_INPUT_Y_CODES)) {
        /* a label-only transformer (LabelEncoder, LabelBinarizer): y alone, no X (audit-p3-m-prep SHARED NEED 8).
           lane rt-seq: a fit with an OPTIONAL X ("X:F32[n,t,f]?" sets NO_X beside X: the recurrent classifiers, whose
           fit(source=) takes no X) keeps the fixture's X, as Python's RNNClassifier.fit(X, y) takes it; NO_X alone
           sent the classifiers an X-less fit ("reads X as a dense host float32 view") */
        c.x = NULL;
        c.x_rows = 0;
        c.x_cols = 0;
    }
#ifdef MOJOLEARN_CONFORMANCE_FIT_LABEL_COUNTS
    /* lane W1C-GEN's fit form of the case (no name test): MultiLabelBinarizer's RAGGED INPUT, X each row's label count
       (one label a row: the fixture's y codes) */
    if (k->fit_form == MOJOLEARN_CONFORMANCE_FIT_LABEL_COUNTS) {
        static float ones[MOJOLEARN_CONFORMANCE_MAX_ROWS];
        for (int64_t i = 0; i < f->rows && i < MOJOLEARN_CONFORMANCE_MAX_ROWS; i++) ones[i] = 1.0f;
        c.x = ones;
        c.x_rows = f->rows;
        c.x_cols = 1;
    }
#endif
    /* lane SFIX-BIO: a fit with NO X input at all (a forecaster's series): an OPTIONAL X ("X:F32[n,d]?", which sets
       NO_X beside X: the AFT fitters' covariates) keeps the fixture's X and its rows x 1 y (was turned into a 1 x n
       series and refused: "durations must be one-dimensional") */
    if ((inputs & MOJOLEARN_INPUT_NO_X) && !(inputs & MOJOLEARN_INPUT_X) && (inputs & MOJOLEARN_INPUT_Y)
            && !(inputs & MOJOLEARN_INPUT_Y_CODES)) {
        c.x = NULL;
        c.x_rows = 0;
        c.x_cols = 0;
        c.y_rows = 1;
        c.y_cols = f->rows;
    }
    /* lane SFIX-TS: a fit whose inputs name no data at all (schema "inputs": [], NO_X without X or y: VAR, STL,
       ExponentialSmoothing, AutoARIMA, GEE, MixedLM, MixedGLM, UnobservedComponents) takes its arrays from the
       constructor (the case's conformance_construct, lent by the core at every FIT); the member refuses data given
       to it in Python's words ("VAR.fit() takes no data: endog is the constructor's"), so the case passes none */
    if ((inputs & MOJOLEARN_INPUT_NO_X) && !(inputs & (MOJOLEARN_INPUT_X | MOJOLEARN_INPUT_Y | MOJOLEARN_INPUT_Y_CODES))) {
        c.x = NULL;
        c.x_rows = 0;
        c.x_cols = 0;
        c.y = NULL;
        c.y_rows = 0;
        c.y_cols = 0;
    }
    /* lane SFIX-TS: a forecaster that takes its times beside the series (ProphetForecaster "X:given[o]",
       "y:F32[s,o]"; fixture series_times) reads y SERIES-MAJOR (one series of `rows` observations, 1 x rows) and X
       as the rows' times: rows x 1 y gave the member one observation against rows times ("y and t lengths differ") */
    if ((inputs & MOJOLEARN_INPUT_X) && (inputs & MOJOLEARN_INPUT_Y) && !(inputs & MOJOLEARN_INPUT_Y_CODES) &&
        !strcmp(f->name, "series_times")) {
        c.y_rows = 1;
        c.y_cols = f->rows;
    }
#ifdef MOJOLEARN_CONFORMANCE_FIT_Y_PAIRS
    if (k->fit_form == MOJOLEARN_CONFORMANCE_FIT_Y_COLUMN) {
        /* no X; y the fixture's float y, one value per row (rows x 1: KaplanMeierFitter's durations) */
        c.x = NULL;
        c.x_rows = 0;
        c.x_cols = 0;
        c.y = f->y;
        c.y_rows = f->rows;
        c.y_cols = 1;
        c.y_dtype = MOJOLEARN_DTYPE_F32;
        c.classes = 0;
    } else if (k->fit_form == MOJOLEARN_CONFORMANCE_FIT_Y_PAIRS) {
        for (int64_t i = 0; i < f->rows && i < MOJOLEARN_CONFORMANCE_MAX_ROWS; i++) {
            case_y_pairs[2 * i] = (float)f->y_codes[i];
            case_y_pairs[2 * i + 1] = f->y[i];
        }
        c.y = case_y_pairs;
        c.y_rows = f->rows;
        c.y_cols = 2;
        c.y_dtype = MOJOLEARN_DTYPE_F32;
        c.classes = 0;
    }
#endif
    c.x_flags = (inputs & MOJOLEARN_INPUT_X3) ? MOJOLEARN_X_STEPS(f->cols) : 0;
#ifdef MOJOLEARN_CONFORMANCE_FIT_EPOCHS
    /* lane SFIX-BIO: an epochs x channels x times fit that takes each epoch's covariance (SPoC) reads the fixture as
       n epochs of ONE channel x cols samples: the generic n x cols x 1 gives every epoch one sample, whose
       n / (n - 1) unbiasing MNE divides by zero (the core refused it as B not positive definite) */
    if (k->fit_form == MOJOLEARN_CONFORMANCE_FIT_EPOCHS && (inputs & MOJOLEARN_INPUT_X3))
        c.x_flags = MOJOLEARN_X_STEPS(1);
#endif
    return c;
}

/* the most fit keywords one generic fit passes: the case's conformance_fit keywords and one of the case's own */
#define CASE_FIT_KEYWORDS_MAX (MOJOLEARN_CONFORMANCE_CONSTRUCT_MAX + 1)

/* mojolearn_member_fit of the case's fit shape with the case's conformance_fit keywords and `n_keywords` more (the
 * unknown keyword `bogus`); first the case's X-less partial fit when it names one (lane SFIX-CORE) */
static int64_t case_fit_call(int64_t family, int64_t state, const case_fit *c, int64_t n_keywords,
                             const char *const *keywords, const int64_t *kinds, const double *numbers) {
    const char *keys[CASE_FIT_KEYWORDS_MAX];
    int64_t key_kinds[CASE_FIT_KEYWORDS_MAX], integers[CASE_FIT_KEYWORDS_MAX];
    double key_numbers[CASE_FIT_KEYWORDS_MAX];
    const char *texts[CASE_FIT_KEYWORDS_MAX];
    const double *tuples[CASE_FIT_KEYWORDS_MAX];
    int64_t n = 0;
#ifdef MOJOLEARN_CONFORMANCE_FIT_Y_PAIRS
    if (c->k != NULL && c->k->before_fit) {
        /* conformance_before_fit (audit-p3-n-autoarima): the stage the estimator's fit needs first (AutoARIMA.search),
           X-less and keyword-free */
        int64_t rc = mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32,
                                          NULL, 0, MOJOLEARN_DTYPE_F32, 0, c->k->before_fit, 0, NULL, 0, 0, 0, 0, NULL,
                                          NULL, NULL, NULL, NULL, NULL);
        if (rc != 0) return rc;
    }
    for (int64_t i = 0; c->k != NULL && i < c->k->fit_keyword_count && n < CASE_FIT_KEYWORDS_MAX - 1; i++, n++) {
        keys[n] = c->k->fit_keyword_keys[i];
        key_kinds[n] = c->k->fit_keyword_kinds[i];
        key_numbers[n] = c->k->fit_keyword_numbers[i];
        integers[n] = c->k->fit_keyword_integers[i];
        texts[n] = c->k->fit_keyword_texts[i];
        tuples[n] = c->k->fit_keyword_tuples[i];
    }
#endif
    for (int64_t i = 0; i < n_keywords && n < CASE_FIT_KEYWORDS_MAX; i++, n++) {
        keys[n] = keywords[i];
        key_kinds[n] = kinds[i];
        key_numbers[n] = numbers[i];
        integers[n] = (int64_t)numbers[i];
        texts[n] = NULL;
        tuples[n] = NULL;
    }
    return mojolearn_member_fit(family, state, c->x, c->x_rows, c->x_cols, MOJOLEARN_DTYPE_F32, c->y, c->y_rows,
                                c->y_cols, c->y_dtype, NULL, 0, MOJOLEARN_DTYPE_F32, c->classes, c->x_flags, 0, NULL, 0,
                                0, 0, n, n ? keys : NULL, n ? key_kinds : NULL, n ? key_numbers : NULL,
                                n ? integers : NULL, n ? texts : NULL, n ? tuples : NULL);
}

/* mojolearn_member_fit of the case's fit with y given as the caller gives it (`y` rows x y_cols of y_dtype, classes):
   the labels / targets fits, with the case's conformance_fit keywords (lane SFIX-CORE) */
static int64_t case_fit_y(int64_t family, int64_t state, const case_fit *c, const void *y, int64_t y_cols,
                          int64_t y_dtype, int64_t classes) {
    case_fit given = *c;
    given.y = y;
    given.y_rows = c->f->rows;
    given.y_cols = y_cols;
    given.y_dtype = y_dtype;
    given.classes = classes;
    return case_fit_call(family, state, &given, 0, NULL, NULL, NULL);
}

static void conformance_case(void) {
    CHECK(MOJOLEARN_CONFORMANCE_HASH == MOJOLEARN_SCHEMA_HASH, "conformance cases of schema %lld, header %lld",
          (long long)MOJOLEARN_CONFORMANCE_HASH, (long long)MOJOLEARN_SCHEMA_HASH);
    for (int c = 0; c < MOJOLEARN_CONFORMANCE_COUNT; c++) {
        const mojolearn_conformance_case *k = &MOJOLEARN_CONFORMANCE[c];
        if (smoke_only && strcmp(smoke_only, k->estimator)) continue;
        int64_t family = -1, state = 0;
        /* ABI 8 (spec C29): an estimator the C path does not serve yet (c_pending, or its family unrouted) is refused
         * by name at NEW, before any parameter check (C27, C31): the case is that refusal, nothing else */
        if (case_refused_by_name(k)) {
            REFUSED(mojolearn_estimator_new_named(k->estimator, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state),
                    k->estimator);
            continue;
        }
        if (case_spec_only(k)) {
            /* a SPEC value: made by name with the case's construct values, freed; nothing to fit */
            case_named spec;
            case_values(k, NULL, 0, 0.0, 0, NULL, &spec);
            OK(case_new(k, &spec, &family, &state));
            OK(mojolearn_member_free(family, state));
            continue;
        }
        if (case_nested_only(k)) continue;  /* ABI 10: a META's or a no-fit estimator's own part tests it */
        if (case_gpu_only_here(k)) {
            /* ABI 10 (audit-p3-m-nbr SHARED NEED 3): constructed on the CPU library, its fit refused (needs a GPU) */
            case_named only;
            case_values(k, NULL, 0, 0.0, 0, NULL, &only);
            OK(case_new(k, &only, &family, &state));
            case_fit gfit = case_fit_of(k);
            REFUSED(case_fit_call(family, state, &gfit, 0, NULL, NULL, NULL), k->estimator);
            CHECK(strstr(last_error(), "needs a GPU") != NULL, "%s on a CPU library: %s", k->estimator, last_error());
            OK(mojolearn_member_free(family, state));
            continue;
        }
        /* the case's fixture (C29: shared, counts, positive_y, one_feature, square or series) as its fit takes it */
        case_fit fit = case_fit_of(k);
        const mojolearn_conformance_fixture *f = fit.f;
        case_named v;
        /* the defaults (with the case's construct values) */
        case_values(k, NULL, 0, 0.0, 0, NULL, &v);
        OK(case_new(k, &v, &family, &state));
        OK(mojolearn_member_free(family, state));
        /* the one refusal, at its stage, with the exact text (none for a no_refusal estimator) */
        if (k->param) {
            case_values(k, k->param, k->kind, k->number, k->integer, k->text, &v);
            state = 0;
            if (k->stage == 0) {
                REFUSED(case_new(k, &v, &family, &state), k->estimator);
                EXPECT_TEXT(k->refusal);
                continue;
            }
            OK(case_new(k, &v, &family, &state));
            REFUSED(case_fit_call(family, state, &fit, 0, NULL, NULL, NULL), k->estimator);
            EXPECT_TEXT(k->refusal);
            OK(mojolearn_member_free(family, state));
        }
        /* ABI 6: an unknown fit keyword, refused with Python's words, before anything is read */
        case_values(k, NULL, 0, 0.0, 0, NULL, &v);
        OK(case_new(k, &v, &family, &state));
        if (state == 0) continue;  /* the construction's FAIL is printed; nothing after it has a state (lane SFIX-CORE) */
        const char *bogus[1] = {"bogus"};
        int64_t bool_kind[1] = {MOJOLEARN_VALUE_BOOL};
        double yes[1] = {1};
        REFUSED(case_fit_call(family, state, &fit, 1, bogus, bool_kind, yes), k->estimator);
        EXPECT_TEXT(k->unknown_keyword);
        /* ABI 6: numeric labels (the codes x 10, float64): predicted back as labels, classes_ [0, 10] */
        if (k->labels) {
            double labels[MOJOLEARN_CONFORMANCE_MAX_ROWS], predicted[MOJOLEARN_CONFORMANCE_MAX_ROWS];
            double classes2[2] = {-1, -1};
            for (int64_t i = 0; i < f->rows; i++) labels[i] = 10.0 * f->y_codes[i];
            OK(case_fit_y(family, state, &fit, labels, 1, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS));
            OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, fit.x, fit.x_rows, fit.x_cols,
                                     MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, predicted, f->rows, 1,
                                     MOJOLEARN_DTYPE_F64, fit.x_flags, NULL));
            for (int64_t i = 0; i < f->rows; i++)
                CHECK(predicted[i] == 0.0 || predicted[i] == 10.0, "%s labelled predict row %lld: %g", k->estimator,
                      (long long)i, predicted[i]);
            int64_t r = 0, cc = 0, t = -1;
            OK(mojolearn_estimator_attribute(k->estimator, state, "classes_", classes2, (int64_t)sizeof classes2, -1, &r,
                                             &cc, &t));
            CHECK(cc == 2 && t == MOJOLEARN_DTYPE_F64 && classes2[0] == 0.0 && classes2[1] == 10.0,
                  "%s classes_ [%g, %g]", k->estimator, classes2[0], classes2[1]);
        }
        /* ABI 6: a target axis: two targets (y and 2 y), predicted as two columns */
        if (k->targets) {
            float y2[2 * MOJOLEARN_CONFORMANCE_MAX_ROWS];
            for (int64_t i = 0; i < f->rows; i++) {
                y2[2 * i] = f->y[i];
                y2[2 * i + 1] = 2.0f * f->y[i];
            }
            OK(case_fit_y(family, state, &fit, y2, k->targets, MOJOLEARN_DTYPE_F32, 0));
            int64_t oc = -1, od = -1;
            OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_PREDICT, 0, 0, fit.x_cols, k->targets, NULL, &oc,
                                        &od));
            CHECK(oc == k->targets, "%s predict width %lld (expected %lld)", k->estimator, (long long)oc,
                  (long long)k->targets);
        }
        OK(mojolearn_member_free(family, state));
    }
}

/* ---- ABI 7 (lane CAPI-DEVICES): the library's column, the device / mode rule, capabilities, the fitted digest.
 * Every case above makes its members with MOJOLEARN_DEVICE_DEFAULT, so on a GPU library (tools/ops/capi_smoke.sh
 * --target T --mode M, on a box with that GPU) the whole smoke runs on the GPU column: those are the GPU cases. */

/* (the library's column words are declared above the conformance helpers: case_gpu_only_here reads them) */

/* the conformance cases' ABI 7 part (the E records' device / mode: device_*, mode_*), on this library's column */
static void column_conformance_case(void) {
    for (int c = 0; c < MOJOLEARN_CONFORMANCE_COUNT; c++) {
        const mojolearn_conformance_case *k = &MOJOLEARN_CONFORMANCE[c];
        if (smoke_only && strcmp(smoke_only, k->estimator)) continue;
        /* C29: refused by name at NEW (conformance_case checks it); a no_refusal estimator is served: its cases run */
        if (case_refused_by_name(k) || case_spec_only(k) || case_nested_only(k) || case_gpu_only_here(k)) continue;
        int64_t family = -1, state = 0;
        case_named v;
        if (k->device_param) {
            const char *own = column_device == MOJOLEARN_DEVICE_CPU ? "cpu" : "gpu";
            const char *bad = column_device == MOJOLEARN_DEVICE_CPU ? "gpu" : "cpu";
            const char *want = column_device == MOJOLEARN_DEVICE_CPU ? k->device_on_cpu : k->device_on_gpu;
            case_values(k, k->device_param, MOJOLEARN_VALUE_TEXT, 0.0, 0, own, &v);
            OK(case_new(k, &v, &family, &state));
            OK(mojolearn_member_free(family, state));
            state = 0;
            if (k->device_stage == 0 && column_device == MOJOLEARN_DEVICE_CPU) {
                case_values(k, k->device_param, MOJOLEARN_VALUE_TEXT, 0.0, 0, bad, &v);
                REFUSED(case_new(k, &v, &family, &state), k->estimator);
                EXPECT_TEXT(want);
            } else if (k->device_stage == 0) {
                /* fix-py audit: device='cpu' on a GPU library is SERVED (the case's on_gpu "served": the GPU
                 * library forwards to the CPU library beside it, core/column_forward.mojo) where the family's
                 * devices mask holds the CPU bit; it was expected refused, a CPU request turned into a refusal */
                int64_t devices = 0;
                OK(mojolearn_member_capabilities(family, 0, NULL, &devices, NULL));
                case_values(k, k->device_param, MOJOLEARN_VALUE_TEXT, 0.0, 0, bad, &v);
                int64_t rc = case_new(k, &v, &family, &state);
                if (devices & ((int64_t)1 << MOJOLEARN_DEVICE_CPU)) {
                    CHECK(rc == 0, "%s device='cpu' on a GPU library with the CPU library beside: %s", k->estimator,
                          last_error());
                    if (rc == 0) OK(mojolearn_member_free(family, state));
                } else {
                    CHECK(rc != 0, "%s device='cpu' was served on a GPU library with no CPU library beside",
                          k->estimator);
                }
                state = 0;
            }
        }
        if (k->mode_param) {
            const char *other = column_mode == MOJOLEARN_MODE_FAST ? "identical" : "fast";
            /* one rule on every platform: a fast library refuses 'identical'; an identical library answers 'fast' */
            const char *want = k->mode_on_fast;
            int refused = column_mode == MOJOLEARN_MODE_FAST;
            case_values(k, k->mode_param, MOJOLEARN_VALUE_TEXT, 0.0, 0, other, &v);
            OK(case_new(k, &v, &family, &state));
            case_fit fit = case_fit_of(k);
            int64_t rc = case_fit_call(family, state, &fit, 0, NULL, NULL, NULL);
            if (refused) {
                CHECK(rc != 0, "%s numeric_mode='%s' was not refused on this column", k->estimator, other);
                if (rc != 0) EXPECT_TEXT(want);
            } else {
                CHECK(rc == 0, "%s numeric_mode='fast' on an identical library: %s", k->estimator, last_error());
            }
            OK(mojolearn_member_free(family, state));
        }
    }
}

static int is_hex64(const char *text, int64_t length) {
    if (length != 64 || (int64_t)strlen(text) != 64) return 0;
    for (int i = 0; i < 64; i++)
        if (!((text[i] >= '0' && text[i] <= '9') || (text[i] >= 'a' && text[i] <= 'f'))) return 0;
    return 1;
}

/* lane CAPI-STATE (spec C45), lane M-DIGEST: the C digest (the core's) is served for every served estimator (its
 * case's `digest` 1), never another digest under the same name. The words every refusal carries after the
 * estimator's name (a state of mojolearn_member_new): */
#define DIGEST_REFUSED_WORDS "has no digest_ through the C library yet"

/* the conformance case of the estimator named `est` (NULL: none) */
static const mojolearn_conformance_case *case_of_estimator(const char *est) {
    for (int c = 0; c < MOJOLEARN_CONFORMANCE_COUNT; c++)
        if (strcmp(MOJOLEARN_CONFORMANCE[c].estimator, est) == 0) return &MOJOLEARN_CONFORMANCE[c];
    return NULL;
}

/* the digest of a fitted state of `est` (identical library) into text (65 bytes): 1 and 64 lowercase hex digits when
 * its case says the digest is served, else 0 and the refusal in its words checked (text left empty). Every smoke
 * part that reads a digest goes through here, so a served estimator must answer and a refused one must refuse. */
static int digest_or_refused(const char *est, int64_t family, int64_t state, char *text) {
    int64_t length = 0;
    const mojolearn_conformance_case *k = case_of_estimator(est);
    CHECK(k != NULL, "%s has no conformance case (its digest is served or refused by its case)", est);
    text[0] = '\0';
    /* lane SFIX-CORE: THE CORE'S RULE (core/member_digest.mojo module note, lane M-DIGEST: "one for every estimator;
     * no per-class tables"): every estimator the library SERVES answers the digest; only one it refuses by name at
     * NEW (c_pending / unrouted) has none, and no state of it exists. A whole-skip case (spec, nested, own_smoke)
     * carries digest 0 in conformance.h only because the generator writes no ABI 7 field for it: it is served,
     * so its digest is answered (was refused here: the old spec C45 per-class contract, p3gbdt OrderedRMSE) */
    if (k != NULL && !k->digest && case_refused_by_name(k)) {
        REFUSED(mojolearn_member_digest(family, state, text, 65, &length), "a digest the schema does not describe");
        CHECK(strstr(last_error(), DIGEST_REFUSED_WORDS) != NULL, "%s digest refusal: %s", est, last_error());
        text[0] = '\0';
        return 0;
    }
    OK(mojolearn_member_digest(family, state, text, 65, &length));
    CHECK(is_hex64(text, length), "%s digest '%s' (length %lld) is not 64 lowercase hex digits", est, text,
          (long long)length);
    return 1;
}

/* fit the case's estimator by name with its defaults and its construct values (C29 conformance_construct: a fixed
 * seed for MLP*, a shape for CNNClassifier, ...) on its fixture as its fit takes it (`case_fit_of`), its digest into
 * text (65 bytes; empty when the case's digest is refused, in words); the state is freed */
static void fixture_digest(const mojolearn_conformance_case *k, char *text) {
    int64_t family = -1, state = 0;
    text[0] = '\0';
    case_named v;
    case_values(k, NULL, 0, 0.0, 0, NULL, &v);
    OK(case_new(k, &v, &family, &state));
    if (state == 0) return;  /* the construction's FAIL is printed (lane SFIX-CORE) */
    case_fit fit = case_fit_of(k);
    int64_t rc = case_fit_call(family, state, &fit, 0, NULL, NULL, NULL);
    CHECK(rc == 0, "%s fixture fit: %s", k->estimator, last_error());
    if (rc == 0) (void)digest_or_refused(k->estimator, family, state, text);
    OK(mojolearn_member_free(family, state));
}

static void devices_case(void) {
    OK(mojolearn_core_column(&column_device, &column_vendor, &column_mode));
    printf("capi_smoke: library column device %lld vendor %lld mode %lld\n", (long long)column_device,
           (long long)column_vendor, (long long)column_mode);
    CHECK(column_device == MOJOLEARN_DEVICE_CPU ? column_vendor == MOJOLEARN_VENDOR_CPU
                                                : (column_vendor >= MOJOLEARN_VENDOR_METAL && column_vendor <= MOJOLEARN_VENDOR_HIP),
          "column device %lld with vendor %lld", (long long)column_device, (long long)column_vendor);
    CHECK(column_mode == MOJOLEARN_MODE_IDENTICAL || column_mode == MOJOLEARN_MODE_FAST, "column mode %lld",
          (long long)column_mode);
    /* the library's own device and mode, and None (DEFAULT), route; the other column's device is refused in words */
    OK(mojolearn_member_route_check(MOJOLEARN_FAMILY_FOREST, column_device, column_mode));
    OK(mojolearn_member_route_check(MOJOLEARN_FAMILY_FOREST, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
    int64_t other = column_device == MOJOLEARN_DEVICE_CPU ? MOJOLEARN_DEVICE_GPU : MOJOLEARN_DEVICE_CPU;
    REFUSED(mojolearn_member_route_check(MOJOLEARN_FAMILY_SCALER, other, MOJOLEARN_MODE_DEFAULT), "the other column");
    int64_t state = 0;
    double none[1] = {0.0};
    REFUSED(mojolearn_member_new(MOJOLEARN_FAMILY_SCALER, none, 1, other, &state), "NEW on the other column");
    /* the mode rule, one on every platform: identical asked of a fast library is refused; fast asked of an
     * identical one runs (its identical kernels answer it) */
    if (column_mode == MOJOLEARN_MODE_FAST) {
        REFUSED(mojolearn_member_route_check(MOJOLEARN_FAMILY_SCALER, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_IDENTICAL),
                "identical on a fast library");
    } else {
        OK(mojolearn_member_route_check(MOJOLEARN_FAMILY_SCALER, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_FAST));
    }
    /* capabilities: the devices and modes this library serves a routed family on, none for an unrouted one */
    int64_t mask = 0, devices = -1, modes = -1;
    OK(mojolearn_member_capabilities(MOJOLEARN_FAMILY_SCALER, 0, &mask, &devices, &modes));
    CHECK(devices == ((int64_t)1 << column_device), "scaler devices mask %lld", (long long)devices);
    CHECK((modes & ((int64_t)1 << column_mode)) != 0, "scaler modes mask %lld", (long long)modes);
    CHECK((mask & MOJOLEARN_CAN_FIT) != 0, "scaler capability mask %lld", (long long)mask);
    /* Search (40): unrouted on every column (ABI 9: Ensemble (39) is routed now, lane E0's route row) */
    OK(mojolearn_member_capabilities(MOJOLEARN_FAMILY_SEARCH, 0, NULL, &devices, &modes));
    CHECK(devices == 0 && modes == 0, "an unrouted family serves devices %lld modes %lld", (long long)devices,
          (long long)modes);
    int64_t family = -1, length = 0;
    if (column_mode == MOJOLEARN_MODE_FAST) {
        /* a fast library's state has no digest, in `digest_`'s words (fast promises no identical bits) */
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                         &state));
        OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, MOJOLEARN_CONFORMANCE_ROWS,
                                MOJOLEARN_CONFORMANCE_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        char text[65];
        REFUSED(mojolearn_member_digest(family, state, text, 65, &length), "a digest of a fast library's state");
        EXPECT_TEXT("AttributeError: digest_ exists in identical mode only: fast mode promises no identical bits, so a "
                    "fast model has no digest");
        OK(mojolearn_member_free(family, state));
        return;
    }
    /* the fitted digest: a function of the fit (two equal fits, one digest), printed per estimator so the columns'
     * digests of one source can be compared (the release's verification compares them, not this test) */
    for (int c = 0; c < MOJOLEARN_CONFORMANCE_COUNT; c++) {
        const mojolearn_conformance_case *k = &MOJOLEARN_CONFORMANCE[c];
        /* C29: not served yet; a SPEC has no fit; ABI 10: a META / no-fit estimator, a GPU-only one on the CPU */
        if (case_refused_by_name(k) || case_spec_only(k) || case_nested_only(k) || case_gpu_only_here(k)) continue;
        const char *est = k->estimator;
        char a[65], b[65];
        fixture_digest(k, a);
        fixture_digest(k, b);
        CHECK(strcmp(a, b) == 0, "%s: two equal fits gave digests %s and %s", est, a, b);
        /* served: the core's digest (lane M-DIGEST); refused: the case's refusal, in words */
        printf("capi_smoke: digest %s %s\n", est, k->digest ? a : "refused");
    }
    /* the digest's refusals: a short buffer (nothing written), an unfitted state; the length alone with buf NULL */
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    char small[8] = "unset";
    REFUSED(mojolearn_member_digest(family, state, small, (int64_t)sizeof small, &length), "an unfitted state");
    OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, MOJOLEARN_CONFORMANCE_ROWS, MOJOLEARN_CONFORMANCE_COLS,
                            MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0,
                            NULL, NULL, NULL, NULL, NULL, NULL));
    REFUSED(mojolearn_member_digest(family, state, small, (int64_t)sizeof small, &length), "a short digest buffer");
    CHECK(strcmp(small, "unset") == 0, "a refused digest wrote '%s'", small);
    OK(mojolearn_member_digest(family, state, NULL, 0, &length));
    CHECK(length == 64, "the digest's length %lld", (long long)length);
    OK(mojolearn_member_free(family, state));
}

/* ---- lane SFIX-CORE: THE GENERIC SAVE / RESTORE KEEPS THE FITTED SHAPE, one estimator of every family
 *
 * mojolearn_core.h "SAVE = for i in 0 .. count-1: export by index" and "RESTORE = new, then import every exported (name,
 * block), the last with MOJOLEARN_IMPORT_DONE", as every generated adapter walks it (rust/mojolearn/src/runtime.rs
 * save_state / restore_state). For the first served conformance estimator of each member family: its fixture fitted
 * with its construct values and conformance fit, saved by the walk, restored into a NEW state made by name with the
 * same values; the restored state answers mojolearn_member_shape and n_features_in_ (when the schema serves it) as the
 * fitted one did, and its predict (else transform) writes the fitted state's values. Before, a family without a
 * fitted-shape reading of its own (naive Bayes, trees, Dart, GP, neighbors, SGD, ...: 21 estimators in the Rust
 * adapter's run) refused every shape read of a restored state ("no fitted-shape reading for the <family> member
 * family"); the walk now carries block MOJOLEARN_BLOCK_FITTED_SHAPE. A family whose class has no save (its member
 * exports by name only) is skipped with the member's words printed. */
/* a bound on a SAVE walk's block count (a corrupt count is caught, nothing is sized from it). Lane SFIX-BIO: 1024,
 * was 64: CauseSpecificCoxFitter's walk is 40 + causes x (2 + its Cox blocks) (survx/survx_member.mojo
 * SURVX_CS_CAUSE_BASE: fitters_, every cause's whole model), 80 for the fixture's two causes; the walk stopped at 64,
 * never sent IMPORT_DONE and the restored state answered NotFittedError */
#define RESTORE_MAX_BLOCKS 1024

static int64_t restore_bytes(int64_t rows, int64_t cols, int64_t dtype) {
    int64_t width = (dtype == MOJOLEARN_DTYPE_F64 || dtype == MOJOLEARN_DTYPE_I64) ? 8
                    : (dtype == MOJOLEARN_DTYPE_U8 || dtype == MOJOLEARN_DTYPE_TEXT) ? 1
                    : (dtype == MOJOLEARN_DTYPE_F16 || dtype == MOJOLEARN_DTYPE_BF16) ? 2 : 4;
    return rows * cols * width;
}

/* the fitted state's predict (else transform) into a malloc'ed float64 buffer (*n its values); NULL: neither, or
 * the call was refused: then `refusal` holds the core's words (lane SFIX-RESTORE: a state that keeps no prediction
 * data refuses its predict, as the old Python class's does: SpectralClustering(prediction_data=False),
 * bindings/member_spectral_boundary_door.mojo `_spectral_state`; AgglomerativeClustering of linkage 'ward',
 * hierarchy/hierarchy_member.mojo `_predict`; the restored state must then refuse in the same words) */
/* Lane w17-core (c.log, every "the fitted state refuses its answer" row): the answer is asked as an adapter asks it:
 * the method's query word in the flags (SLearner's predict is PREDICT query 2), y given when the method takes y
 * (RegressOut.transform's covariates, MultiLabelBinarizer.transform's labels: refused "needs the covariates" / "y holds
 * 0" without it), and its PRESENTED FORM (mojolearn_member_output_form) deciding the call: a dst for the DST forms, the
 * call's RESULT for an output only its call sizes (the causal and survx members, Pelt.predict: refused "has no
 * operation 8" / "not sized before the call" by the bare mojolearn_member_outputs ask), EVERY public field read in
 * order into one word list (lane w21-audit: was the first field only, and a TEXT or zero-width first field gave no
 * words and no refusal, so a restored state answering otherwise passed: each field now adds its rows and cols, then its
 * values as float64, a TEXT field its bytes, a zero-width one nothing more; an ESTIMATOR field (a handle, another on
 * each state) its shape only). A method the state's settings leave out (DBSCAN / LOF predict: scikit-learn's
 * available_if) stays refused alike on both states. */
static double *restore_result_field(int64_t result, int64_t *n, char *refusal, size_t cap) {
    int64_t count = 0, len = 0, used = 0, room = 16;
    char name[256];
    double *words = NULL;
    if (mojolearn_result_count(result, &count) != 0 || count < 1) {
        snprintf(refusal, cap, "result: %s", count < 1 ? "no public field" : last_error());
        mojolearn_result_free(result);
        return NULL;
    }
    words = (double *)calloc((size_t)room, sizeof(double));
    for (int64_t f = 0; f < count && words != NULL; f++) {
        int64_t r = 0, c = 0, t = -1;
        if (mojolearn_result_name(result, f, name, (int64_t)sizeof name, &len) != 0 ||
            mojolearn_result_get(result, name, NULL, 0, -1, &r, &c, &t) != 0) {
            snprintf(refusal, cap, "result field %lld: %s", (long long)f, last_error());
            free(words);
            words = NULL;
            break;
        }
        int text = t == MOJOLEARN_DTYPE_TEXT;
        int64_t m = (t == MOJOLEARN_DTYPE_ESTIMATOR || t == MOJOLEARN_DTYPE_NONE || c == MOJOLEARN_COLS_ZERO_WIDTH) ? 0
                    : text ? c : r * (c > 0 ? c : 1);
        if (m < 0) m = 0;
        if (used + 2 + m > room) {
            while (used + 2 + m > room) room *= 2;
            double *grown = (double *)realloc(words, (size_t)room * sizeof(double));
            if (grown == NULL) {
                snprintf(refusal, cap, "result %s: out of memory", name);
                free(words);
                words = NULL;
                break;
            }
            words = grown;
        }
        words[used++] = (double)r;
        words[used++] = (double)c;
        if (m == 0) continue;
        int64_t rc;
        if (text) {
            unsigned char *bytes = (unsigned char *)malloc((size_t)m);
            rc = bytes == NULL ? -1 : mojolearn_result_get(result, name, bytes, m, -1, &r, &c, &t);
            for (int64_t i = 0; rc == 0 && i < m; i++) words[used + i] = (double)bytes[i];
            free(bytes);
        } else {
            rc = mojolearn_result_get(result, name, words + used, m * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64, &r,
                                      &c, &t);
        }
        if (rc != 0) {
            snprintf(refusal, cap, "result %s: %s", name, last_error());
            free(words);
            words = NULL;
            break;
        }
        used += m;
    }
    if (words != NULL) *n = used;
    mojolearn_result_free(result);
    return words;
}

static double *restore_answer(const char *est, int64_t family, int64_t state, const case_fit *fit, int64_t *n,
                              char *refusal, size_t cap) {
    int64_t op = -1, inputs = 0, query = -1;
    *n = 0;
    refusal[0] = '\0';
    if (mojolearn_estimator_method(est, "predict", 0, NULL, 0, NULL, &op, NULL, &inputs, NULL, NULL, NULL, &query) != 0) {
        op = -1;
        inputs = 0;
        query = -1;
        if (mojolearn_estimator_method(est, "transform", 0, NULL, 0, NULL, &op, NULL, &inputs, NULL, NULL, NULL,
                                       &query) != 0)
            op = -1;
    }
    if (op < 0 || fit->x == NULL) return NULL;
    int with_y = fit->y != NULL && (inputs & (MOJOLEARN_INPUT_Y | MOJOLEARN_INPUT_Y_CODES | MOJOLEARN_INPUT_Y_LABELS)) &&
                 !(inputs & MOJOLEARN_INPUT_Y_OPTIONAL);
    const void *y = with_y ? fit->y : NULL;
    int64_t y_rows = with_y ? fit->y_rows : 0, y_cols = with_y ? fit->y_cols : 0;
    int64_t flags = fit->x_flags | (query >= 0 ? query + 1 : 0);
    int64_t form[8] = {0};
    if (mojolearn_member_output_form(family, state, op, flags, fit->x_rows, fit->x_cols, y_cols, with_y ? fit->y_dtype : -1,
                                     form) != 0) {
        snprintf(refusal, cap, "sizing: %s", last_error());
        return NULL;
    }
    /* a dst for the DST form and the KEYWORDS form (a call without keywords takes a dst); a y-taking call reads its
       RESULT (mojolearn_member_call takes y for SCORE only) */
    if (with_y || (form[7] != MOJOLEARN_CALL_FORM_DST && form[7] != MOJOLEARN_CALL_FORM_KEYWORDS)) {
        int64_t result = 0;
        /* lane w19-core (cpc1-0094 c.log "restore Pelt: ... Pelt.predict() missing 1 required positional argument:
           'pen'"): a method whose keyword is REQUIRED (no default) is asked with it: the core names it in Python's
           binding words, and it is sent once as the number 1 (Pelt's pen; the same value on the fitted and the restored
           state, so the comparison is the restore's, never the value's) */
        char required[64];
        required[0] = '\0';
        for (int attempt = 0; attempt < 2; attempt++) {
            const char *kw_keys[1] = {required};
            const int64_t kw_kinds[1] = {MOJOLEARN_VALUE_FLOAT};
            const double kw_numbers[1] = {1.0};
            int64_t n_kw = required[0] ? 1 : 0;
            if (mojolearn_member_call_named(family, state, op, fit->x, fit->x_rows, fit->x_cols, MOJOLEARN_DTYPE_F32, y,
                                            y_rows, y_cols, fit->y_dtype, NULL, 0, MOJOLEARN_DTYPE_F32, n_kw,
                                            n_kw ? kw_keys : NULL, n_kw ? kw_kinds : NULL, n_kw ? kw_numbers : NULL,
                                            NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL,
                                            NULL, flags, NULL, &result) == 0)
                return restore_result_field(result, n, refusal, cap);
            snprintf(refusal, cap, "%s", last_error());
            const char *mark = strstr(refusal, "missing 1 required positional argument: '");
            if (attempt > 0 || mark == NULL) return NULL;
            mark += strlen("missing 1 required positional argument: '");
            size_t len = 0;
            while (mark[len] && mark[len] != '\'' && len + 1 < sizeof required) len++;
            memcpy(required, mark, len);
            required[len] = '\0';
            refusal[0] = '\0';
        }
        return NULL;
    }
    int64_t orows = form[0], ocols = form[1];
    double *out = (double *)calloc((size_t)(orows * ocols > 0 ? orows * ocols : 1), sizeof(double));
    int64_t rc = mojolearn_member_call(family, state, op, fit->x, fit->x_rows, fit->x_cols, MOJOLEARN_DTYPE_F32, NULL,
                                       0, 0, 0, NULL, 0, 0, out, orows, ocols, MOJOLEARN_DTYPE_F64, flags, NULL);
    if (rc != 0) {
        snprintf(refusal, cap, "%s", last_error());
        free(out);
        return NULL;
    }
    *n = orows * ocols;
    return out;
}

/* a fitted float attribute (labels_, ...) as float64 into a malloc'ed buffer; NULL when the state does not answer it */
static double *restore_attribute(const char *est, int64_t state, const char *name, int64_t *n) {
    int64_t r = 0, c = 0, t = -1;
    *n = 0;
    if (mojolearn_estimator_attribute(est, state, name, NULL, 0, MOJOLEARN_DTYPE_F64, &r, &c, &t) != 0) return NULL;
    if (t == MOJOLEARN_DTYPE_TEXT || t == MOJOLEARN_DTYPE_U8 || r * c <= 0) return NULL;
    double *words = (double *)calloc((size_t)(r * c), sizeof(double));
    if (mojolearn_estimator_attribute(est, state, name, words, r * c * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64,
                                      &r, &c, &t) != 0) {
        free(words);
        return NULL;
    }
    *n = r * c;
    return words;
}

/* the fitted attributes every restore compares when the fitted state answers them (lane SFIX-RESTORE: a clusterer
 * without prediction data answers labels_ only, and its restore must keep them) */
static const char *const RESTORE_ATTRIBUTES[] = {"labels_", "embedding_", "cluster_centers_", "coef_"};

static void restore_one(const mojolearn_conformance_case *k) {
    const char *est = k->estimator;
    int64_t family = -1, state = 0;
    case_named v;
    case_values(k, NULL, 0, 0.0, 0, NULL, &v);
    OK(case_new(k, &v, &family, &state));
    if (state == 0) return;
    case_fit fit = case_fit_of(k);
    int64_t rc = case_fit_call(family, state, &fit, 0, NULL, NULL, NULL);
    CHECK(rc == 0, "%s restore: fixture fit: %s", est, last_error());
    int64_t br = 0, bc = 0, bt = -1, name = 0, count = 0;
    if (rc == 0 && mojolearn_member_export(family, state, 0, MOJOLEARN_BLOCK_BY_INDEX, NULL, 0, &br, &bc, &bt, &name,
                                           &count) != 0) {
        printf("capi_smoke: SKIP restore %s: its SAVE walk is refused: %s\n", est, last_error());
        rc = 1;
    }
    if (rc != 0) {
        OK(mojolearn_member_free(family, state));
        return;
    }
    CHECK(count > 0 && count <= RESTORE_MAX_BLOCKS, "%s restore: %lld blocks", est, (long long)count);
    int64_t f0 = -1, o0 = -1, c0 = -1;
    OK(mojolearn_member_shape(family, state, &f0, &o0, &c0));
    int64_t n0 = 0;
    char refused0[1024];
    double *before = restore_answer(est, family, state, &fit, &n0, refused0, sizeof refused0);
    if (refused0[0])
        printf("capi_smoke: restore %s: the fitted state refuses its answer (%.160s); the restored one must alike\n",
               est, refused0);
    int64_t rf = -1, restored = 0;
    OK(case_new(k, &v, &rf, &restored));
    /* lane SFIX-TS: a kind whose member declares no fitted-state import (MOJOLEARN_CAN_IMPORT clear in its state's
       capabilities) cannot be restored: its import must be REFUSED (the declaration holds), and the round trip is
       skipped in those words; a kind that declares import is restored and compared. (lane w19-core: ProphetForecaster,
       WaveletPacket, GEE / MixedLM / MixedGLM, the HMMs, UnobservedComponents, Harmony, SelfOrganizingMap and FlowSOM
       now walk and import: they are restored and compared here) */
    int64_t caps = 0;
    OK(mojolearn_member_capabilities(family, state, &caps, NULL, NULL));
    int importable = (caps & MOJOLEARN_CAN_IMPORT) != 0;
    int64_t import_refused = 0;
    char import_words[256];
    import_words[0] = '\0';
    for (int64_t i = 0; restored && i < count && i < RESTORE_MAX_BLOCKS; i++) {
        OK(mojolearn_member_export(family, state, i, MOJOLEARN_BLOCK_BY_INDEX, NULL, 0, &br, &bc, &bt, &name, NULL));
        int64_t bytes = restore_bytes(br, bc, bt);
        void *block = malloc((size_t)(bytes > 0 ? bytes : 1));
        OK(mojolearn_member_export(family, state, i, MOJOLEARN_BLOCK_BY_INDEX, block, bytes, &br, &bc, &bt, &name, NULL));
        int64_t ri = mojolearn_member_import(rf, restored, name, i == count - 1 ? MOJOLEARN_IMPORT_DONE : 0, block, br,
                                             bc, bt, i == count - 1 ? fit.classes : 0);
        if (importable) {
            CHECK(ri == 0, "%s restore: import of block %lld (name %lld): %s", est, (long long)i, (long long)name,
                  last_error());
        } else if (ri != 0) {
            if (import_refused++ == 0) snprintf(import_words, sizeof import_words, "%s", last_error());
        }
        free(block);
    }
    if (restored && !importable) {
        CHECK(import_refused > 0, "%s restore: the member declares no import (MOJOLEARN_CAN_IMPORT clear) and imported "
              "every one of its %lld blocks", est, (long long)count);
        printf("capi_smoke: SKIP restore %s: its member declares no fitted-state import; refused: %.160s\n", est,
               import_words);
        OK(mojolearn_member_free(rf, restored));
        free(before);
        OK(mojolearn_member_free(family, state));
        return;
    }
    if (restored) {
        int64_t f1 = -2, o1 = -2, c1 = -2;
        OK(mojolearn_member_shape(rf, restored, &f1, &o1, &c1));
        CHECK(f1 == f0 && o1 == o0 && c1 == c0, "%s restore: shape (%lld, %lld, %lld), fitted (%lld, %lld, %lld)", est,
              (long long)f1, (long long)o1, (long long)c1, (long long)f0, (long long)o0, (long long)c0);
        /* n_features_in_ where the fitted state answers it (a c_pending attribute is refused on both alike) */
        int64_t r = 0, cc = 0, t = -1, fitted_in = -1;
        if (mojolearn_estimator_attribute(est, state, "n_features_in_", &fitted_in, (int64_t)sizeof fitted_in, -1, &r,
                                          &cc, &t) == 0) {
            int64_t at = attr_i64(est, restored, "n_features_in_");
            CHECK(at == fitted_in, "%s restore: n_features_in_ %lld, the fitted state's %lld", est, (long long)at,
                  (long long)fitted_in);
        }
        int64_t n1 = 0;
        char refused1[1024];
        double *after = restore_answer(est, rf, restored, &fit, &n1, refused1, sizeof refused1);
        if (refused0[0]) {
            CHECK(after == NULL && strcmp(refused0, refused1) == 0,
                  "%s restore: the fitted state refused its answer (%s), the restored one %s%s", est, refused0,
                  refused1[0] ? "refused it: " : "answered", refused1);
        } else {
            CHECK(refused1[0] == '\0', "%s restore: the restored state refuses its answer: %s", est, refused1);
        }
        /* the fitted attributes the fitted state answers (labels_ of a clusterer kept without prediction data) */
        for (size_t a = 0; a < sizeof RESTORE_ATTRIBUTES / sizeof RESTORE_ATTRIBUTES[0]; a++) {
            int64_t m0 = 0, m1 = 0;
            double *w0 = restore_attribute(est, state, RESTORE_ATTRIBUTES[a], &m0);
            if (w0 == NULL) continue;
            double *w1 = restore_attribute(est, restored, RESTORE_ATTRIBUTES[a], &m1);
            int64_t differ = 0;
            for (int64_t i = 0; w1 != NULL && i < m0 && i < m1; i++)
                if (!(w0[i] == w1[i]) && !(w0[i] != w0[i] && w1[i] != w1[i])) differ++;
            CHECK(w1 != NULL && m1 == m0 && differ == 0, "%s restore: %s: %lld values (%lld differ), the fitted %lld%s%s",
                  est, RESTORE_ATTRIBUTES[a], (long long)m1, (long long)differ, (long long)m0,
                  w1 == NULL ? ": " : "", w1 == NULL ? last_error() : "");
            free(w0);
            free(w1);
        }
        if (before != NULL) {
            CHECK(after != NULL && n1 == n0, "%s restore: the restored state answers %lld values, the fitted %lld", est,
                  (long long)n1, (long long)n0);
            int64_t wrong = 0;
            for (int64_t i = 0; after != NULL && i < n0 && i < n1; i++)
                if (!(after[i] == before[i]) && !(after[i] != after[i] && before[i] != before[i])) wrong++;
            CHECK(wrong == 0, "%s restore: %lld of %lld answers differ from the fitted state's", est, (long long)wrong,
                  (long long)n0);
        }
        free(after);
        printf("capi_smoke: restore %s: %lld blocks, shape (%lld, %lld, %lld)\n", est, (long long)count, (long long)f1,
               (long long)o1, (long long)c1);
        OK(mojolearn_member_free(rf, restored));
    }
    free(before);
    OK(mojolearn_member_free(family, state));
}

/* lane SFIX-RESTORE: EVERY served conformance case, not one per family (a family's other members can hold the same
 * export / import disagreement unseen: LinearSVC's derived coef_, LDA's empty QDA blocks, Spectral's empty prediction
 * blocks were each the first of their family). Run in the `est` part, one estimator per process
 * (tools/ops/capi_smoke_each.sh), so a crash costs that estimator only; the whole run (no part) runs them all. A case
 * whose SAVE walk the member refuses is skipped with the member's words (restore_one). */
static void restore_case(void) {
    int covered = 0;
    for (int c = 0; c < MOJOLEARN_CONFORMANCE_COUNT; c++) {
        const mojolearn_conformance_case *k = &MOJOLEARN_CONFORMANCE[c];
        if (smoke_only && strcmp(smoke_only, k->estimator)) continue;
        if (case_refused_by_name(k) || case_spec_only(k) || case_nested_only(k) || case_gpu_only_here(k)) continue;
        int64_t family = -1, kind = -1, n_params = 0;
        if (mojolearn_estimator_describe(k->estimator, &family, &kind, &n_params) != 0) continue;
        restore_one(k);
        covered++;
    }
    printf("capi_smoke: restore covered %d conformance cases\n", covered);
}

/* the pass 2 family lanes' cases (each uses OK / CHECK / REFUSED / EXPECT_TEXT / last_error / is_hex64 / attr_i64 /
 * column_mode defined above, and conformance_load.h) */
#include "smoke_fam2a.h"
#include "smoke_fam2b.h"
#include "smoke_fam2c.h"
#include "smoke_fam2d.h"
#include "smoke_fam2e.h"
#include "smoke_fam2f.h"
#include "smoke_fam2g.h"
/* pass 3 (lane P3-W1): ABI 9's wiring; the wave-1 member lanes' capi/tests/smoke_p3<lane>.h are included here by the
   wiring lane, one line and one part each */
#include "smoke_p3w1.h"
/* lane P3-W1B: the C interface changes the language adapters need (text labels, the length and two-call protocols, a
   missing required y) */
#include "smoke_p3w1b.h"
/* the wave-1 member lanes (pass 3; wired by lane W1C-CAPI, one include and one part each) */
/* lane M-SVM: fingerprint SVC / SVR, predict_log_proba, the probability methods' availability */
#include "smoke_p3svm.h"
/* lane M-NB: partial_fit on labels, the list attributes, the parity items */
#include "smoke_p3nb.h"
/* lane M-MIX: GaussianMixture / BayesianGaussianMixture / KernelDensity */
#include "smoke_p3mix.h"
/* lane M-XNB's checks are member cases p3xnb_* (member_cases_csmoke_c.json, member_cases_conv_b.json) */
/* lane M-FCST: ARIMA / theta / ETS forecasting methods */
#include "smoke_p3fcst.h"
/* lane M-MANI: UMAP / TSNE pass 3 (categorical target, graph_, precomputed CSR X, metric_kwds, fit_loop_, init array) */
#include "smoke_p3mani.h"
/* lane M-XDEC: the x_decomposition methods (LDA batch_size, NMF custom, fun_args, ALS) */
#include "smoke_p3xdec.h"
/* lane M-GP: the GP kernels as specifications, the GP methods */
#include "smoke_p3gp.h"
/* lane M-MLPSEQ: MLP / recurrent partial_fit, classes=, the training records */
#include "smoke_p3mlpseq.h"
/* lane P3-S1: the model file of a KMeans fitted here, saved, loaded, re-saved byte for byte */
#include "smoke_p3save.h"
/* lane M-PREP: the label transformers, MultiLabelBinarizer, Scrublet */
#include "smoke_p3prep.h"
/* lane M-GBDT: the GBDT validator, predict_classes, leaf inspections, GradientBoosting.from_text (was HostGBDT) */
#include "smoke_p3gbdt.h"
/* lane N-SPLIT: the splitters (family 57) */
#include "smoke_p3split.h"
/* lane M-TREES: class_weight, splitter='random', apply / staged_predict, RandomTreesEmbedding */
#include "smoke_p3trees.h"
/* lane M-NBR: RadiusNeighbors*, IVFIndex, the member form of the neighbors queries */
#include "smoke_p3nbr.h"
/* lane M-XCL: Harmony, SelfOrganizingMap, FlowSOM, the clusterers' pass-3 attributes */
#include "smoke_p3xcl.h"
/* lane M-DIGEST: the core's digests (digest_ and training_digest_) of every served estimator */
#include "smoke_p3digest.h"
/* lane W1C-CAPI: ABI 10's own entries (version, used, clone, get_param items, the wire value kinds, fit-output sizing
   on a refit, model format refusals) */
#include "smoke_w1c.h"
/* the second batch (pass 3; wired by lane W2-CAPI, one include and one part each; a part whose stored fixture the
   orchestrator has not generated yet prints SKIP and its reason, and runs its property checks) */
/* lane M-HDB: HDBSCAN through C (fit, approximate_predict, membership_vector, all_points, the no-cluster notice) */
#include "smoke_p3hdb.h"
/* lane E1a (META-VOTE): Voting / Stacking / OneVsRest / Calibrated / MultiOutput */
#include "smoke_p3vote.h"
/* lane E1b (META-BOOST): Bagging / AdaBoost */
#include "smoke_p3boost.h"
/* lane E1c (META-SEARCH): GridSearchCV / RandomizedSearchCV */
#include "smoke_p3search.h"
/* lane E1d (META-SELECT)'s checks are member cases p3select_* (member_cases_csmoke_c.json, member_cases_conv_b.json) */
/* lane META-SAVE: every meta-estimator saved to bytes and loaded back (mojolearn_model_save / _load); lane LENT: LENT
   construction values (capi/tests/smoke_lent.h). Each written by its lane; until merged, its part FAILS saying so (lane
   AUDIT-W2-CAPI: guarded, so this file compiles before and after the merge) */
#if defined(__has_include)
#if __has_include("smoke_metasave.h")
#include "smoke_metasave.h"
#define MOJOLEARN_SMOKE_HAVE_METASAVE 1
#endif
#if __has_include("smoke_lent.h")
#include "smoke_lent.h"
#define MOJOLEARN_SMOKE_HAVE_LENT 1
#endif
#endif
/* lane N-SURV: SURVIVAL (44) / SURVX (45); its audit's part p3sv_audit (input forms, refused refits, numeric strings) */
#include "smoke_p3surv.h"
/* lane N-SEQSS: SEQMC (46) / STATESPACE (47) */
#include "smoke_p3seqss.h"
/* lane N-MIXBAYES: MIXEDMODELS (48) / BAYES (49) */
#include "smoke_p3mixbayes.h"
/* lane N-NLME: NLME (50) and pharmacometrics.read_nmtran */
#include "smoke_p3nlme.h"
/* lane N-GEO: GEOSTAT (51) */
#include "smoke_p3geo.h"
/* lane N-RAND: COPULA (52) / RANDSTREAM (53) */
#include "smoke_p3rand.h"
/* lane N-FCST: FORECAST_X (58) */
#include "smoke_p3fcstx.h"
/* lane N-PROPHET: ProphetForecaster (FORECAST_X kind 8) */
#include "smoke_p3prophet.h"
/* lane N-AUTOARIMA: AutoARIMA (FORECAST_X kind 7) */
#include "smoke_p3autoarima.h"
/* lane N-GRAPH: GRAPH (59) */
#include "smoke_p3graph.h"
/* lane N-SIGSPEC: SIGNAL (60) / FFT (61) */
#include "smoke_p3sigspec.h"
/* (lane NEW-FINANCE's smoke_new_finance.h: every check is a member case now, member_cases_csmoke_a.json new_finance_*
   and cases2_new_finance_*) */
/* (lane NEW-CSP's smoke_new_csp.h: every check is a member case now, member_cases_csmoke_a.json new_csp_* and
   cases2_new_csp_*) */
/* (lane NEW-BIOMED's smoke_biomed.h: every check is a member case now, member_cases_csmoke_a.json biomed_* and
   cases2_biomed_*; lanes csmoke2-a and cases2) */
/* lane W2-CAPI: ABI 11's own entries and words (class, model format, result notices, families, a given empty y, the
   array value's columns, LENT, CALLABLE) */
#include "smoke_w2c.h"
/* lane CORE-VERIFY (ABI 12): the verify inside the core (every lane, the tamper run, the refusals, the coverage) */
#include "smoke_verify.h"
/* wave 1 of everything behind the C interface (lane wire-core, 2026-12-07; ABI 13): one part per lane, each lane's
   RESULT "WIRING" */
#include "smoke_p3nn1.h"     /* lane NN1: ops.Session, Program, BatchSource (family 62) */
#include "smoke_p3nn3.h"     /* lane NN3: the Mamba / Transformer blocks (family 65) */
#include "smoke_p3nn2b.h"    /* lane NN2b: the schedules, training.Generator (67, 68) */
#include "smoke_p3lm1.h"     /* lane LM1: the BPE tokenizers and corpora (70) */
#include "smoke_p3lm2.h"     /* lane LM2: the byte language model (71) */
#include "smoke_p3lm3.h"     /* lane LM3: the Hugging Face model records (72) */
/* lane P1b's checks are member cases p1b_* (member_cases_conv_a.json) */
#include "smoke_p1c.h"       /* lane P1c: cross_vendor (77) */
#include "smoke_misc_b.h"    /* lane misc-b: check, recipe */
#include "smoke_sparse.h"    /* lane sparse: the core's sparse admission */
#include "smoke_lacka.h"     /* lane lack-a: names rules, weighted scores, fit loop */
#include "smoke_lack_b.h"    /* lane LACK-B: names rules, NearestCentroid.predict_log_proba, a tree's weighted score */
#include "smoke_causal.h"    /* lane causal: the seven causal classes (54) */
/* wave 2 (lane wire-core2) */
#include "smoke_lack_b3.h"   /* lane LACK-B3: from_nmtran, RadiusNeighbors attributes, SEQUENCE fit arrays */
#include "smoke_p3nn2a.h"    /* lane NN2a / NN2a2: Sequential, UNet, LanguageModel, LayerNorm, specs (63, 64) */
#include "smoke_p3nncnn.h"   /* lane nn-cnn: the CNN layers (64 kinds 0-11) */
#include "smoke_p3nnscvi.h"  /* lane nn-scvi: SCVI (69) */
/* the second wave (lane integ2): after every header whose helpers they reuse (p1c, p3lm2, p3lm3, p3nn1, sparse, p3mani) */
#include "smoke_misc_b2.h"   /* lane misc-b2: check(fit_both), digest of values, recipe layout */
#include "smoke_p3nn1b.h"    /* lane nn1b: load_weights, load_control, GraphIR */
#include "smoke_p3nn2b2.h"   /* lane nn2b2: the optimizers (66), ParamGroup, import_model, onnx.read */
#include "smoke_p3lm3c.h"    /* lane lm3c: checkpoint Python form, holds, CausalLMState, blocks, profile dict */
#include "smoke_p1c2.h"      /* lane p1c2: CausalLM.load(devices=...) (was the retired layer-placed causal LM class, lane w540-p4) */
#include "smoke_p3nngraph2.h" /* lane nn-graph2: device tensors (session ids), Embedding model file, MoE weight check */
#include "smoke_sparse2.h"   /* lane sparse2: sparse RESULT, sparse keyword arrays */
#include "smoke_misca2.h"    /* lane misc-a2: the conformal classes and the explainers (55, 56) */
/* the move lanes (lane wire5-core, interface version 14) */
#include "smoke_core_params.h" /* lane core-params: nested set_params / get_params keys, parsnip (after smoke_p3vote.h) */
#include "smoke_wire6.h"     /* lane wire6: the per-call notice channel, the conformal hold of the caller's estimator */
/* the late lanes (wired by genfix4): after smoke_p3nn2a.h (nn2a_mlp / nn2a_digest) and smoke_p3nn2b2.h (n2b2_call) */
#include "smoke_dist_optim.h" /* lane dist-optim: step_all_reduce / join / leave of the optimizers */
#include "smoke_dist_train.h" /* lane dist-train: Sequential.fit(devices=, logical_shards=, checkpoint_every=) */
#include "smoke_seq_dtypes.h" /* lane seq-dtypes (+2): Sequential in float64 and float16 (wired by genfix5) */
#include "smoke_index_base.h" /* lane coverage (round 4): the index base of positions outputs (wired by verify-forms) */
#include "smoke_device_array.h" /* lane forms-c (F3): a caller's device array refused where this library cannot read it */
#include "smoke_adapters_thin.h" /* lane adapters-thin: the list form and the RESULT form the core answers */
#include "smoke_core_asks.h" /* lane core-asks: untyped forms, function values, a call given columns, labels_dict */
/* lane cases-m: THE MEMBER CASES of the one case file (its M records, capi/tests/member_cases_<lane>.json), replayed by
   the fixed interpreter every language's runner carries (docs/plans/CONFORMANCE_MEMBER_CASES.md) */
#include "member_cases_run.h"

/* ---- lane SFIX-RESTORE: get_feature_names_out OF EVERY CLASS THAT SERVES IT, against the old Python package's rule
 *
 * The Python package's `names_rule(PREFIXED, attribute, axis)` (bindings/feature_names_pack.mojo `_prefixed`
 * :345-363): `<class name lower><i>` for i below the attribute's shape[axis], or its value when it is an int. The
 * core's port (core/member_names.mojo) read n_components_ of the random projections as a 1 x 1 view and answered one
 * name (smoke fam2d:72, p3xdec:494). Each row: the class, its Python attribute and axis (-1: the int value), the
 * Python line. The expected count is read here from the attribute itself, never from the names call. */
typedef struct {
    const char *estimator, *attribute;
    int axis;
    const char *python;
} names_rule_case;

static const names_rule_case NAMES_RULES[] = {
    {"PCA", "components_", 0, "bindings/mojolearn/decomposition.py:257"},
    {"TruncatedSVD", "components_", 0, "bindings/mojolearn/decomposition.py:515"},
    {"KMeans", "cluster_centers_", 0, "bindings/mojolearn/cluster.py:220"},
    {"MiniBatchKMeans", "cluster_centers_", 0, "bindings/mojolearn/_cluster_minibatch_kmeans.py:113"},
    {"BisectingKMeans", "cluster_centers_", 0, "bindings/mojolearn/_cluster_bisecting_kmeans.py:87"},
    {"Nystroem", "components_", 0, "bindings/mojolearn/kernel_methods.py:400"},
    {"RBFSampler", "random_offset_", 0, "bindings/mojolearn/kernel_methods.py:563"},
    {"IncrementalPCA", "components_", 0, "bindings/mojolearn/_decomp_ipca.py:137"},
    {"NMF", "components_", 0, "bindings/mojolearn/_decomp_owner.py (NMF)"},
    {"GaussianRandomProjection", "n_components_", -1, "bindings/mojolearn/_decomp_owner.py:76 (_RandomProjection)"},
    {"SparseRandomProjection", "n_components_", -1, "bindings/mojolearn/_decomp_owner.py:76 (_RandomProjection)"},
    {"FastICA", "components_", 0, "bindings/mojolearn/_decomp_owner.py (FastICA)"},
    {"FactorAnalysis", "components_", 0, "bindings/mojolearn/_decomp_owner.py (FactorAnalysis)"},
    {"DictionaryLearning", "components_", 0, "bindings/mojolearn/_decomp_dl.py:201"},
    {"MiniBatchDictionaryLearning", "components_", 0, "bindings/mojolearn/_decomp_dl.py:336"},
    {"SparseCoder", "components_", 0, "bindings/mojolearn/_decomp_dl.py:663 ('dictionary', the same rows)"},
    {"SparsePCA", "components_", 0, "bindings/mojolearn/_decomp_dl.py:424 (_BaseSparsePCA)"},
    {"MiniBatchSparsePCA", "components_", 0, "bindings/mojolearn/_decomp_dl.py:424 (_BaseSparsePCA)"},
    {"LatentDirichletAllocation", "components_", 0, "bindings/mojolearn/_decomp_owner.py (LatentDirichletAllocation)"},
    {"Isomap", "embedding_", 1, "bindings/mojolearn/_decomp_manifold.py (Isomap)"},
    {"LocallyLinearEmbedding", "embedding_", 1, "bindings/mojolearn/_decomp_manifold.py (LocallyLinearEmbedding)"},
    {"PLSRegression", "x_rotations_", 1, "bindings/mojolearn/_decomp_pls.py (_PLS)"},
    {"PLSCanonical", "x_rotations_", 1, "bindings/mojolearn/_decomp_pls.py (_PLS)"},
    {"CCA", "x_rotations_", 1, "bindings/mojolearn/_decomp_pls.py (_PLS)"},
};

/* the count Python's rule gives for `rule` on the fitted `state`; -1 (printed) when the attribute is not read */
static int64_t names_expected(const names_rule_case *rule, int64_t state) {
    int64_t r = 0, c = 0, t = -1, rank = -1;
    if (mojolearn_estimator_attribute_info(rule->estimator, rule->attribute, 0, NULL, 0, NULL, &rank, NULL) != 0 ||
        mojolearn_estimator_attribute(rule->estimator, state, rule->attribute, NULL, 0, -1, &r, &c, &t) != 0) {
        printf("capi_smoke: names %s: %s not read: %s\n", rule->estimator, rule->attribute, last_error());
        return -1;
    }
    if (rule->axis < 0) {
        double value = NAN;
        if (mojolearn_estimator_attribute(rule->estimator, state, rule->attribute, &value, (int64_t)sizeof value,
                                          MOJOLEARN_DTYPE_F64, &r, &c, &t) != 0)
            return -1;
        return (int64_t)value;
    }
    if (rank == 1) return r * c;          /* a vector: shape[0] is its length */
    return rule->axis == 0 ? r : c;
}

static void names_case(void) {
    int covered = 0;
    for (size_t i = 0; i < sizeof NAMES_RULES / sizeof NAMES_RULES[0]; i++) {
        const names_rule_case *rule = &NAMES_RULES[i];
        if (smoke_only && strcmp(smoke_only, rule->estimator)) continue;
        const mojolearn_conformance_case *k = NULL;
        for (int c = 0; c < MOJOLEARN_CONFORMANCE_COUNT && k == NULL; c++)
            if (!strcmp(MOJOLEARN_CONFORMANCE[c].estimator, rule->estimator)) k = &MOJOLEARN_CONFORMANCE[c];
        if (k == NULL || case_refused_by_name(k) || case_spec_only(k) || case_nested_only(k) || case_gpu_only_here(k)) {
            printf("capi_smoke: SKIP names %s: no served conformance case\n", rule->estimator);
            continue;
        }
        int64_t family = -1, state = 0;
        case_named v;
        case_values(k, NULL, 0, 0.0, 0, NULL, &v);
        OK(case_new(k, &v, &family, &state));
        if (state == 0) continue;
        case_fit fit = case_fit_of(k);
        int64_t rc = case_fit_call(family, state, &fit, 0, NULL, NULL, NULL);
        CHECK(rc == 0, "%s names: fixture fit: %s", rule->estimator, last_error());
        if (rc == 0) {
            int64_t want = names_expected(rule, state);
            /* -1: the call checks the prefix and at least one name; the count is compared here, once */
            int64_t got = smoke_names_call(rule->estimator, family, state, -1);
            if (got < 0 && strstr(last_error(), "NotImplementedError: mojolearn core C API") != NULL) {
                printf("capi_smoke: SKIP names %s: c_pending: %.160s\n", rule->estimator, last_error());
            } else {
                CHECK(want >= 1 && got == want, "%s.get_feature_names_out: %lld names, Python's rule (%s, %s axis %d) "
                      "gives %lld%s%s", rule->estimator, (long long)got, rule->python, rule->attribute, rule->axis,
                      (long long)want, got < 0 ? ": " : "", got < 0 ? last_error() : "");
                covered++;
            }
        }
        OK(mojolearn_member_free(family, state));
    }
    printf("capi_smoke: names covered %d classes\n", covered);
}

/* capi_smoke                 the whole smoke (the deciding run)
   capi_smoke base            the hand-written cases of the first families
   capi_smoke est NAME        the two conformance cases of one estimator
   capi_smoke fam2a .. fam2g  one family lane's cases
   capi_smoke abi9            ABI 9's wiring (notices, the named call, parameters, handles, a nested estimator)
   capi_smoke w1b             text labels, the length and two-call protocols, a missing required y (lane P3-W1B)
   capi_smoke p3svm p3nb p3mix p3fcst p3mani p3xdec p3gp p3mlpseq save p3prep p3gbdt p3split p3trees p3nbr
              p3xcl digest    one wave-1 lane's cases (pass 3)
   capi_smoke abi10           ABI 10's entries (lane W1C-CAPI)
   capi_smoke p3hdb p3vote p3boost p3search p3surv p3sv_audit p3seqss p3mixbayes p3nlme p3geo p3rand p3fcstx
              p3prophet p3autoarima p3graph p3sigspec metasave lent
                              one second-batch lane's cases (pass 3, wired by lane W2-CAPI; metasave lane META-SAVE's,
                              lent lane LENT's)
   capi_smoke abi11           ABI 11's entries (lane W2-CAPI: class, model format, result notices, the new words)
   capi_smoke verify          ABI 12: the verify inside the core (lane CORE-VERIFY: every lane, none differs, the
                              tamper run differs, an unknown lane refused, the coverage counts)
   capi_smoke member          the member cases (M records of the case file; lane cases-m)
   (the parts exist so that tools/ops/capi_smoke_each.sh can run each in its own process) */
int main(int argc, char **argv) {
    /* line-buffered stdout: a FAIL on stderr (2>&1 into one log) lands between whole lines, never inside one
       (the ABI 6 log split a "refused as expected" line at the 4 KiB buffer boundary around a FAIL) */
    setvbuf(stdout, NULL, _IOLBF, 0);
    const char *part = argc > 1 ? argv[1] : NULL;
    /* lane w679: `est` alone is every estimator's conformance cases (the whole run's `est` block); `est NAME` one */
    if (part && !strcmp(part, "est") && argc > 2) smoke_only = argv[2];
    /* lane AUDIT-W2-CAPI: NO PART PASSES BY DOING NOTHING. A part name that matches none below ran no case and printed
       PASS (a typo in tools/ops/capi_smoke_each.sh's list counted as a clean part): refused here. Keep this list equal
       to the dispatch below and to the script's list. */
    static const char *const PARTS[] = {
        "base", "est", "fam2a", "fam2b", "fam2c", "fam2d", "fam2e", "fam2f", "fam2g", "abi9", "w1b",
        "p3svm", "p3nb", "p3mix", "p3fcst", "p3mani", "p3xdec", "p3gp", "p3mlpseq", "save", "p3prep",
        "p3gbdt", "p3split", "p3trees", "p3nbr", "p3xcl", "digest", "abi10",
        "p3hdb", "p3vote", "p3boost", "p3search", "p3surv", "p3sv_audit", "p3seqss", "p3mixbayes",
        "p3nlme", "p3geo", "p3rand", "p3fcstx", "p3prophet", "p3autoarima", "p3graph", "p3sigspec",
        "abi11", "metasave", "lent", "verify",
        /* wave 1 (lane wire-core) */
        "p3nn1", "p3nn3", "p3nn2b", "p3lm1", "p3lm2", "p3lm3", "p1c", "misc_b", "sparse", "lacka", "lack_b",
        "causal",
        /* wave 2 (lane wire-core2) */
        "lack_b3", "p3nn2a", "p3nncnn", "p3nnscvi",
        /* the second wave (lane integ2) */
        "misc_b2", "p3nn1b", "p3nn2b2", "p3lm3c", "p1c2", "p3nngraph2", "sparse2", "misca2",
        /* the move lanes (lane wire5-core) */
        "core_params", "wire6",
        /* the late lanes (genfix4; "wire6" was run below but missing here, so `capi_smoke wire6` was refused) */
        "dist_optim", "dist_train",
        /* genfix5 */
        "seq_dtypes",
        /* lane verify-forms: lane coverage's index base part */
        "index_base",
        /* lane forms-c (sub-lane F3): the device array refusals */
        "device_array",
        /* lane cases-m: "adapters_thin" was run below but missing here (`capi_smoke adapters_thin` was refused); the
           member cases of the case file */
        "adapters_thin", "member",
        /* lane core-asks: the untyped forms, a function's values, a call given columns, labels_dict */
        "core_asks",
        /* audit w984a: the lanes of the units MOJOLEARN_VERIFY_UNITS names, by themselves; in no whole run (`verify` is) */
        "verify_units"};
    /* lane w679: THE PARTS OF THE WHOLE RUN, one a line, for tools/ops/capi_smoke.sh CAPI_SMOKE_JOBS (each part its own
       process, side by side): every part the whole run runs (each `!part || !strcmp(part, X)` block below), so their
       union is the whole run's; `est` alone is every estimator; p3sv_audit is left out (the whole run runs it inside
       p3surv only). Printed before the library is asked anything */
    if (part && !strcmp(part, "--parts")) {
        for (size_t p = 0; p < sizeof PARTS / sizeof PARTS[0]; p++)
            if (strcmp(PARTS[p], "p3sv_audit") && strcmp(PARTS[p], "verify_units")) printf("%s\n", PARTS[p]);
        return 0;
    }
    if (part) {
        int known = 0;
        for (size_t p = 0; p < sizeof PARTS / sizeof PARTS[0]; p++)
            if (!strcmp(part, PARTS[p])) known = 1;
        if (!known) {
            fprintf(stderr, "capi_smoke: FAIL: no part named '%s' (it would run nothing)\n", part);
            return 2;
        }
    }
    CHECK(mojolearn_core_abi_version() == MOJOLEARN_CORE_ABI_VERSION, "library ABI %lld, header %d",
          (long long)mojolearn_core_abi_version(), MOJOLEARN_CORE_ABI_VERSION);
    /* lane thin2-core: the one case file, before any part (the parts read its fixtures and cases); a file that cannot
       be read, an unknown word or a short count ends the run (every part would replay nothing) */
    if (conformance_load() != 0) {
        fprintf(stderr, "capi_smoke: FAIL: the conformance cases could not be loaded\n");
        return 1;
    }
    /* the library's column, for every part (devices_case reads it again and checks it) */
    OK(mojolearn_core_column(&column_device, &column_vendor, &column_mode));
    if (!part || !strcmp(part, "base")) {
        int64_t state = 0;
        double none[1] = {0.0};
        /* ABI 9: ENSEMBLE is routed (made by name with its nested estimators' handles); SEARCH is still unrouted. A
           raw META from one word names no plan store entry: refused by the member in its words
           (core/ensemble_member.mojo `_new`: "member ABI: a meta member takes 12 parameters ...") */
        REFUSED(mojolearn_member_new(MOJOLEARN_FAMILY_SEARCH, none, 1, MOJOLEARN_DEVICE_DEFAULT, &state), "an unrouted family");
        REFUSED(mojolearn_member_new(MOJOLEARN_FAMILY_ENSEMBLE, none, 1, MOJOLEARN_DEVICE_DEFAULT, &state),
                "a META from raw words");
        devices_case();
        scaler_case();
        kmeans_case();
        linear_case();
        forest_case();
        named_case();
        schema_case();
        minmax_case();
        core_admit_case();
    }
    if (!part || !strcmp(part, "est")) {
        conformance_case();
        column_conformance_case();
        restore_case();  /* SAVE / RESTORE of every served case (lanes SFIX-CORE, SFIX-RESTORE), one estimator a process */
        names_case();    /* get_feature_names_out against the Python rule, per class (lane SFIX-RESTORE) */
    }
    /* pass 2 (lane PASS2-WIRE): every family lane's cases (capi/tests/smoke_fam2<x>.h, included above main) */
    if (!part || !strcmp(part, "fam2a")) smoke_fam2a();
    if (!part || !strcmp(part, "fam2b")) smoke_fam2b();
    if (!part || !strcmp(part, "fam2c")) smoke_fam2c();
    if (!part || !strcmp(part, "fam2d")) smoke_fam2d();
    if (!part || !strcmp(part, "fam2e")) smoke_fam2e();
    if (!part || !strcmp(part, "fam2f")) smoke_fam2f();
    if (!part || !strcmp(part, "fam2g")) smoke_fam2g();
    /* pass 3 (ABI 9): the wiring's cases (capi/tests/smoke_p3w1.h); the member lanes' parts join here */
    if (!part || !strcmp(part, "abi9")) smoke_p3w1();
    if (!part || !strcmp(part, "w1b")) smoke_p3w1b();
    /* pass 3 wave 1: the member lanes' parts (wired by lane W1C-CAPI) */
    if (!part || !strcmp(part, "p3svm")) smoke_p3svm();
    if (!part || !strcmp(part, "p3nb")) smoke_p3nb();
    if (!part || !strcmp(part, "p3mix")) smoke_p3mix();
    if (!part || !strcmp(part, "p3fcst")) smoke_p3fcst();
    if (!part || !strcmp(part, "p3mani")) smoke_p3mani();
    if (!part || !strcmp(part, "p3xdec")) smoke_p3xdec();
    if (!part || !strcmp(part, "p3gp")) smoke_p3gp();
    if (!part || !strcmp(part, "p3mlpseq")) smoke_p3mlpseq();
    if (!part || !strcmp(part, "save")) {
        smoke_p3save();
        /* the generic SAVE / RESTORE walk (lane SFIX-CORE's restore_case) runs in the `est` part, every case in its
           estimator's own process (lane SFIX-RESTORE) */
    }
    if (!part || !strcmp(part, "p3prep")) smoke_p3prep();
    if (!part || !strcmp(part, "p3gbdt")) smoke_p3gbdt();
    if (!part || !strcmp(part, "p3split")) smoke_p3split();
    if (!part || !strcmp(part, "p3trees")) smoke_p3trees();
    if (!part || !strcmp(part, "p3nbr")) smoke_p3nbr();
    if (!part || !strcmp(part, "p3xcl")) smoke_p3xcl();
    if (!part || !strcmp(part, "digest")) smoke_p3digest();
    if (!part || !strcmp(part, "abi10")) smoke_w1c();
    /* pass 3, the second batch (wired by lane W2-CAPI) */
    if (!part || !strcmp(part, "p3hdb")) smoke_p3hdb();
    if (!part || !strcmp(part, "p3vote")) smoke_p3vote();
    if (!part || !strcmp(part, "p3boost")) smoke_p3boost();
    if (!part || !strcmp(part, "p3search")) smoke_p3search();
    if (!part || !strcmp(part, "metasave")) {
#ifdef MOJOLEARN_SMOKE_HAVE_METASAVE
        smoke_metasave();
#else
        CHECK(0, "metasave: capi/tests/smoke_metasave.h is absent (lane META-SAVE not merged)");
#endif
    }
    if (!part || !strcmp(part, "lent")) {
#ifdef MOJOLEARN_SMOKE_HAVE_LENT
        smoke_lent();
#else
        CHECK(0, "lent: capi/tests/smoke_lent.h is absent (lane LENT not merged)");
#endif
    }
    if (!part || !strcmp(part, "p3surv")) smoke_p3surv(); /* its audit's cases too (p3sv_audit) */
    if (part && !strcmp(part, "p3sv_audit")) p3sv_audit(); /* the audit's cases alone */
    if (!part || !strcmp(part, "p3seqss")) smoke_p3seqss();
    if (!part || !strcmp(part, "p3mixbayes")) smoke_p3mixbayes();
    if (!part || !strcmp(part, "p3nlme")) smoke_p3nlme();
    if (!part || !strcmp(part, "p3geo")) smoke_p3geo();
    if (!part || !strcmp(part, "p3rand")) smoke_p3rand();
    if (!part || !strcmp(part, "p3fcstx")) smoke_p3fcstx();
    if (!part || !strcmp(part, "p3prophet")) smoke_p3prophet();
    if (!part || !strcmp(part, "p3autoarima")) smoke_p3autoarima();
    if (!part || !strcmp(part, "p3graph")) smoke_p3graph();
    if (!part || !strcmp(part, "p3sigspec")) smoke_p3sigspec();
    if (!part || !strcmp(part, "abi11")) smoke_abi11();
    if (!part || !strcmp(part, "verify")) smoke_verify(); /* lane CORE-VERIFY: the verify inside the core */
    if (part && !strcmp(part, "verify_units")) smoke_verify_units();
    /* wave 1 of everything behind the C interface (lane wire-core) */
    if (!part || !strcmp(part, "p3nn1")) smoke_p3nn1();
    if (!part || !strcmp(part, "p3nn3")) smoke_p3nn3();
    if (!part || !strcmp(part, "p3nn2b")) smoke_p3nn2b();
    if (!part || !strcmp(part, "p3lm1")) smoke_p3lm1();
    if (!part || !strcmp(part, "p3lm2")) smoke_p3lm2();
    if (!part || !strcmp(part, "p3lm3")) smoke_p3lm3();
    if (!part || !strcmp(part, "p1c")) smoke_p1c();
    if (!part || !strcmp(part, "misc_b")) smoke_misc_b();
    if (!part || !strcmp(part, "sparse")) smoke_sparse();
    if (!part || !strcmp(part, "lacka")) smoke_lacka();
    if (!part || !strcmp(part, "lack_b")) smoke_lack_b();
    if (!part || !strcmp(part, "causal")) smoke_causal();
    /* wave 2 (lane wire-core2) */
    if (!part || !strcmp(part, "lack_b3")) smoke_lack_b3();
    if (!part || !strcmp(part, "p3nn2a")) smoke_p3nn2a();
    if (!part || !strcmp(part, "p3nncnn")) smoke_p3nncnn(); /* reads checks/oracle_fixtures/cnn: run from the repo root */
    if (!part || !strcmp(part, "p3nnscvi")) smoke_p3nnscvi();
    /* the second wave (lane integ2) */
    if (!part || !strcmp(part, "misc_b2")) smoke_misc_b2();
    if (!part || !strcmp(part, "p3nn1b")) smoke_p3nn1b();
    if (!part || !strcmp(part, "p3nn2b2")) smoke_p3nn2b2();
    if (!part || !strcmp(part, "p3lm3c")) smoke_p3lm3c();
    if (!part || !strcmp(part, "p1c2")) smoke_p1c2();
    if (!part || !strcmp(part, "p3nngraph2")) smoke_p3nngraph2();
    if (!part || !strcmp(part, "sparse2")) smoke_sparse2();
    if (!part || !strcmp(part, "misca2")) smoke_misca2();
    /* the move lanes (lane wire5-core, interface version 14) */
    if (!part || !strcmp(part, "core_params")) smoke_core_params();
    if (!part || !strcmp(part, "wire6")) smoke_wire6();
    /* the late lanes (genfix4) */
    if (!part || !strcmp(part, "dist_optim")) smoke_dist_optim();
    /* (on a two-GPU pod run it with MOJOLEARN_SMOKE_DEVICES=0,1: dist-train W-1) */
    if (!part || !strcmp(part, "dist_train")) smoke_dist_train();
    if (!part || !strcmp(part, "seq_dtypes")) smoke_seq_dtypes();
    if (!part || !strcmp(part, "index_base")) smoke_index_base();
    if (!part || !strcmp(part, "device_array")) smoke_device_array();
    if (!part || !strcmp(part, "adapters_thin")) smoke_adapters_thin();
    if (!part || !strcmp(part, "core_asks")) smoke_core_asks();
    if (!part || !strcmp(part, "member")) member_cases_case(); /* lane cases-m: the M records */
    if (failures) {
        fprintf(stderr, "capi_smoke: %d failures\n", failures);
        return 1;
    }
    printf("capi_smoke: PASS\n");
    return 0;
}

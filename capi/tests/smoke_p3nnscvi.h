/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3nnscvi.h: SCVI FROM PLAIN C (lane nn-scvi, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.2 row SCVI).
 * Included by capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and
 * conformance.h, run from main() as smoke_p3nnscvi() (part "p3nnscvi"). Every state is made BY NAME on
 * MOJOLEARN_DEVICE_DEFAULT. There is no SCVI oracle fixture (checks/oracle_fixtures has none), so expectations are
 * PROPERTIES of the model and the door's refusal texts (bindings/scvi_pyapi_door.mojo file:line beside each), never
 * numbers this lane computed. Data: the counts fixture (12 cells x 3 genes, MOJOLEARN_CONFORMANCE_COUNTS_X).
 *
 *   fit               two fits of the same settings have one digest; another random_state trains to another one
 *   sparse X          the counts as a CSR descriptor fit to the dense fit's digest (scvi_model.mojo ScviCounts: the
 *                     same rows give the same dense words)
 *   fit_transform     equals get_latent_representation after the same fit (the posterior mean: :699-704)
 *   get_elbo          a finite mean (*value); get_reconstruction_error's RESULT field reconstruction_loss
 *   refusals          a float n_hidden at fit (:57-60), a query before fit (:633-634), indices given (:295-297)
 *   save / load       SCVI.save then SCVI.load: the loaded model's latent representation equals the saved one's
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3NNSCVI_H
#define MOJOLEARN_SMOKE_P3NNSCVI_H

#include <math.h>

/* rt-cnn: the part died (exit 139) on the C smoke of cfcc7709c5 with nothing printed (every check before it passes
   silently), so each step names itself on stdout (line-buffered by main) before it runs: the last line printed is
   the step that crashed */
#define NNSCVI_STEP(what) (printf("capi_smoke: p3nnscvi step %s\n", what), fflush(stdout))

enum { NNSCVI_N = MOJOLEARN_CONFORMANCE_ROWS, NNSCVI_D = MOJOLEARN_CONFORMANCE_COLS, NNSCVI_K = 2,
       NNSCVI_Q_LATENT = 1, NNSCVI_Q_ELBO = 4, NNSCVI_Q_RECONSTRUCTION = 5, NNSCVI_Q_SAVE = 10 };

/* SCVI(n_hidden=8, n_latent=2, max_epochs=2, batch_size=6, random_state=seed) by name */
static int64_t nnscvi_new(int64_t seed, int64_t *family) {
    const char *k[5] = {"n_hidden", "n_latent", "max_epochs", "batch_size", "random_state"};
    int64_t kk[5] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT,
                     MOJOLEARN_VALUE_INT};
    double nn[5] = {8, NNSCVI_K, 2, 6, (double)seed};
    int64_t ii[5] = {8, NNSCVI_K, 2, 6, seed};
    int64_t state = 0;
    OK(mojolearn_estimator_new_named("SCVI", 5, k, kk, nn, ii, NULL, NULL, family, &state));
    return state;
}

/* fit(X) on the dense counts; the fit's return */
static int64_t nnscvi_fit(int64_t family, int64_t state) {
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_COUNTS_X, NNSCVI_N, NNSCVI_D, MOJOLEARN_DTYPE_F32,
                                NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0,
                                MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

static void nnscvi_digest(int64_t family, int64_t state, char *buf, int64_t cap) {
    buf[0] = '\0';
    OK(mojolearn_member_digest(family, state, buf, cap, NULL));
}

/* a query with X (dense counts) as its one array and `nk` values; 0 or the refusal's return */
static int64_t nnscvi_query(int64_t family, int64_t state, int64_t query, int64_t nk, const char *const *keys,
                            const int64_t *kinds, const double *numbers, const int64_t *integers,
                            const char *const *texts, double *value, int64_t *result) {
    const char *names[1] = {"X"};
    const void *arrays[1] = {MOJOLEARN_CONFORMANCE_COUNTS_X};
    int64_t ranks[1] = {2};
    int64_t extent[2] = {NNSCVI_N, NNSCVI_D};
    const int64_t *shapes[1] = {extent};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    *result = 0;
    /* rt4 (smoke 3347bc5613 :233): SCVI.save(dir_path, ...) reads no X (core/schema SCVI save: "inputs": []); the
       core refuses an array block it does not take, so save is called with none */
    int with_x = query != NNSCVI_Q_SAVE;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                       0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, nk,
                                       nk ? keys : NULL, nk ? kinds : NULL, nk ? numbers : NULL,
                                       nk ? integers : NULL, texts, NULL, NULL, with_x ? 1 : 0,
                                       with_x ? names : NULL, with_x ? arrays : NULL, with_x ? ranks : NULL,
                                       with_x ? shapes : NULL, with_x ? dtypes : NULL, 0, NULL, NULL, NULL, NULL,
                                       query + 1, value, result);
}

/* get_latent_representation(X) into out (n x k); the call's return */
static int64_t nnscvi_latent(int64_t family, int64_t state, float *out) {
    int64_t result = 0, rows = 0, cols = 0, dtype = -1;
    double value = 0;
    int64_t rc = nnscvi_query(family, state, NNSCVI_Q_LATENT, 0, NULL, NULL, NULL, NULL, NULL, &value, &result);
    if (rc != 0) return rc;
    OK(mojolearn_result_get(result, "latent", out, (int64_t)(NNSCVI_N * NNSCVI_K * sizeof(float)), MOJOLEARN_DTYPE_F32,
                            &rows, &cols, &dtype));
    CHECK(rows == NNSCVI_N && cols == NNSCVI_K, "latent is %lld x %lld, not 12 x 2", (long long)rows, (long long)cols);
    mojolearn_result_free(result);
    return 0;
}

static void nnscvi_fit_case(void) {
    char a[128], b[128], c[128], s[128];
    int64_t fa = -1, fb = -1, fc = -1, fs = -1;
    /* (rt2) one step per C call here: the crash of ab258b816e came before any line this part printed */
    NNSCVI_STEP("new a");
    int64_t ea = nnscvi_new(0, &fa);
    NNSCVI_STEP("new b");
    int64_t eb = nnscvi_new(0, &fb);
    NNSCVI_STEP("new c (random_state=1)");
    int64_t ec = nnscvi_new(1, &fc);
    NNSCVI_STEP("new s");
    int64_t es = nnscvi_new(0, &fs);
    NNSCVI_STEP("dense fit a");
    CHECK(nnscvi_fit(fa, ea) == 0, "SCVI.fit(counts): %s", last_error());
    NNSCVI_STEP("dense fit b");
    CHECK(nnscvi_fit(fb, eb) == 0, "the same fit again: %s", last_error());
    NNSCVI_STEP("dense fit c");
    CHECK(nnscvi_fit(fc, ec) == 0, "SCVI(random_state=1).fit: %s", last_error());
    NNSCVI_STEP("digests a b c");
    nnscvi_digest(fa, ea, a, sizeof a);
    nnscvi_digest(fb, eb, b, sizeof b);
    nnscvi_digest(fc, ec, c, sizeof c);
    CHECK(a[0] != '\0' && strcmp(a, b) == 0, "two fits of one setting: digests %s and %s", a, b);
    CHECK(strcmp(a, c) != 0, "another random_state trains to the same digest %s", a);
    /* the counts as a CSR descriptor: the dense fit's digest */
    NNSCVI_STEP("CSR fit");
    {
        int32_t indptr[NNSCVI_N + 1];
        int32_t indices[NNSCVI_N * NNSCVI_D];
        float data[NNSCVI_N * NNSCVI_D];
        int64_t nnz = 0;
        indptr[0] = 0;
        for (int r = 0; r < NNSCVI_N; r++) {
            for (int g = 0; g < NNSCVI_D; g++) {
                float v = MOJOLEARN_CONFORMANCE_COUNTS_X[r * NNSCVI_D + g];
                if (v != 0.0f) {
                    indices[nnz] = g;
                    data[nnz] = v;
                    nnz++;
                }
            }
            indptr[r + 1] = (int32_t)nnz;
        }
        mojolearn_sparse csr = {MOJOLEARN_SPARSE_CSR, NNSCVI_N, NNSCVI_D, nnz, data, MOJOLEARN_DTYPE_F32, indices,
                                MOJOLEARN_DTYPE_I32, indptr, MOJOLEARN_DTYPE_I32, 0, 0};
        int64_t rc = mojolearn_member_fit(fs, es, &csr, NNSCVI_N, NNSCVI_D, MOJOLEARN_LAYOUT_SPARSE, NULL, 0, 0,
                                          MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0,
                                          MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL);
        CHECK(rc == 0, "SCVI.fit(CSR counts): %s", last_error());
        nnscvi_digest(fs, es, s, sizeof s);
        CHECK(strcmp(a, s) == 0, "the CSR fit's digest %s differs from the dense fit's %s", s, a);
    }
    /* fit_transform == get_latent_representation after the same fit */
    NNSCVI_STEP("fit_transform and latent");
    {
        int64_t ft = -1;
        int64_t et = nnscvi_new(0, &ft);
        float fitted[NNSCVI_N * NNSCVI_K], latent[NNSCVI_N * NNSCVI_K];
        int64_t rc = mojolearn_member_fit(ft, et, MOJOLEARN_CONFORMANCE_COUNTS_X, NNSCVI_N, NNSCVI_D,
                                          MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                          MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_TRANSFORM, fitted, NNSCVI_N,
                                          NNSCVI_K, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL);
        CHECK(rc == 0, "SCVI.fit_transform: %s", last_error());
        /* leftovers-a: the crash of dcb495ca05 followed "fit_transform and latent": this line tells the fit (above)
           from the first latent query (an admit query with one of its two declared arrays) */
        NNSCVI_STEP("fit_transform returned; latent query");
        CHECK(nnscvi_latent(ft, et, latent) == 0, "get_latent_representation: %s", last_error());
        NNSCVI_STEP("latent returned");
        CHECK(memcmp(fitted, latent, sizeof latent) == 0, "fit_transform differs from the fitted latent mean");
        for (int i = 0; i < NNSCVI_N * NNSCVI_K; i++) CHECK(isfinite(latent[i]), "latent[%d] is not finite", i);
        mojolearn_member_free(ft, et);
    }
    /* get_elbo: a finite mean in *value; get_reconstruction_error: its RESULT field */
    NNSCVI_STEP("get_elbo and get_reconstruction_error");
    {
        double value = NAN;
        int64_t result = 0, rows = 0, cols = 0, dtype = -1;
        OK(nnscvi_query(fa, ea, NNSCVI_Q_ELBO, 0, NULL, NULL, NULL, NULL, NULL, &value, &result));
        CHECK(isfinite(value), "get_elbo is not finite");
        if (result) mojolearn_result_free(result);
        double loss = NAN;
        OK(nnscvi_query(fa, ea, NNSCVI_Q_RECONSTRUCTION, 0, NULL, NULL, NULL, NULL, NULL, &value, &result));
        OK(mojolearn_result_get(result, "reconstruction_loss", &loss, (int64_t)sizeof loss, MOJOLEARN_DTYPE_F64, &rows,
                                &cols, &dtype));
        CHECK(isfinite(loss) && loss > 0, "reconstruction_loss %g is not a positive number", loss);
        mojolearn_result_free(result);
        if (!(isfinite(loss) && loss > 0)) {
            /* rt4-trace (smoke 3347bc5613 :172, -1.75132): the C entry hands scvi_infer the old door's words (code,
               chunk, n_samples 1, give_mean, return_mean, latent_library 0, seed words, return_dist 0; library_size
               1.0; the fitted params_ in place; X dense f32 C order), so the sign is the kernel's: each cell's
               -sum_g log p(x | z) (return_mean=False, not negated) and the ELBO print which cells and genes go
               positive in log p, for the next round to localise (spf_count_value ZINB, the program replay) */
            const char *k[1] = {"return_mean"};
            int64_t kk[1] = {MOJOLEARN_VALUE_BOOL};
            double nn[1] = {0};
            int64_t ii[1] = {0};
            float cells[NNSCVI_N];
            int64_t per = 0;
            printf("capi_smoke: p3nnscvi diag get_elbo %g\n", value);
            if (nnscvi_query(fa, ea, NNSCVI_Q_RECONSTRUCTION, 1, k, kk, nn, ii, NULL, &value, &per) == 0 && per &&
                mojolearn_result_get(per, "reconstruction_loss", cells, (int64_t)sizeof cells, MOJOLEARN_DTYPE_F32,
                                     &rows, &cols, &dtype) == 0) {
                for (int i = 0; i < NNSCVI_N; i++)
                    printf("capi_smoke: p3nnscvi diag cell %d counts %g %g %g reconstruction_loss %g\n", i,
                           MOJOLEARN_CONFORMANCE_COUNTS_X[i * NNSCVI_D], MOJOLEARN_CONFORMANCE_COUNTS_X[i * NNSCVI_D + 1],
                           MOJOLEARN_CONFORMANCE_COUNTS_X[i * NNSCVI_D + 2], cells[i]);
            } else {
                printf("capi_smoke: p3nnscvi diag per-cell query: %s\n", last_error());
            }
            if (per) mojolearn_result_free(per);
        }
    }
    mojolearn_member_free(fa, ea);
    mojolearn_member_free(fb, eb);
    mojolearn_member_free(fc, ec);
    mojolearn_member_free(fs, es);
}

static void nnscvi_refusal_case(void) {
    /* n_hidden=1.5: checked at fit, the door's `_int` (:57-60) */
    NNSCVI_STEP("refusals");
    {
        const char *k[1] = {"n_hidden"};
        int64_t kk[1] = {MOJOLEARN_VALUE_FLOAT};
        double nn[1] = {1.5};
        int64_t ii[1] = {0};
        int64_t f = -1, e = 0;
        int64_t rc = mojolearn_estimator_new_named("SCVI", 1, k, kk, nn, ii, NULL, NULL, &f, &e);
        if (rc == 0) rc = nnscvi_fit(f, e);
        CHECK(rc != 0, "SCVI(n_hidden=1.5).fit was not refused");
        if (rc != 0) EXPECT_TEXT("TypeError: SCVI: n_hidden must be an integer");
        if (e) mojolearn_member_free(f, e);
    }
    /* a query before fit (:633-634), and indices given (:295-297) */
    NNSCVI_STEP("refusals: a query before fit, then indices");
    {
        int64_t f = -1, result = 0;
        double value = 0;
        int64_t e = nnscvi_new(0, &f);
        float latent[NNSCVI_N * NNSCVI_K];
        CHECK(nnscvi_latent(f, e, latent) != 0, "get_latent_representation before fit was not refused");
        EXPECT_TEXT("NotFittedError: this SCVI instance is not fitted yet; call fit first");
        CHECK(nnscvi_fit(f, e) == 0, "SCVI.fit: %s", last_error());
        const char *k[1] = {"indices"};
        int64_t kk[1] = {MOJOLEARN_VALUE_INT};
        double nn[1] = {0};
        int64_t ii[1] = {0};
        CHECK(nnscvi_query(f, e, NNSCVI_Q_LATENT, 1, k, kk, nn, ii, NULL, &value, &result) != 0,
              "get_latent_representation(indices=0) was not refused");
        EXPECT_TEXT("ValueError: SCVI.get_latent_representation: indices is not offered: pass the cells' rows, "
                    "X[indices] (and their batch and label codes)");
        mojolearn_member_free(f, e);
    }
}

static void nnscvi_save_load_case(void) {
    int64_t f = -1, lf = -1, loaded = 0, result = 0;
    double value = 0;
    NNSCVI_STEP("save case: new, fit, latent");
    int64_t e = nnscvi_new(0, &f);
    CHECK(nnscvi_fit(f, e) == 0, "SCVI.fit: %s", last_error());
    float before[NNSCVI_N * NNSCVI_K], after[NNSCVI_N * NNSCVI_K];
    CHECK(nnscvi_latent(f, e, before) == 0, "latent: %s", last_error());
    NNSCVI_STEP("save");
    {
        const char *k[2] = {"dir_path", "overwrite"};
        int64_t kk[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_BOOL};
        double nn[2] = {0, 1};
        int64_t ii[2] = {0, 1};
        const char *tt[2] = {"capi_smoke_nnscvi_model", NULL};
        CHECK(nnscvi_query(f, e, NNSCVI_Q_SAVE, 2, k, kk, nn, ii, tt, &value, &result) == 0, "SCVI.save: %s",
              last_error());
        if (result) mojolearn_result_free(result);
    }
    {
        const char *k[1] = {"dir_path"};
        int64_t kk[1] = {MOJOLEARN_VALUE_TEXT};
        double nn[1] = {0};
        int64_t ii[1] = {0};
        const char *tt[1] = {"capi_smoke_nnscvi_model"};
        OK(mojolearn_estimator_new_named("SCVI.load", 1, k, kk, nn, ii, tt, NULL, &lf, &loaded));
    }
    NNSCVI_STEP("load: latent and digest of the loaded state");
    if (loaded) {
        CHECK(nnscvi_latent(lf, loaded, after) == 0, "latent of the loaded model: %s", last_error());
        CHECK(memcmp(before, after, sizeof after) == 0, "the loaded model's latent representation differs");
        /* leftovers (nn-scvi D2): the loaded state digests equal to the state that was saved */
        char saved_digest[80] = {0}, loaded_digest[80] = {0};
        nnscvi_digest(f, e, saved_digest, sizeof saved_digest);
        nnscvi_digest(lf, loaded, loaded_digest, sizeof loaded_digest);
        CHECK(saved_digest[0] != '\0' && strcmp(saved_digest, loaded_digest) == 0,
              "SCVI.load's digest %s differs from the saved model's %s", loaded_digest, saved_digest);
        mojolearn_member_free(lf, loaded);
    }
    NNSCVI_STEP("load of a missing directory");
    {
        const char *k[1] = {"dir_path"};
        int64_t kk[1] = {MOJOLEARN_VALUE_TEXT};
        double nn[1] = {0};
        int64_t ii[1] = {0};
        const char *tt[1] = {"capi_smoke_nnscvi_absent"};
        int64_t g = -1, s = 0;
        CHECK(mojolearn_estimator_new_named("SCVI.load", 1, k, kk, nn, ii, tt, NULL, &g, &s) != 0,
              "SCVI.load of a missing directory was not refused");
        EXPECT_TEXT("FileNotFoundError: SCVI.load: no saved model at capi_smoke_nnscvi_absent/model.npz");
        if (s) mojolearn_member_free(g, s);
    }
    mojolearn_member_free(f, e);
}

static void smoke_p3nnscvi(void) {
    nnscvi_fit_case();
    nnscvi_refusal_case();
    nnscvi_save_load_case();
    NNSCVI_STEP("done");
}

#endif

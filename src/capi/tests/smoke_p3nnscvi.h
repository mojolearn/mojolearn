/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3nnscvi.h: SCVI FROM PLAIN C (lane nn-scvi, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.2 row SCVI).
 * Included by capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and
 * conformance.h, run from main() as smoke_p3nnscvi() (part "p3nnscvi"). Every state is made BY NAME on
 * MOJOLEARN_DEVICE_DEFAULT. There is no SCVI oracle fixture (checks/oracle_fixtures has none), so expectations are
 * PROPERTIES of the model and the door's refusal texts (bindings/scvi_pyapi_door.mojo file:line beside each), never
 * numbers this lane computed. Data: the counts fixture (12 cells x 3 genes, MOJOLEARN_CONFORMANCE_COUNTS_X).
 *
 *   sparse X          the counts as a CSR descriptor fit to the dense fit's digest (scvi_model.mojo ScviCounts: the
 *                     same rows give the same dense words)
 *   (save / load: SCVI.save then SCVI.load is member case conv_b.p3nnscvi_save_load_case; lane conv-b, 2026-12-09)
 *
 * (Two fits of one setting, another random_state, fit_transform = latent, get_elbo / get_reconstruction_error, the
 * refusals (a float n_hidden, a query before fit, indices given) and SCVI.load of a missing directory are member cases
 * csmoke_c.p3nnscvi_* of capi/tests/member_cases_csmoke_c.json; lane csmoke2-c, 2026-12-09.)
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
       NNSCVI_Q_LATENT = 1, NNSCVI_Q_SAVE = 10 };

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

/* the sparse descriptor (stays C: a CSR X is the C interface's form) */
static void nnscvi_fit_case(void) {
    char a[128], s[128];
    int64_t fa = -1, fs = -1;
    /* (rt2) one step per C call here: the crash of ab258b816e came before any line this part printed */
    NNSCVI_STEP("new a");
    int64_t ea = nnscvi_new(0, &fa);
    NNSCVI_STEP("new s");
    int64_t es = nnscvi_new(0, &fs);
    NNSCVI_STEP("dense fit a");
    CHECK(nnscvi_fit(fa, ea) == 0, "SCVI.fit(counts): %s", last_error());
    NNSCVI_STEP("digest a");
    nnscvi_digest(fa, ea, a, sizeof a);
    CHECK(a[0] != '\0', "SCVI.fit(counts) digests to an empty text");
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
    mojolearn_member_free(fa, ea);
    mojolearn_member_free(fs, es);
}

/* (SCVI.save then the constructor SCVI.load: member case conv_b.p3nnscvi_save_load_case; lane conv-b) */

static void smoke_p3nnscvi(void) {
    nnscvi_fit_case();
    NNSCVI_STEP("done");
}

#endif

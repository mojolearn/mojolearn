/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_new_csp.h: CSP AND SPoC THROUGH C (lane new-csp, 2026-12-06). Included by capi/tests/capi_smoke.c AFTER its
 * macros (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and called as `smoke_new_csp();` from main (WIRING LINES of
 * ~/mojolearn-evidence/briefs-20261206/new-csp-RESULT.md).
 *
 * X is epochs x channels x times (rank 3): n rows of c * t floats with MOJOLEARN_X_STEPS(c). EXPECTATIONS ARE CLOSED
 * FORMS of MNE's definitions on exact data (every covariance diagonal, so every eigenproblem is solved by hand):
 *
 *   AUDIT (audit-new-csp): MNE's `_compute_covariance_auto` multiplies every estimate by n / (n - 1), n its sample
 *   count (`cov *= data.shape[0] / (data.shape[0] - 1)`): each two-epoch class below (8 samples) is 8/7 of the
 *   biased covariance written next to it, the one-epoch class 9 is 4/3, every SPoC epoch (4 samples) 4/3. With the
 *   same factor on both classes the eigenvalues stay, the filters scale by sqrt(7/8) (CSP_UB), the patterns by
 *   sqrt(8/7) and the band powers by 7/8; the values below are corrected that way (the old ones were the biased).
 *
 *   TWO CLASSES (labels 3 and 7, two epochs each, 2 channels x 4 times):
 *     class 3: ch0 = [2,-2,2,-2], ch1 = [1,1,-1,-1]  -> C_3 = diag(4, 1)    (Gram / (2 epochs x 4 times))
 *     class 7: ch0 = [1,1,-1,-1], ch1 = [3,-3,3,-3]  -> C_7 = diag(1, 9)
 *     eigh(C_3, C_3 + C_7): lambda = 4/5 (ch0, v = e0 / sqrt 5) and 1/10 (ch1, v = e1 / sqrt 10), v' B v = 1;
 *     'mutual_info' orders by |lambda - 0.5| descending: ch1 (0.4) then ch0 (0.3):
 *       filters_ = [[0, +-1/sqrt 10], [+-1/sqrt 5, 0]], patterns_ = pinv(V) = [[0, +-sqrt 10], [+-sqrt 5, 0]],
 *       eigenvalues_ = [0.1, 0.8];
 *     band power per epoch: filter 0 -> class 3: 1/10, class 7: 9/10; filter 1 -> class 3: 4/5, class 7: 1/5;
 *       mean_ = [0.5, 0.5], std_ = [0.4, 0.3] (population); transform (log None): log of the powers;
 *       log=False: (power - mean_) / std_ = [-1, 1] / [1, -1];
 *     'alternate': argsort(lambda) = [ch1, ch0]; ix[0] = the largest (ch0), ix[1] = the smallest (ch1).
 *   THREE CLASSES (the two above plus class 9: ch0 = [1,1,-1,-1], ch1 = [1,-1,1,-1] -> diag(1, 1)): every
 *     covariance diagonal, so Pham's joint diagonalizer stays I (every g12 = 0); with the unbiasing (8/7, 8/7, 4/3)
 *     the equal-weight mean ('concat' weighs every class by the channel count) is diag(148/63, 268/63);
 *     `_normalize_eigenvectors` gives e0 sqrt(63/148) and e1 sqrt(63/268); MNE's mutual information: ch0 0.065815,
 *     ch1 0.075680 -> ch1 first: filters_ = [[0, +-0.484845], [+-0.652438, 0]].
 *   SPoC (target y = s^2 = [1, 4, 9, 16]; ch0 = s [1,-1,1,-1], ch1 = [1,1,-1,-1]): per-epoch covariances
 *     4/3 diag(s^2, 1); C = diag(10, 4/3); z = (y - 7.5) / 5.678908 (population std); Cz = 4/3 diag(5.678908, 0);
 *     eigh(Cz, C): 0.757188 (ch0, e0 / sqrt 10) and 0 (ch1, e1 sqrt(3/4)); |lambda| descending:
 *       filters_ = [[+-0.316228, 0], [0, +-0.866025]], eigenvalues_ = [0.757188, 0].
 * The filters' signs are the eigensolver's (LAPACK's are arbitrary too): every check reads |value|.
 */
#ifndef MOJOLEARN_SMOKE_NEW_CSP_H
#define MOJOLEARN_SMOKE_NEW_CSP_H

#define CSP_C 2
#define CSP_T 4
/* MNE's unbiasing of the 8-sample class estimates, inverted (module note) */
#define CSP_UB (7.0 / 8.0)

/* epochs: class 3, class 3, class 7, class 7, class 9 (the three-class case reads all five) */
static const float CSP_X[5 * CSP_C * CSP_T] = {
    2, -2, 2, -2, 1, 1, -1, -1,
    2, -2, 2, -2, 1, 1, -1, -1,
    1, 1, -1, -1, 3, -3, 3, -3,
    1, 1, -1, -1, 3, -3, 3, -3,
    1, 1, -1, -1, 1, -1, 1, -1};
static const double CSP_Y[5] = {3, 3, 7, 7, 9};

/* SPoC: ch0 = s [1,-1,1,-1], ch1 = [1,1,-1,-1], s = 1, 2, 3, 4 */
static const float SPOC_X[4 * CSP_C * CSP_T] = {
    1, -1, 1, -1, 1, 1, -1, -1,
    2, -2, 2, -2, 1, 1, -1, -1,
    3, -3, 3, -3, 1, 1, -1, -1,
    4, -4, 4, -4, 1, 1, -1, -1};
static const float SPOC_Y[4] = {1, 4, 9, 16};

static int csp_close(double got, double want, double tol) {
    return fabs(fabs(got) - fabs(want)) <= tol * (1.0 + fabs(want));
}

static int64_t csp_new(const char *est, int64_t n, const char *const *keys, const int64_t *kinds,
                       const double *numbers, const int64_t *integers, const char *const *texts, int64_t *family) {
    int64_t state = 0;
    OK(mojolearn_estimator_new_named(est, n, keys, kinds, numbers, integers, texts, NULL, family, &state));
    return state;
}

static void csp_fit(int64_t family, int64_t state, int64_t epochs) {
    OK(mojolearn_member_fit(family, state, CSP_X, epochs, CSP_C * CSP_T, MOJOLEARN_DTYPE_F32, CSP_Y, epochs, 1,
                            MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS,
                            MOJOLEARN_X_STEPS(CSP_C), 0, NULL, 0, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL,
                            NULL, NULL));
}

static void csp_attr(const char *est, int64_t state, const char *name, float *dst, int64_t bytes, int64_t want_rows,
                     int64_t want_cols) {
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_estimator_attribute(est, state, name, dst, bytes, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
    CHECK(rows * (cols > 0 ? cols : 1) == want_rows * (want_cols > 0 ? want_cols : 1),
          "%s %s shape %lld x %lld, want %lld x %lld", est, name, (long long)rows, (long long)cols,
          (long long)want_rows, (long long)want_cols);
}

/* ---- THE FUNCTIONS of mojolearn.signal.cross.v1 (closed forms; X rank 3 through the ABI 9 array words) ----
 *   covariances: one epoch, ch0 = [1,-1,1,-1], ch1 = [1,1,-1,-1] (zero means, orthogonal): 'scm' = X X' / 4 = I,
 *     'cov' = X X' / 3 = (4/3) I, 'corr' = I.
 *   coherence_multitaper / csd_array_multitaper of two IDENTICAL channels: S_01 = S_00 word for word (the same
 *     products in the same order) and its imaginary part 0, so the coherence is 1 at every frequency.
 *   tfr_array_multitaper of a pure 10 Hz cosine (sfreq 100, 200 samples), freqs [5, 10, 15], n_cycles 10,
 *     output='power': at the middle time the 10 Hz power exceeds the 5 and 15 Hz powers (each wavelet's band is
 *     time_bandwidth / t_win = 4 f / n_cycles wide: 5 +- 1 Hz and 15 +- 3 Hz do not reach 10 Hz). */
static const float CSP_FN_NOISE[32] = {0.3f, -1.2f, 0.8f, 0.1f, -0.5f, 1.7f, -0.9f, 0.4f, 1.1f, -0.2f, -1.4f, 0.6f,
                                       0.9f, -0.7f, 0.2f, 1.3f, -1.1f, 0.5f, 0.05f, -0.6f, 1.0f, -1.5f, 0.7f, 0.25f,
                                       -0.35f, 1.2f, -0.8f, 0.45f, -1.0f, 0.15f, 0.95f, -0.4f};

static int64_t csp_fn(const char *name) {
    int64_t id = -1;
    OK(mojolearn_function_find(name, &id));
    return id;
}

static void smoke_new_csp_functions(void) {
    /* covariances */
    {
        static const float X[8] = {1, -1, 1, -1, 1, 1, -1, -1};
        int64_t id = csp_fn("signal.covariances");
        const char *est_names[3] = {"scm", "cov", "corr"};
        double want_diag[3] = {1.0, 4.0 / 3.0, 1.0};
        for (int k = 0; k < 3; k++) {
            const char *keys[1] = {"estimator"};
            int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
            const char *texts[1] = {est_names[k]};
            /* the header's contract: keys, kinds and numbers hold n values (a TEXT value's number is not read) */
            double numbers[1] = {0};
            const char *akeys[1] = {"X"};
            const void *arrays[1] = {X};
            int64_t ranks[1] = {3};
            int64_t shape[3] = {1, 2, 4};
            const int64_t *shapes[1] = {shape};
            int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
            float out[4] = {-7, -7, -7, -7};
            void *dsts[1] = {out};
            int64_t dranks[1] = {3};
            int64_t dshape[3] = {1, 2, 2};
            const int64_t *dshapes[1] = {dshape};
            int64_t ddtypes[1] = {MOJOLEARN_DTYPE_F32};
            OK(mojolearn_function_call(id, 1, keys, kinds, numbers, NULL, texts, NULL, NULL, 1, akeys, arrays, ranks,
                                       shapes, dtypes, 1, dsts, dranks, dshapes, ddtypes, NULL, 0, NULL));
            CHECK(fabs(out[0] - want_diag[k]) <= 1e-6 && fabs(out[1]) <= 1e-6 && fabs(out[2]) <= 1e-6
                      && fabs(out[3] - want_diag[k]) <= 1e-6,
                  "covariances(estimator='%s') [%g %g; %g %g], want diag %g", est_names[k], out[0], out[1], out[2],
                  out[3], want_diag[k]);
        }
    }
    /* coherence of identical channels; CSD's cross term equals the auto term */
    {
        float X[2 * 2 * 32];
        for (int e = 0; e < 2; e++)
            for (int c = 0; c < 2; c++)
                for (int t = 0; t < 32; t++)
                    X[(e * 2 + c) * 32 + t] = CSP_FN_NOISE[e == 0 ? t : 31 - t];
        const char *keys[1] = {"sfreq"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
        double numbers[1] = {32.0};
        const char *akeys[1] = {"X"};
        const void *arrays[1] = {X};
        int64_t ranks[1] = {3};
        int64_t shape[3] = {2, 2, 32};
        const int64_t *shapes[1] = {shape};
        int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
        int64_t result = 0;
        /* the visible scalar output `warnings` (signal_cross.json) is answered in `values` (the header: values
           receives the visible SCALAR outputs; NULL is refused for a function that has one) */
        double warnings[1] = {-1};
        OK(mojolearn_function_call(csp_fn("signal.coherence_multitaper"), 1, keys, kinds, numbers, NULL, NULL, NULL,
                                   NULL, 1, akeys, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL, warnings,
                                   1, &result));
        int64_t rank = 0, fshape[8] = {0};
        OK(mojolearn_result_shape(result, "coherence", &rank, fshape));
        CHECK(rank == 3 && fshape[0] == 16 && fshape[1] == 2 && fshape[2] == 2,
              "coherence_multitaper shape rank %lld [%lld %lld %lld], want 3 [16 2 2] (1 .. 16 Hz)", (long long)rank,
              (long long)fshape[0], (long long)fshape[1], (long long)fshape[2]);
        float coh[16 * 4];
        int64_t rows = 0, cols = 0, dtype = -1;
        OK(mojolearn_result_get(result, "coherence", coh, sizeof coh, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
        int bad = 0;
        for (int i = 0; i < 16 * 4; i++)
            if (fabs(coh[i] - 1.0) > 1e-5) bad++;
        CHECK(bad == 0, "coherence of identical channels: %d of 64 words differ from 1", bad);
        OK(mojolearn_result_free(result));
        result = 0;
        OK(mojolearn_function_call(csp_fn("signal.csd_array_multitaper"), 1, keys, kinds, numbers, NULL, NULL, NULL,
                                   NULL, 1, akeys, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL, warnings,
                                   1, &result));
        float re[16 * 4], im[16 * 4];
        OK(mojolearn_result_get(result, "csd_real", re, sizeof re, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
        OK(mojolearn_result_get(result, "csd_imag", im, sizeof im, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
        bad = 0;
        for (int f = 0; f < 16; f++)
            if (re[f * 4 + 1] != re[f * 4] || im[f * 4 + 1] != 0.0f || !(re[f * 4] > 0.0f)) bad++;
        CHECK(bad == 0, "csd_array_multitaper of identical channels: %d of 16 frequencies with S_01 != S_00", bad);
        OK(mojolearn_result_free(result));
    }
    /* the TFR of a pure tone peaks at its frequency */
    {
        float X[200];
        for (int t = 0; t < 200; t++) X[t] = (float)cos(2.0 * 3.141592653589793 * 10.0 * t / 100.0);
        static const double FREQS[3] = {5.0, 10.0, 15.0};
        const char *keys[3] = {"sfreq", "n_cycles", "output"};
        int64_t kinds[3] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_TEXT};
        double numbers[3] = {100.0, 10.0, 0};
        const char *texts[3] = {NULL, NULL, "power"};
        const char *akeys[2] = {"data", "freqs"};
        const void *arrays[2] = {X, FREQS};
        int64_t ranks[2] = {3, 1};
        int64_t s0[3] = {1, 1, 200}, s1[1] = {3};
        const int64_t *shapes[2] = {s0, s1};
        int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F64};
        float power[3 * 200];
        /* dsts are positional over the VISIBLE outputs (signal_cross.json: complex, phase, power, avg_power, itc,
           avg_power_itc; one exists per `output`): 'power' is output 2, the two before it NULL (absent here) */
        void *dsts[3] = {NULL, NULL, power};
        int64_t dranks[3] = {0, 0, 4};
        int64_t dshape[4] = {1, 1, 3, 200};
        const int64_t *dshapes[3] = {NULL, NULL, dshape};
        int64_t ddtypes[3] = {0, 0, MOJOLEARN_DTYPE_F32};
        OK(mojolearn_function_call(csp_fn("signal.tfr_array_multitaper"), 3, keys, kinds, numbers, NULL, texts, NULL,
                                   NULL, 2, akeys, arrays, ranks, shapes, dtypes, 3, dsts, dranks, dshapes, ddtypes,
                                   NULL, 0, NULL));
        CHECK(power[200 + 100] > power[100] && power[200 + 100] > power[400 + 100],
              "tfr_array_multitaper of a 10 Hz tone at t = 1 s: power 5 / 10 / 15 Hz = %g / %g / %g", power[100],
              power[300], power[500]);
    }
    /* one refusal: MNE's words (mne/time_frequency/tfr.py _make_dpss) */
    {
        float X[200] = {0};
        static const double FREQS[1] = {10.0};
        const char *keys[3] = {"sfreq", "time_bandwidth", "output"};
        int64_t kinds[3] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_TEXT};
        double numbers[3] = {100.0, 1.5, 0};
        const char *texts[3] = {NULL, NULL, "power"};
        const char *akeys[2] = {"data", "freqs"};
        const void *arrays[2] = {X, FREQS};
        int64_t ranks[2] = {3, 1};
        int64_t s0[3] = {1, 1, 200}, s1[1] = {1};
        const int64_t *shapes[2] = {s0, s1};
        int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F64};
        REFUSED(mojolearn_function_call(csp_fn("signal.tfr_array_multitaper"), 3, keys, kinds, numbers, NULL, texts,
                                        NULL, NULL, 2, akeys, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL,
                                        NULL, NULL, 0, NULL),
                "tfr_array_multitaper(time_bandwidth=1.5)");
        EXPECT_TEXT("ValueError: time_bandwidth should be >= 2.0 for good tapers");
    }
}

static void smoke_new_csp(void) {
    smoke_new_csp_functions();
    /* ---- CSP(n_components=2), two classes, every method and attribute */
    {
        int64_t family = -1;
        const char *keys[1] = {"n_components"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {2};
        int64_t integers[1] = {2};
        int64_t state = csp_new("CSP", 1, keys, kinds, numbers, integers, NULL, &family);
        csp_fit(family, state, 4);
        float filt[4], pat[4], mean[2], std_[2], ev[2];
        csp_attr("CSP", state, "filters_", filt, sizeof filt, 2, 2);
        CHECK(fabs(filt[0]) <= 1e-6 && csp_close(filt[1], sqrt(CSP_UB / 10.0), 1e-5)
                  && csp_close(filt[2], sqrt(CSP_UB / 5.0), 1e-5) && fabs(filt[3]) <= 1e-6,
              "CSP filters_ [%g %g; %g %g], want [0 %g; %g 0] up to sign", filt[0], filt[1], filt[2], filt[3],
              sqrt(CSP_UB / 10.0), sqrt(CSP_UB / 5.0));
        csp_attr("CSP", state, "patterns_", pat, sizeof pat, 2, 2);
        CHECK(fabs(pat[0]) <= 1e-5 && csp_close(pat[1], sqrt(10.0 / CSP_UB), 1e-5)
                  && csp_close(pat[2], sqrt(5.0 / CSP_UB), 1e-5) && fabs(pat[3]) <= 1e-5,
              "CSP patterns_ [%g %g; %g %g], want [0 %g; %g 0] up to sign", pat[0], pat[1], pat[2], pat[3],
              sqrt(10.0 / CSP_UB), sqrt(5.0 / CSP_UB));
        csp_attr("CSP", state, "mean_", mean, sizeof mean, 1, 2);
        csp_attr("CSP", state, "std_", std_, sizeof std_, 1, 2);
        CHECK(csp_close(mean[0], 0.5 * CSP_UB, 1e-5) && csp_close(mean[1], 0.5 * CSP_UB, 1e-5)
                  && csp_close(std_[0], 0.4 * CSP_UB, 1e-5) && csp_close(std_[1], 0.3 * CSP_UB, 1e-5),
              "CSP mean_ [%g %g] std_ [%g %g], want 7/8 of [0.5 0.5] [0.4 0.3]", mean[0], mean[1], std_[0], std_[1]);
        csp_attr("CSP", state, "eigenvalues_", ev, sizeof ev, 1, 2);
        CHECK(csp_close(ev[0], 0.1, 1e-5) && csp_close(ev[1], 0.8, 1e-5), "CSP eigenvalues_ [%g %g], want [0.1 0.8]",
              ev[0], ev[1]);
        /* transform: log of the band power */
        float feats[8];
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, CSP_X, 4, CSP_C * CSP_T, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, feats, 4, 2,
                                 MOJOLEARN_DTYPE_F32, MOJOLEARN_X_STEPS(CSP_C), NULL));
        CHECK(csp_close(feats[0], log(0.1 * CSP_UB), 1e-5) && csp_close(feats[1], log(0.8 * CSP_UB), 1e-5)
                  && csp_close(feats[6], log(0.9 * CSP_UB), 1e-5) && csp_close(feats[7], log(0.2 * CSP_UB), 1e-5),
              "CSP transform [%g %g .. %g %g], want [%g %g .. %g %g]", feats[0], feats[1], feats[6], feats[7],
              log(0.1 * CSP_UB), log(0.8 * CSP_UB), log(0.9 * CSP_UB), log(0.2 * CSP_UB));
        /* inverse_transform: X (4 x 2) times patterns_' -> 4 x (2 channels x 2 components) */
        float back[16];
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, feats, 4, 2, MOJOLEARN_DTYPE_F32, NULL,
                                 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, back, 4, 4,
                                 MOJOLEARN_DTYPE_F32, 0, NULL));
        /* epoch 0, channel 1, component 0: feats[0] * |patterns_[0][1]|; channel 0, component 1: feats[1] *
         * |patterns_[1][0]| */
        CHECK(csp_close(back[2], log(0.1 * CSP_UB) * sqrt(10.0 / CSP_UB), 1e-4)
                  && csp_close(back[1], log(0.8 * CSP_UB) * sqrt(5.0 / CSP_UB), 1e-4),
              "CSP inverse_transform [%g %g], want %g %g up to sign", back[2], back[1],
              log(0.1 * CSP_UB) * sqrt(10.0 / CSP_UB), log(0.8 * CSP_UB) * sqrt(5.0 / CSP_UB));
        /* the digest of two fits on the same data is one digest */
        int64_t state2 = csp_new("CSP", 1, keys, kinds, numbers, integers, NULL, &family);
        csp_fit(family, state2, 4);
        char d1[128] = "", d2[128] = "";
        int64_t l1 = 0, l2 = 0;
        if (mojolearn_member_digest(family, state, d1, sizeof d1, &l1) == 0
                && mojolearn_member_digest(family, state2, d2, sizeof d2, &l2) == 0) {
            CHECK(strcmp(d1, d2) == 0, "CSP two fits, two digests: %s / %s", d1, d2);
            printf("capi_smoke: new_csp CSP digest %s\n", d1);
        } else {
            printf("capi_smoke: new_csp CSP digest refused: %s\n", last_error());
        }
        OK(mojolearn_member_free(family, state2));
        OK(mojolearn_member_free(family, state));
    }
    /* ---- CSP(log=False, component_order='alternate'): standardized features, the other order */
    {
        int64_t family = -1;
        const char *keys[3] = {"n_components", "log", "component_order"};
        int64_t kinds[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_TEXT};
        double numbers[3] = {2, 0, 0};
        int64_t integers[3] = {2, 0, 0};
        const char *texts[3] = {NULL, NULL, "alternate"};
        int64_t state = csp_new("CSP", 3, keys, kinds, numbers, integers, texts, &family);
        csp_fit(family, state, 4);
        float filt[4];
        csp_attr("CSP", state, "filters_", filt, sizeof filt, 2, 2);
        CHECK(csp_close(filt[0], sqrt(CSP_UB / 5.0), 1e-5) && fabs(filt[1]) <= 1e-6 && fabs(filt[2]) <= 1e-6
                  && csp_close(filt[3], sqrt(CSP_UB / 10.0), 1e-5),
              "CSP(alternate) filters_ [%g %g; %g %g], want [%g 0; 0 %g]", filt[0], filt[1], filt[2], filt[3],
              sqrt(CSP_UB / 5.0), sqrt(CSP_UB / 10.0));
        float feats[8];
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, CSP_X, 4, CSP_C * CSP_T, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, feats, 4, 2,
                                 MOJOLEARN_DTYPE_F32, MOJOLEARN_X_STEPS(CSP_C), NULL));
        /* filter 0 = ch0: class 3 power 0.8 -> (0.8 - 0.5) / 0.3 = 1; class 7 -> -1 */
        CHECK(fabs(feats[0] - 1.0) <= 1e-4 && fabs(feats[6] + 1.0) <= 1e-4,
              "CSP(log=False) transform [%g .. %g], want [1 .. -1]", feats[0], feats[6]);
        OK(mojolearn_member_free(family, state));
    }
    /* ---- CSP, three classes: Pham's joint diagonalization and the mutual-information order */
    {
        int64_t family = -1;
        const char *keys[1] = {"n_components"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {2};
        int64_t integers[1] = {2};
        int64_t state = csp_new("CSP", 1, keys, kinds, numbers, integers, NULL, &family);
        csp_fit(family, state, 5);
        float filt[4];
        csp_attr("CSP", state, "filters_", filt, sizeof filt, 2, 2);
        CHECK(fabs(filt[0]) <= 1e-5 && csp_close(filt[1], sqrt(63.0 / 268.0), 1e-5)
                  && csp_close(filt[2], sqrt(63.0 / 148.0), 1e-5) && fabs(filt[3]) <= 1e-5,
              "CSP(3 classes) filters_ [%g %g; %g %g], want [0 0.484845; 0.652438 0]", filt[0], filt[1], filt[2],
              filt[3]);
        OK(mojolearn_member_free(family, state));
    }
    /* ---- CSP(reg='ledoit_wolf', cov_est='epoch'): served end to end (the values are the oracle fixtures') */
    {
        int64_t family = -1;
        const char *keys[2] = {"reg", "cov_est"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
        double numbers[2] = {0, 0};
        int64_t integers[2] = {0, 0};
        const char *texts[2] = {"ledoit_wolf", "epoch"};
        int64_t state = csp_new("CSP", 2, keys, kinds, numbers, integers, texts, &family);
        csp_fit(family, state, 4);
        float filt[4];
        csp_attr("CSP", state, "filters_", filt, sizeof filt, 2, 2);
        printf("capi_smoke: new_csp CSP(reg='ledoit_wolf', cov_est='epoch') filters_ [%g %g; %g %g]\n", filt[0],
               filt[1], filt[2], filt[3]);
        OK(mojolearn_member_free(family, state));
    }
    /* ---- SPoC(n_components=2): the target-weighted covariance */
    {
        int64_t family = -1;
        const char *keys[1] = {"n_components"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {2};
        int64_t integers[1] = {2};
        int64_t state = csp_new("SPoC", 1, keys, kinds, numbers, integers, NULL, &family);
        OK(mojolearn_member_fit(family, state, SPOC_X, 4, CSP_C * CSP_T, MOJOLEARN_DTYPE_F32, SPOC_Y, 4, 1,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, MOJOLEARN_X_STEPS(CSP_C), 0,
                                NULL, 0, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        float filt[4], ev[2];
        csp_attr("SPoC", state, "filters_", filt, sizeof filt, 2, 2);
        CHECK(csp_close(filt[0], 1.0 / sqrt(10.0), 1e-5) && fabs(filt[1]) <= 1e-6 && fabs(filt[2]) <= 1e-6
                  && csp_close(filt[3], sqrt(0.75), 1e-5),
              "SPoC filters_ [%g %g; %g %g], want [0.316228 0; 0 0.866025]", filt[0], filt[1], filt[2], filt[3]);
        csp_attr("SPoC", state, "eigenvalues_", ev, sizeof ev, 1, 2);
        CHECK(csp_close(ev[0], 0.757188, 1e-5) && fabs(ev[1]) <= 1e-6, "SPoC eigenvalues_ [%g %g], want [0.757188 0]",
              ev[0], ev[1]);
        OK(mojolearn_member_free(family, state));
    }
    /* ---- Xdawn(nfilter=1) (audit-new-csp; pyriemann.spatialfilters.Xdawn), classes 3 and 7 above: Cx = scm of all
     * epochs = (2 * 4 diag(4, 1) + 2 * 4 diag(1, 9)) / 16 = diag(2.5, 5); class 3's scm(P) = diag(4, 1): eigh
     * eigenvalues 1.6 (e0) and 0.2; class 7's diag(1, 9): 0.4 and 1.8 (e1). The largest of each, unit norm:
     * filters_ = [e0; e1] (signs the solver's), evokeds_ = [+-[2,-2,2,-2]; +-[3,-3,3,-3]], and transform(epoch 0) =
     * [+-ch0; +-ch1] = [+-[2,-2,2,-2]; +-[1,1,-1,-1]] */
    {
        int64_t family = -1;
        const char *keys[1] = {"nfilter"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {1};
        int64_t integers[1] = {1};
        int64_t state = csp_new("Xdawn", 1, keys, kinds, numbers, integers, NULL, &family);
        csp_fit(family, state, 4);
        float filt[4], evo[8];
        csp_attr("Xdawn", state, "filters_", filt, sizeof filt, 2, 2);
        CHECK(csp_close(filt[0], 1.0, 1e-5) && fabs(filt[1]) <= 1e-6 && fabs(filt[2]) <= 1e-6
                  && csp_close(filt[3], 1.0, 1e-5),
              "Xdawn filters_ [%g %g; %g %g], want [1 0; 0 1] up to sign", filt[0], filt[1], filt[2], filt[3]);
        csp_attr("Xdawn", state, "evokeds_", evo, sizeof evo, 2, 4);
        CHECK(csp_close(evo[0], 2.0, 1e-5) && csp_close(evo[4], 3.0, 1e-5),
              "Xdawn evokeds_ [%g .. | %g ..], want [2 .. | 3 ..] up to sign", evo[0], evo[4]);
        float proj[8];
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, CSP_X, 1, CSP_C * CSP_T, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, proj, 1, 8,
                                 MOJOLEARN_DTYPE_F32, MOJOLEARN_X_STEPS(CSP_C), NULL));
        CHECK(csp_close(proj[0], 2.0, 1e-5) && csp_close(proj[4], 1.0, 1e-5),
              "Xdawn transform [%g .. | %g ..], want [2 .. | 1 ..] up to sign", proj[0], proj[4]);
        OK(mojolearn_member_free(family, state));
    }
    /* ---- one refusal, MNE 1.13.2's words (CSP._validate_params, `_validate_type(n_components, int)`: the TypeError
     * core/schema/csp.json carries since 1d28be5271; the old text was MNE 1.8's), at construction */
    {
        int64_t family = -1, state = 0;
        const char *keys[1] = {"n_components"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
        double numbers[1] = {1.5};
        REFUSED(mojolearn_estimator_new_named("CSP", 1, keys, kinds, numbers, NULL, NULL, NULL, &family, &state),
                "CSP(n_components=1.5)");
        EXPECT_TEXT("TypeError: n_components must be an instance of int, got <class 'float'> instead.");
    }
    /* ---- and log=True with transform_into='csp_space' (MNE 1.13.2's words, core/schema/csp.json) */
    {
        int64_t family = -1, state = 0;
        const char *keys[2] = {"transform_into", "log"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_BOOL};
        double numbers[2] = {0, 1};
        int64_t integers[2] = {0, 1};
        const char *texts[2] = {"csp_space", NULL};
        REFUSED(mojolearn_estimator_new_named("CSP", 2, keys, kinds, numbers, integers, texts, NULL, &family, &state),
                "CSP(transform_into='csp_space', log=True)");
        EXPECT_TEXT("TypeError: log must be an instance of None when transform_into is 'csp_space', got <class 'bool'> "
                    "instead.");
    }
}

#endif /* MOJOLEARN_SMOKE_NEW_CSP_H */

/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3digest.h: THE CORE'S FITTED DIGESTS through C (lane M-DIGEST, 2026-12-06), included by
 * capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error / is_hex64 / case_* /
 * column_mode). Part "digest".
 *
 * The digest is the core's (core/member_digest.mojo; Andrew, 2026-12-06): `digest_` hashes the schema's fitted
 * attributes that decide the answers plus the packed settings, `training_digest_` the training records, under
 * "<class>#training". Nothing here compares with the existing Python package's digest_ (it is not the same value).
 *
 *   EVERY SERVED ESTIMATOR (each conformance estimator neither refused by name nor a SPEC value): its fixture fitted
 *     twice with its construct values; both digests 64 lowercase hex digits; two equal fits one digest and one
 *     training digest; the two digests differ; printed `capi_smoke: p3digest <estimator> <digest> <training>`; and,
 *     once capi/tests/digest_expected_rows.h holds the stored rows, equal to its row (a served estimator without a
 *     row fails). On a GPU library the same rows are expected: the same fit gives the same digests on every column.
 *   PROPERTIES: a setting no fitted array carries moves digest_ (Normalizer norm 'l1' / 'l2': sklearn Normalizer.fit
 *     only validates X, transform reads norm); the fitted arrays move it (StandardScaler on X and on 2 X: mean_ and
 *     scale_ double); a fit on TEXT labels has a digest, and other label texts on the same codes give another one
 *     (classes_ is hashed as its text).
 *   REFUSALS, in words: an unfitted state (both digests); a state made by mojolearn_member_new (no schema
 *     estimator: DIGEST_REFUSED_WORDS); a fast library's state (digest_'s words); a short buffer writes nothing.
 */
#ifndef MOJOLEARN_SMOKE_P3DIGEST_H
#define MOJOLEARN_SMOKE_P3DIGEST_H

#include <string.h>

typedef struct {
    const char *estimator;
    const char *digest;
    const char *training;
} p3digest_row;

static const p3digest_row P3DIGEST_EXPECTED[] = {
#include "digest_expected_rows.h"
    {NULL, NULL, NULL}};

static const p3digest_row *p3digest_expected(const char *est) {
    for (int i = 0; P3DIGEST_EXPECTED[i].estimator != NULL; i++)
        if (!strcmp(P3DIGEST_EXPECTED[i].estimator, est)) return &P3DIGEST_EXPECTED[i];
    return NULL;
}

/* both digests of a fitted state into digest / training (65 bytes each); 1 when both answered 64 hex digits */
static int p3digest_read(const char *est, int64_t family, int64_t state, char *digest, char *training) {
    int64_t length = 0, training_length = 0;
    digest[0] = training[0] = '\0';
    int64_t rc = mojolearn_member_digest(family, state, digest, 65, &length);
    CHECK(rc == 0, "%s digest refused: %s", est, last_error());
    int64_t rt = mojolearn_member_training_digest(family, state, training, 65, &training_length);
    CHECK(rt == 0, "%s training digest refused: %s", est, last_error());
    if (rc != 0 || rt != 0) return 0;
    CHECK(is_hex64(digest, length), "%s digest '%s' is not 64 lowercase hex digits", est, digest);
    CHECK(is_hex64(training, training_length), "%s training digest '%s' is not 64 lowercase hex digits", est,
          training);
    return 1;
}

/* the case's estimator fitted on its fixture with its construct values, both digests read, the state freed */
static int p3digest_fixture(const mojolearn_conformance_case *k, char *digest, char *training) {
    int64_t family = -1, state = 0;
    case_named v;
    case_values(k, NULL, 0, 0.0, 0, NULL, &v);
    digest[0] = training[0] = '\0';
    OK(case_new(k, &v, &family, &state));
    if (state == 0) return 0;
    case_fit fit = case_fit_of(k);
    int64_t rc = case_fit_call(family, state, &fit, 0, NULL, NULL, NULL);
    CHECK(rc == 0, "%s fixture fit: %s", k->estimator, last_error());
    int got = rc == 0 && p3digest_read(k->estimator, family, state, digest, training);
    OK(mojolearn_member_free(family, state));
    return got;
}

/* 1 when an earlier conformance case names the same estimator (each estimator has several cases) */
static int p3digest_seen(int c) {
    for (int i = 0; i < c; i++)
        if (!strcmp(MOJOLEARN_CONFORMANCE[i].estimator, MOJOLEARN_CONFORMANCE[c].estimator)) return 1;
    return 0;
}

static void p3digest_every(void) {
    int stored = P3DIGEST_EXPECTED[0].estimator != NULL;
    int served = 0;
    for (int c = 0; c < MOJOLEARN_CONFORMANCE_COUNT; c++) {
        const mojolearn_conformance_case *k = &MOJOLEARN_CONFORMANCE[c];
        if (smoke_only && strcmp(smoke_only, k->estimator)) continue;
        if (case_refused_by_name(k) || case_spec_only(k) || case_nested_only(k) || case_gpu_only_here(k)
            || p3digest_seen(c)) continue;
        const char *est = k->estimator;
        char a[65], at[65], b[65], bt[65];
        int first = p3digest_fixture(k, a, at);
        int second = p3digest_fixture(k, b, bt);
        if (!first || !second) continue;
        served++;
        CHECK(!strcmp(a, b), "%s: two equal fits gave digests %s and %s", est, a, b);
        CHECK(!strcmp(at, bt), "%s: two equal fits gave training digests %s and %s", est, at, bt);
        CHECK(strcmp(a, at) != 0, "%s: digest_ and training_digest_ are the same string %s", est, a);
        printf("capi_smoke: p3digest %s %s %s\n", est, a, at);
        if (stored) {
            const p3digest_row *row = p3digest_expected(est);
            CHECK(row != NULL, "%s has no stored digest row (capi/tests/digest_expected_rows.h)", est);
            if (row != NULL) {
                CHECK(!strcmp(row->digest, a), "%s digest %s, stored %s", est, a, row->digest);
                CHECK(!strcmp(row->training, at), "%s training digest %s, stored %s", est, at, row->training);
            }
        }
    }
    printf("capi_smoke: p3digest served %d estimators (stored rows: %s)\n", served, stored ? "compared" : "none yet");
}

enum { P3D_N = 12, P3D_D = 3 };

static void p3digest_rows(float *x, float scale) {
    for (int i = 0; i < P3D_N; i++) {
        x[i * P3D_D] = scale * (float)i * 0.5f;
        x[i * P3D_D + 1] = scale * ((float)((i * 3) % 5) - 2.0f);
        x[i * P3D_D + 2] = scale * (10.0f + (float)((i % 2) * 4));
    }
}

/* an X-only fit of `est` with one text keyword (NULL: defaults); digest into text; 1 when answered */
static int p3digest_x_fit(const char *est, const char *key, const char *value, const float *x, char *digest) {
    int64_t family = -1, state = 0, length = 0;
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
    const char *keys[1] = {key};
    const char *texts[1] = {value};
    double numbers[1] = {0.0};
    digest[0] = '\0';
    if (key)
        OK(mojolearn_estimator_new_named(est, 1, keys, kinds, numbers, NULL, texts, NULL, &family, &state));
    else
        OK(mojolearn_estimator_new_named(est, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    if (state == 0) return 0;
    OK(mojolearn_member_fit(family, state, x, P3D_N, P3D_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t rc = mojolearn_member_digest(family, state, digest, 65, &length);
    CHECK(rc == 0 && is_hex64(digest, length), "%s digest: %s", est, rc ? last_error() : digest);
    OK(mojolearn_member_free(family, state));
    return rc == 0;
}

/* a RandomForestClassifier fitted on two TEXT labels (rows 0 .. 5 `first`, 6 .. 11 `second`); digest into text */
static int p3digest_text_fit(const char *first, const char *second, const float *x, char *digest) {
    char y[P3D_N * 8];
    size_t at = 0;
    for (int i = 0; i < P3D_N; i++) {
        const char *label = i < P3D_N / 2 ? first : second;
        size_t len = strlen(label) + 1;
        memcpy(y + at, label, len);
        at += len;
    }
    const char *k[1] = {"n_estimators"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT}, ii[1] = {4};
    double nn[1] = {0};
    int64_t family = -1, state = 0, length = 0;
    digest[0] = '\0';
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, 1, k, kk, nn, ii, NULL, NULL, &family,
                                     &state));
    if (state == 0) return 0;
    OK(mojolearn_member_fit(family, state, x, P3D_N, P3D_D, MOJOLEARN_DTYPE_F32, y, P3D_N, 1, MOJOLEARN_DTYPE_TEXT,
                            NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                            NULL, NULL, NULL, NULL));
    int64_t rc = mojolearn_member_digest(family, state, digest, 65, &length);
    CHECK(rc == 0 && is_hex64(digest, length), "TEXT-labelled RandomForestClassifier digest: %s",
          rc ? last_error() : digest);
    OK(mojolearn_member_free(family, state));
    return rc == 0;
}

static void p3digest_properties(void) {
    float x[P3D_N * P3D_D], x2[P3D_N * P3D_D];
    p3digest_rows(x, 1.0f);
    p3digest_rows(x2, 2.0f);
    char l1[65], l2[65], s1[65], s2[65], ab[65], cd[65];
    /* a setting no fitted array carries: Normalizer's only fitted attribute is n_features_in_ */
    if (p3digest_x_fit(MOJOLEARN_EST_NORMALIZER, "norm", "l1", x, l1)
        && p3digest_x_fit(MOJOLEARN_EST_NORMALIZER, "norm", "l2", x, l2))
        CHECK(strcmp(l1, l2) != 0, "Normalizer norm='l1' and norm='l2' share the digest %s", l1);
    /* the fitted arrays: mean_ and scale_ of 2 X are twice those of X */
    if (p3digest_x_fit(MOJOLEARN_EST_STANDARDSCALER, NULL, NULL, x, s1)
        && p3digest_x_fit(MOJOLEARN_EST_STANDARDSCALER, NULL, NULL, x2, s2))
        CHECK(strcmp(s1, s2) != 0, "StandardScaler on X and on 2 X share the digest %s", s1);
    /* nothing of the device is hashed (audit-p3-m-digest): device= this column's own name and device=None (the
       library's column) are the same model, so one digest; the cross-column half is the GPU column's stored rows */
    char sd[65];
    if (s1[0] && p3digest_x_fit(MOJOLEARN_EST_STANDARDSCALER, "device",
                                column_device == MOJOLEARN_DEVICE_CPU ? "cpu" : "gpu", x, sd))
        CHECK(!strcmp(s1, sd), "StandardScaler with device=None %s and with the column's device %s", s1, sd);
    /* TEXT labels: served; the same codes under other texts are another model (its classes_ differ) */
    if (p3digest_text_fit("a", "b", x, ab) && p3digest_text_fit("c", "d", x, cd))
        CHECK(strcmp(ab, cd) != 0, "a fit on labels a / b and one on c / d share the digest %s", ab);
}

static void p3digest_refusals(void) {
    int64_t family = -1, state = 0, length = -1;
    char text[65];
    /* unfitted: refused by the member's export, both digests; nothing written to a refused buffer */
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    strcpy(text, "unset");
    REFUSED(mojolearn_member_digest(family, state, text, 65, &length), "the digest of an unfitted state");
    REFUSED(mojolearn_member_training_digest(family, state, text, 65, &length),
            "the training digest of an unfitted state");
    CHECK(!strcmp(text, "unset"), "a refused digest wrote '%s'", text);
    float x[P3D_N * P3D_D];
    p3digest_rows(x, 1.0f);
    OK(mojolearn_member_fit(family, state, x, P3D_N, P3D_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    char small[8] = "unset";
    REFUSED(mojolearn_member_training_digest(family, state, small, (int64_t)sizeof small, &length),
            "a short training digest buffer");
    CHECK(!strcmp(small, "unset"), "a refused training digest wrote '%s'", small);
    OK(mojolearn_member_training_digest(family, state, NULL, 0, &length));
    CHECK(length == 64, "the training digest's length %lld", (long long)length);
    OK(mojolearn_member_free(family, state));
    /* a state made by mojolearn_member_new has no schema estimator (StandardScaler's six NEW words, scaler_case) */
    double params[6] = {0.0, 1.0, 1.0, 0.0, 0.0, 1.0};
    state = 0;
    OK(mojolearn_member_new(MOJOLEARN_FAMILY_SCALER, params, 6, MOJOLEARN_DEVICE_DEFAULT, &state));
    if (state != 0) {
        REFUSED(mojolearn_member_digest(MOJOLEARN_FAMILY_SCALER, state, text, 65, &length), "a raw state's digest");
        CHECK(strstr(last_error(), DIGEST_REFUSED_WORDS) != NULL, "raw state digest refusal: %s", last_error());
        REFUSED(mojolearn_member_training_digest(MOJOLEARN_FAMILY_SCALER, state, text, 65, &length),
                "a raw state's training digest");
        CHECK(strstr(last_error(), DIGEST_REFUSED_WORDS) != NULL, "raw state training digest refusal: %s",
              last_error());
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_SCALER, state));
    }
}

static void smoke_p3digest(void) {
    if (column_mode == MOJOLEARN_MODE_FAST) {
        /* a fast library's state has neither digest, in digest_'s words (fast promises no identical bits) */
        int64_t family = -1, state = 0, length = 0;
        float x[P3D_N * P3D_D];
        char text[65];
        p3digest_rows(x, 1.0f);
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                         &state));
        OK(mojolearn_member_fit(family, state, x, P3D_N, P3D_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        REFUSED(mojolearn_member_digest(family, state, text, 65, &length), "a fast state's digest");
        EXPECT_TEXT("AttributeError: digest_ exists in identical mode only: fast mode promises no identical bits, so "
                    "a fast model has no digest");
        REFUSED(mojolearn_member_training_digest(family, state, text, 65, &length), "a fast state's training digest");
        EXPECT_TEXT("AttributeError: digest_ exists in identical mode only: fast mode promises no identical bits, so "
                    "a fast model has no digest");
        OK(mojolearn_member_free(family, state));
        return;
    }
    p3digest_every();
    if (smoke_only) return;
    p3digest_properties();
    p3digest_refusals();
}

#endif /* MOJOLEARN_SMOKE_P3DIGEST_H */

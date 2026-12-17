/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3save.h: MODEL FILES THROUGH C (lane P3-S1 SAVE-LOAD, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md section
 * 6). Included by capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, REFUSED, last_error) and called as
 * `smoke_p3save();` from main (part "save").
 *
 * A KMeans the library fits through the C functions is
 *   1. named by mojolearn_model_format from its saved bytes ("mojolearn-kmeans-1"),
 *   2. saved by the two-call protocol (sizing, a buffer one byte short refused with nothing written, the copy) into
 *      the bytes a one-call save into a large buffer gives,
 *   3. loaded from those bytes: the loaded state's digest is the fitted state's, and saved again it gives the same
 *      bytes (one writer),
 * and untrusted bytes are refused in words: the file cut short (load and format), bytes that are no ZIP, an empty
 * file and NULL bytes.
 *
 * (2026-12-16) The part's fixture table (one archive per estimator written by the old Python package, its outputs in an
 * .expect file, the format refusals and the absent attributes) is deleted: its writer, tools/ops/gen_archive_fixtures.py,
 * needed the old Python package and was deleted with it by 4deadb5338, the archives were never committed, and every
 * case of the table was SKIPPED on every run since (a part that passed without testing). The round trip of every
 * estimator's model file through the public save and load is the verify's (core/verify_run.mojo `_roundtrip_check`,
 * the lanes with a round trip); the cases a library-made model can carry are here. Recoverable at 4deadb5338.
 */
#ifndef MOJOLEARN_SMOKE_P3SAVE_H
#define MOJOLEARN_SMOKE_P3SAVE_H

/* Eight rows of two features in two groups: the fixture of the KMeans fit (two clusters). */
static const float P3SAVE_X[16] = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f,
                                   5.0f, 5.0f, 5.0f, 6.0f, 6.0f, 5.0f, 6.0f, 6.0f};

/* A KMeans(n_clusters=2, random_state=0) fitted on P3SAVE_X; *family / *state its handles (state 0: not made). */
static void p3save_fitted(int64_t *family, int64_t *state) {
    const char *keys[2] = {"n_clusters", "random_state"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double numbers[2] = {2.0, 0.0};
    int64_t integers[2] = {2, 0};
    *family = -1;
    *state = 0;
    OK(mojolearn_estimator_new_named("KMeans", 2, keys, kinds, numbers, integers, NULL, NULL, family, state));
    if (!*state) return;
    OK(mojolearn_member_fit(*family, *state, P3SAVE_X, 8, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32,
                            NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
}

static void p3save_protocol(void) {
    int64_t family = -1, state = 0;
    p3save_fitted(&family, &state);
    if (!state) return;
    /* 2. the two-call save and the one-call save */
    int64_t sized = 0;
    OK(mojolearn_model_save(family, state, NULL, 0, &sized));
    CHECK(sized > 22, "the sized model file is %lld bytes", (long long)sized);
    if (sized <= 22) {
        OK(mojolearn_member_free(family, state));
        return;
    }
    unsigned char *two = (unsigned char *)calloc((size_t)sized + 16, 1);
    int64_t got = 0;
    REFUSED(mojolearn_model_save(family, state, two, sized - 1, &got), "a buffer one byte short");
    CHECK(two[0] == 0, "a refused save wrote into the buffer");
    OK(mojolearn_model_save(family, state, two, sized, &got));
    CHECK(got == sized, "the copy is %lld bytes, the sizing call said %lld", (long long)got, (long long)sized);
    unsigned char *one = (unsigned char *)calloc((size_t)sized + 16, 1);
    int64_t got1 = 0;
    OK(mojolearn_model_save(family, state, one, sized + 16, &got1));
    CHECK(got1 == sized && memcmp(one, two, (size_t)sized) == 0, "the two-call and the one-call save differ");
    /* 1. the tag, without loading */
    char tag[64];
    int64_t tag_len = 0;
    OK(mojolearn_model_format(two, sized, tag, sizeof tag, &tag_len));
    CHECK(strcmp(tag, "mojolearn-kmeans-1") == 0, "KMeans: format %s, want mojolearn-kmeans-1", tag);
    /* 3. load: the same digest, and the same bytes saved again */
    int64_t family2 = -1, state2 = 0;
    OK(mojolearn_model_load(two, sized, MOJOLEARN_DEVICE_DEFAULT, &family2, &state2));
    if (state2) {
        char d1[80], d2[80];
        int64_t l1 = 0, l2 = 0;
        OK(mojolearn_member_digest(family, state, d1, sizeof d1, &l1));
        OK(mojolearn_member_digest(family2, state2, d2, sizeof d2, &l2));
        CHECK(strcmp(d1, d2) == 0, "KMeans: the digest after save -> load differs (%s / %s)", d1, d2);
        int64_t again_len = 0;
        OK(mojolearn_model_save(family2, state2, NULL, 0, &again_len));
        unsigned char *again = (unsigned char *)calloc((size_t)(again_len > 0 ? again_len : 1), 1);
        OK(mojolearn_model_save(family2, state2, again, again_len, &again_len));
        CHECK(again_len == sized && memcmp(again, two, (size_t)sized) == 0,
              "KMeans: save(load(bytes)) is %lld bytes, the first save %lld; the bytes differ", (long long)again_len,
              (long long)sized);
        free(again);
        OK(mojolearn_member_free(family2, state2));
    }
    /* untrusted bytes */
    int64_t f2 = -1, s2 = 0;
    REFUSED(mojolearn_model_load(two, sized / 2, MOJOLEARN_DEVICE_DEFAULT, &f2, &s2), "a model file cut short");
    unsigned char junk[64];
    for (int i = 0; i < 64; i++) junk[i] = (unsigned char)(i * 37 + 11);
    REFUSED(mojolearn_model_load(junk, 64, MOJOLEARN_DEVICE_DEFAULT, &f2, &s2), "bytes that are no ZIP");
    REFUSED(mojolearn_model_load(junk, 0, MOJOLEARN_DEVICE_DEFAULT, &f2, &s2), "an empty model file");
    REFUSED(mojolearn_model_format(two, sized / 2, tag, sizeof tag, &tag_len), "a model file cut short (format)");
    free(one);
    free(two);
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3save(void) {
    p3save_protocol();
    /* NULL model bytes: refused in words */
    int64_t length = 0;
    REFUSED(mojolearn_model_load(NULL, 4, MOJOLEARN_DEVICE_DEFAULT, &length, &length), "NULL model bytes");
}

#endif

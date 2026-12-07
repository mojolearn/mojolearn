/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3lm3.h: the Hugging Face model family LM_CAUSAL (72) through the C library (lane LM3, 2026-12-07),
 * included by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part "p3lm3".
 *
 * THE CASES (expectations from the Python source and the safetensors layout, never from our output):
 *   - SafetensorsFile over a light file this part writes (8-byte little-endian header length, the JSON header, 24 data
 *     bytes): a F32 [2] (1.0, -2.0), b F16 [2] (0x3C00, 0xC000: 1.0, -2.0 widened exactly), c BF16 [1, 2] (1.0, 0.5),
 *     d I64 [1] (7). names() in the header's order, read() of each form, contains(), info() as a TensorInfo state and
 *     its attributes (bindings/mojolearn/models/safetensors.py; bindings/causal_checkpoint_door.mojo).
 *   - Checkpoint.open over the directory holding that file as model.safetensors (the door's single-file branch).
 *   - HFConfig from a config's JSON text: to_dict(), get() of a field and of a missing one (its default), model_type;
 *     HFConfig.from_json over a config.json this part writes.
 *   - TensorInfo made by name: its attributes.
 *   - Refusals in the door's words: a missing file, an unknown tensor; the c_pending classes in their schema words.
 *
 * Every method is mojolearn_member_call_named with op MOJOLEARN_OP_TRANSFORM and flags = query + 1, X-less, its values
 * by name (C59: the member reads them as finals in the method's order), "data" outputs in the RESULT, an "int" output
 * in dst 0 (int64, rank 0), a "state" output in dst 0 (two int64 words: family, handle).
 */
#ifndef MOJOLEARN_SMOKE_P3LM3_H
#define MOJOLEARN_SMOKE_P3LM3_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>

/* one X-less method call of the family with up to two TEXT values; dst0 (an int64 pair or one int64) or NULL */
static int64_t p3lm3_call(int64_t family, int64_t state, int64_t query, int64_t nk, const char *k0, const char *v0,
                          const char *k1, const char *v1, int64_t *dst0, int64_t dst0_words, int64_t *result) {
    const char *keys[2] = {k0, k1};
    int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
    double numbers[2] = {0.0, 0.0};
    const char *texts[2] = {v0, v1};
    void *dsts[1] = {dst0};
    int64_t dst_ranks[1] = {dst0_words > 1 ? 1 : 0};
    int64_t extent[1] = {dst0_words};
    const int64_t *dst_shapes[1] = {extent};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_I64};
    int64_t n_dst = dst0 ? 1 : 0;
    *result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                       0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, nk,
                                       nk ? keys : NULL, nk ? kinds : NULL, nk ? numbers : NULL, NULL,
                                       nk ? texts : NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL,
                                       n_dst, n_dst ? dsts : NULL, n_dst ? dst_ranks : NULL,
                                       n_dst ? dst_shapes : NULL, n_dst ? dst_dtypes : NULL, query + 1, NULL, result);
}

/* a state by name from up to six named values (texts, integers, or an INTEGERS shape) */
static int64_t p3lm3_new(const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
                         const int64_t *integers, const char *const *texts, const double *const *tuples,
                         int64_t *family, int64_t *state) {
    double numbers[8] = {0};
    for (int64_t i = 0; i < n && i < 8; i++) numbers[i] = integers ? (double)integers[i] : 0.0;
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(name, n, n ? keys : NULL, n ? kinds : NULL, n ? numbers : NULL, integers,
                                         texts, tuples, family, state);
}

/* the light safetensors file of the module note, at `path` */
static int p3lm3_write_safetensors(const char *path) {
    static const char header[] =
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
        "\"b\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[8,12]},"
        "\"c\":{\"dtype\":\"BF16\",\"shape\":[1,2],\"data_offsets\":[12,16]},"
        "\"d\":{\"dtype\":\"I64\",\"shape\":[1],\"data_offsets\":[16,24]},"
        "\"__metadata__\":{\"format\":\"pt\"}}";
    static const unsigned char data[24] = {0, 0, 128, 63, 0, 0, 0, 192, 0, 60, 0, 192, 128, 63, 0, 63,
                                           7, 0, 0, 0, 0, 0, 0, 0};
    uint64_t n = (uint64_t)(sizeof header - 1);
    unsigned char len[8];
    for (int i = 0; i < 8; i++) len[i] = (unsigned char)((n >> (8 * i)) & 255);
    FILE *f = fopen(path, "wb");
    if (!f) return 1;
    int bad = fwrite(len, 1, 8, f) != 8 || fwrite(header, 1, (size_t)n, f) != n || fwrite(data, 1, 24, f) != 24;
    return fclose(f) != 0 || bad;
}

static int p3lm3_write_text(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (!f) return 1;
    size_t n = strlen(text);
    int bad = fwrite(text, 1, n, f) != n;
    return fclose(f) != 0 || bad;
}

/* the RESULT field `name` as float32 values into got[0 .. cap); its element count, -1 when refused */
static int64_t p3lm3_f32(int64_t result, const char *name, float *got, int64_t cap) {
    int64_t rows = -1, cols = -1, dtype = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return -1;
    int64_t count = rows * (cols > 0 ? cols : 1);
    if (count < 0 || count > cap) return -1;
    if (mojolearn_result_get(result, name, got, count * 4, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype) != 0) return -1;
    return count;
}

/* the RESULT field `name`'s bytes (a U8 JSON text or a TEXT list) into buf, NUL-terminated; its byte count */
static int64_t p3lm3_bytes(int64_t result, const char *name, char *buf, int64_t cap) {
    int64_t rows = -1, cols = -1, dtype = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return -1;
    int64_t bytes = dtype == MOJOLEARN_DTYPE_TEXT ? cols : rows * (cols > 0 ? cols : 1);
    if (bytes < 0 || bytes >= cap) return -1;
    if (bytes > 0 && mojolearn_result_get(result, name, buf, bytes, -1, &rows, &cols, &dtype) != 0) return -1;
    buf[bytes] = 0;
    return bytes;
}

static void smoke_p3lm3(void) {
    char dir[512], file[600], cfg[600], text[4096];
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/mojolearn-capi-lm3-%ld", tmp && *tmp ? tmp : "/tmp", (long)getpid());
    mkdir(dir, 0700);
    snprintf(file, sizeof file, "%s/model.safetensors", dir);
    snprintf(cfg, sizeof cfg, "%s/config.json", dir);
    CHECK(p3lm3_write_safetensors(file) == 0, "p3lm3: cannot write %s", file);
    CHECK(p3lm3_write_text(cfg, "{\"model_type\": \"llama\", \"hidden_size\": 8}") == 0, "p3lm3: cannot write %s", cfg);

    int64_t family = -1, state = 0, result = 0;
    float got[16];

    /* ---- SafetensorsFile */
    {
        const char *keys[1] = {"path"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        const char *texts[1] = {file};
        OK(p3lm3_new("SafetensorsFile", 1, keys, kinds, NULL, texts, NULL, &family, &state));
    }
    if (state) {
        OK(p3lm3_call(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, 0, &result));  /* names() */
        if (result) {
            int64_t n = p3lm3_bytes(result, "names", text, sizeof text);
            /* four NUL-ended names in the header's order: "a\0b\0c\0d\0" */
            CHECK(n == 8 && memcmp(text, "a\0b\0c\0d\0", 8) == 0, "SafetensorsFile.names: %lld bytes", (long long)n);
            OK(mojolearn_result_free(result));
        }
        OK(p3lm3_call(family, state, 3, 1, "name", "b", NULL, NULL, NULL, 0, &result));  /* read('b'): F16 widened */
        if (result) {
            int64_t n = p3lm3_f32(result, "tensor", got, 16);
            CHECK(n == 2 && got[0] == 1.0f && got[1] == -2.0f, "SafetensorsFile.read('b'): %lld values", (long long)n);
            OK(mojolearn_result_free(result));
        }
        OK(p3lm3_call(family, state, 3, 1, "name", "c", NULL, NULL, NULL, 0, &result));  /* read('c'): BF16 widened */
        if (result) {
            int64_t n = p3lm3_f32(result, "tensor", got, 16);
            CHECK(n == 2 && got[0] == 1.0f && got[1] == 0.5f, "SafetensorsFile.read('c'): %lld values", (long long)n);
            OK(mojolearn_result_free(result));
        }
        int64_t found = -1;
        OK(p3lm3_call(family, state, 2, 1, "name", "e", NULL, NULL, &found, 1, &result));  /* 'e' in file */
        CHECK(found == 0, "SafetensorsFile.contains('e') answered %lld", (long long)found);
        REFUSED(p3lm3_call(family, state, 3, 1, "name", "e", NULL, NULL, NULL, 0, &result), "an unknown tensor");
        EXPECT_TEXT("KeyError: safetensors holds no tensor e");
        int64_t made[2] = {-1, 0};
        OK(p3lm3_call(family, state, 1, 1, "name", "c", NULL, NULL, made, 2, &result));  /* info('c') */
        if (made[1]) {
            int64_t size = -1, r = 0, c = 0, d = 0;
            OK(mojolearn_estimator_attribute("TensorInfo", made[1], "size", &size, sizeof size, MOJOLEARN_DTYPE_I64,
                                             &r, &c, &d));
            CHECK(size == 2, "TensorInfo('c').size is %lld", (long long)size);
            OK(mojolearn_member_free(made[0], made[1]));
        }
        OK(mojolearn_member_free(family, state));
    }
    {
        const char *keys[1] = {"path"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        char missing[640];
        snprintf(missing, sizeof missing, "%s/absent.safetensors", dir);
        const char *texts[1] = {missing};
        REFUSED(p3lm3_new("SafetensorsFile", 1, keys, kinds, NULL, texts, NULL, &family, &state), "a missing file");
        EXPECT_TEXT("FileNotFoundError: safetensors file does not exist");
    }

    /* ---- Checkpoint.open over the directory (model.safetensors) */
    {
        const char *keys[1] = {"path"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        const char *texts[1] = {dir};
        OK(p3lm3_new("Checkpoint.open", 1, keys, kinds, NULL, texts, NULL, &family, &state));
        if (state) {
            OK(p3lm3_call(family, state, 3, 1, "name", "a", NULL, NULL, NULL, 0, &result));
            if (result) {
                int64_t n = p3lm3_f32(result, "tensor", got, 16);
                CHECK(n == 2 && got[0] == 1.0f && got[1] == -2.0f, "Checkpoint.read('a'): %lld values", (long long)n);
                OK(mojolearn_result_free(result));
            }
            OK(mojolearn_member_free(family, state));
        }
    }

    /* ---- HFConfig and HFConfig.from_json */
    {
        const char *keys[1] = {"data"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        const char *texts[1] = {"{\"model_type\": \"qwen2\", \"vocab_size\": 32}"};
        OK(p3lm3_new("HFConfig", 1, keys, kinds, NULL, texts, NULL, &family, &state));
        if (state) {
            OK(p3lm3_call(family, state, 0, 1, "key", "vocab_size", NULL, NULL, NULL, 0, &result));  /* get */
            if (result) {
                int64_t n = p3lm3_bytes(result, "value", text, sizeof text);
                CHECK(n == 2 && strcmp(text, "32") == 0, "HFConfig.get('vocab_size'): '%s'", text);
                OK(mojolearn_result_free(result));
            }
            OK(p3lm3_call(family, state, 0, 2, "key", "absent", "default", "x", NULL, 0, &result));  /* its default */
            if (result) {
                int64_t n = p3lm3_bytes(result, "value", text, sizeof text);
                CHECK(n == 3 && strcmp(text, "\"x\"") == 0, "HFConfig.get('absent', 'x'): '%s'", text);
                OK(mojolearn_result_free(result));
            }
            REFUSED(p3lm3_call(family, state, 1, 1, "key", "absent", NULL, NULL, NULL, 0, &result), "a missing key");
            EXPECT_TEXT("KeyError: 'absent'");
            char mt[64] = {0};
            int64_t r = 0, c = 0, d = 0;
            OK(mojolearn_estimator_attribute("HFConfig", state, "model_type", mt, sizeof mt - 1, -1, &r, &c, &d));
            CHECK(strncmp(mt, "qwen2", 5) == 0, "HFConfig.model_type is '%s'", mt);
            OK(mojolearn_member_free(family, state));
        }
    }
    {
        const char *keys[1] = {"path"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        const char *texts[1] = {dir};
        OK(p3lm3_new("HFConfig.from_json", 1, keys, kinds, NULL, texts, NULL, &family, &state));
        if (state) {
            char mt[64] = {0};
            int64_t r = 0, c = 0, d = 0;
            OK(mojolearn_estimator_attribute("HFConfig", state, "model_type", mt, sizeof mt - 1, -1, &r, &c, &d));
            CHECK(strncmp(mt, "llama", 5) == 0, "HFConfig.from_json(dir).model_type is '%s'", mt);
            OK(mojolearn_member_free(family, state));
        }
    }

    /* ---- TensorInfo by name */
    {
        const char *keys[6] = {"name", "dtype", "shape", "begin", "end", "file"};
        int64_t kinds[6] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT,
                            MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_NONE};
        int64_t integers[6] = {0, 0, 2, 0, 8, 0};
        double shape[2] = {2.0, 1.0};
        const double *tuples[6] = {NULL, NULL, shape, NULL, NULL, NULL};
        const char *texts[6] = {"w", "F32", NULL, NULL, NULL, NULL};
        OK(p3lm3_new("TensorInfo", 6, keys, kinds, integers, texts, tuples, &family, &state));
        if (state) {
            int64_t nbytes = -1, r = 0, c = 0, d = 0;
            OK(mojolearn_estimator_attribute("TensorInfo", state, "nbytes", &nbytes, sizeof nbytes,
                                             MOJOLEARN_DTYPE_I64, &r, &c, &d));
            CHECK(nbytes == 8, "TensorInfo.nbytes is %lld", (long long)nbytes);
            OK(mojolearn_member_free(family, state));
        }
    }

    /* ---- the c_pending classes refuse by name before anything is read */
    {
        const char *keys[1] = {"path"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        const char *texts[1] = {dir};
        REFUSED(p3lm3_new("CausalLM.load", 1, keys, kinds, NULL, texts, NULL, &family, &state), "CausalLM is c_pending");
    }

    remove(file);
    remove(cfg);
    rmdir(dir);
}

#endif

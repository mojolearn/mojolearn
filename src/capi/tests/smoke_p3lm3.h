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
 *   - (lane lm3b) a TINY CausalLM this part writes (a llama config.json: hidden 8, 2 heads, 1 layer, vocabulary 260,
 *     and a model.safetensors of integer-arithmetic weights): CausalLM.load with numeric_profile None (the transformer
 *     default fixed15_v1: generate keeps the prompt, ids in the vocabulary, its digest_ differs from the fp32_v1
 *     model's) and with 'fp32_v1'; its attributes; generate keeps the
 *     prompt and answers ids in the vocabulary; the greedy first new id is the argmax of forward's last logits row
 *     (ties: the lowest id; the generate docstring); a stream read in pieces of 2 gives the same ids as generate (the
 *     stream docstring: read size does not change ids); info() says done; step on an allocated state after a forward
 *     of the prompt equals forward of the prompt plus that token at its last row (the decode-equals-forward property
 *     of the class docstring); digest_ is 64 hex digits and equal for a second load of the same files; state_dict
 *     names the plan's checkpoint names.
 *   - (lane lm3b) models.Tokenizer.from_pretrained over a tokenizer.json this part writes (the 256 byte-level
 *     spellings, the merge "h e", an added token, an NFC normalizer): encode("he") is [256]; decode([256]) is "he";
 *     encode of 'e' + U+0301 is the two byte ids of U+00E9 (NFC composed); n_vocab 258; generate_text through it.
 *   - (lane lm3b) ModelPlan from named fields: checkpoint_names() in the plan's order.
 *
 * Every method is mojolearn_member_call_named with op MOJOLEARN_OP_PREDICT and flags = query + 1 (C59: the member
 * reads its values as finals in the method's order), arrays in the C54 block, "data" outputs in the RESULT, an "int"
 * output in dst 0 (int64, rank 0), a "state" output in dst 0 (two int64 words: family, handle).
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
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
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

/* (lane lm3b) a general method call: n named values, n_arrays borrowed arrays, data outputs in the RESULT, a "state"
   output's (family, handle) into made[0..1] (NULL: the method makes none) */
static int64_t p3lm3_callv(int64_t family, int64_t state, int64_t query, int64_t n, const char *const *keys,
                           const int64_t *kinds, const int64_t *integers, const char *const *texts,
                           int64_t n_arrays, const void *const *arrays, const int64_t *ranks,
                           const int64_t *const *shapes, const int64_t *dtypes, int64_t *made, int64_t *result) {
    double numbers[16] = {0};
    for (int64_t i = 0; i < n && i < 16; i++) numbers[i] = integers ? (double)integers[i] : 0.0;
    void *dsts[1] = {made};
    int64_t dst_ranks[1] = {1};
    int64_t extent[1] = {2};
    const int64_t *dst_shapes[1] = {extent};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_I64};
    int64_t n_dst = made ? 1 : 0;
    *result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, n, n ? keys : NULL,
                                       n ? kinds : NULL, n ? numbers : NULL, n ? integers : NULL, n ? texts : NULL,
                                       NULL, NULL, n_arrays, NULL, n_arrays ? arrays : NULL, n_arrays ? ranks : NULL,
                                       n_arrays ? shapes : NULL, n_arrays ? dtypes : NULL, n_dst,
                                       n_dst ? dsts : NULL, n_dst ? dst_ranks : NULL, n_dst ? dst_shapes : NULL,
                                       n_dst ? dst_dtypes : NULL, query + 1, NULL, result);
}

/* the RESULT field `name` as int32 values into got[0 .. cap); its element count, -1 when refused */
static int64_t p3lm3_i32(int64_t result, const char *name, int32_t *got, int64_t cap) {
    int64_t rows = -1, cols = -1, dtype = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return -1;
    int64_t count = rows * (cols > 0 ? cols : 1);
    if (count < 0 || count > cap) return -1;
    if (mojolearn_result_get(result, name, got, count * 4, MOJOLEARN_DTYPE_I32, &rows, &cols, &dtype) != 0) return -1;
    return count;
}

/* the RESULT field `name` as int64 values */
static int64_t p3lm3_i64(int64_t result, const char *name, int64_t *got, int64_t cap) {
    int64_t rows = -1, cols = -1, dtype = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return -1;
    int64_t count = rows * (cols > 0 ? cols : 1);
    if (count < 0 || count > cap) return -1;
    if (mojolearn_result_get(result, name, got, count * 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype) != 0) return -1;
    return count;
}

/* ---- the tiny model (lane lm3b): a llama checkpoint of integer-arithmetic weights (exact in float32) */
#define P3LM3_VOCAB 260
#define P3LM3_D 8
#define P3LM3_FF 16
#define P3LM3_TENSORS 12

static const char *const p3lm3_names[P3LM3_TENSORS] = {
    "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight",
    "model.layers.0.input_layernorm.weight", "model.layers.0.post_attention_layernorm.weight",
    "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight", "model.layers.0.mlp.down_proj.weight"};
static const int64_t p3lm3_rows[P3LM3_TENSORS] = {P3LM3_VOCAB, 0, P3LM3_VOCAB, 0, 0, P3LM3_D, P3LM3_D, P3LM3_D,
                                                  P3LM3_D, P3LM3_FF, P3LM3_FF, P3LM3_D};
static const int64_t p3lm3_cols[P3LM3_TENSORS] = {P3LM3_D, P3LM3_D, P3LM3_D, P3LM3_D, P3LM3_D, P3LM3_D, P3LM3_D,
                                                  P3LM3_D, P3LM3_D, P3LM3_D, P3LM3_D, P3LM3_FF};

/* weight value k of tensor t: a norm weight is 1, every other a multiple of 1/16 in [-6/16, 6/16] */
static float p3lm3_weight(int64_t t, int64_t k) {
    if (p3lm3_rows[t] == 0) return 1.0f;
    return (float)((k * 7 + t * 3) % 13 - 6) / 16.0f;
}

static int p3lm3_write_model(const char *dir) {
    char path[700], header[4096];
    int64_t at = 0, len = 0;
    len += snprintf(header + len, sizeof header - (size_t)len, "{");
    for (int64_t t = 0; t < P3LM3_TENSORS; t++) {
        int64_t count = (p3lm3_rows[t] ? p3lm3_rows[t] : 1) * p3lm3_cols[t];
        if (p3lm3_rows[t])
            len += snprintf(header + len, sizeof header - (size_t)len,
                            "%s\"%s\":{\"dtype\":\"F32\",\"shape\":[%lld,%lld],\"data_offsets\":[%lld,%lld]}",
                            t ? "," : "", p3lm3_names[t], (long long)p3lm3_rows[t], (long long)p3lm3_cols[t],
                            (long long)at, (long long)(at + 4 * count));
        else
            len += snprintf(header + len, sizeof header - (size_t)len,
                            "%s\"%s\":{\"dtype\":\"F32\",\"shape\":[%lld],\"data_offsets\":[%lld,%lld]}",
                            t ? "," : "", p3lm3_names[t], (long long)p3lm3_cols[t], (long long)at,
                            (long long)(at + 4 * count));
        at += 4 * count;
    }
    len += snprintf(header + len, sizeof header - (size_t)len, "}");
    snprintf(path, sizeof path, "%s/model.safetensors", dir);
    FILE *f = fopen(path, "wb");
    if (!f) return 1;
    unsigned char lenbytes[8];
    for (int i = 0; i < 8; i++) lenbytes[i] = (unsigned char)(((uint64_t)len >> (8 * i)) & 255);
    int bad = fwrite(lenbytes, 1, 8, f) != 8 || fwrite(header, 1, (size_t)len, f) != (size_t)len;
    for (int64_t t = 0; t < P3LM3_TENSORS && !bad; t++) {
        int64_t count = (p3lm3_rows[t] ? p3lm3_rows[t] : 1) * p3lm3_cols[t];
        for (int64_t k = 0; k < count && !bad; k++) {
            float w = p3lm3_weight(t, k);
            bad = fwrite(&w, 4, 1, f) != 1;
        }
    }
    if (fclose(f) != 0 || bad) return 1;
    snprintf(path, sizeof path, "%s/config.json", dir);
    return p3lm3_write_text(path,
        "{\"model_type\": \"llama\", \"hidden_size\": 8, \"num_attention_heads\": 2, \"num_key_value_heads\": 2, "
        "\"intermediate_size\": 16, \"num_hidden_layers\": 1, \"vocab_size\": 260, \"rms_norm_eps\": 1e-06, "
        "\"max_position_embeddings\": 64, \"tie_word_embeddings\": false}");
}

/* GPT-2's byte-to-unicode spelling of byte b (the byte-level BPE spelling every tokenizer.json uses) */
static int p3lm3_spelling(int b) {
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) return b;
    int n = 0;
    for (int c = 0; c < b; c++)
        if (!((c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174 && c <= 255))) n++;
    return 256 + n;
}

static int64_t p3lm3_utf8(int cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) { out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 63)); return 2; }
    out[0] = (char)(0xE0 | (cp >> 12)); out[1] = (char)(0x80 | ((cp >> 6) & 63)); out[2] = (char)(0x80 | (cp & 63));
    return 3;
}

/* a byte-level BPE tokenizer.json: the 256 single bytes (id = byte), the merge "h e" (id 256), an added token
   "<|end|>" (id 257), an NFC normalizer, the ByteLevel cut and decoder */
static int p3lm3_write_tokenizer(const char *dir) {
    static char json[16384];
    int64_t len = 0;
    len += snprintf(json + len, sizeof json - (size_t)len,
                    "{\"normalizer\": {\"type\": \"NFC\"}, \"pre_tokenizer\": {\"type\": \"ByteLevel\", "
                    "\"use_regex\": true}, \"decoder\": {\"type\": \"ByteLevel\"}, \"post_processor\": null, "
                    "\"added_tokens\": [{\"id\": 257, \"content\": \"<|end|>\"}], "
                    "\"model\": {\"type\": \"BPE\", \"merges\": [\"h e\"], \"vocab\": {");
    for (int b = 0; b < 256; b++) {
        char s[4];
        int64_t n = p3lm3_utf8(p3lm3_spelling(b), s);
        len += snprintf(json + len, sizeof json - (size_t)len, "%s\"", b ? ", " : "");
        if (s[0] == '"' || s[0] == '\\') json[len++] = '\\';
        memcpy(json + len, s, (size_t)n);
        len += n;
        len += snprintf(json + len, sizeof json - (size_t)len, "\": %d", b);
    }
    len += snprintf(json + len, sizeof json - (size_t)len, ", \"he\": 256, \"<|end|>\": 257}}}");
    char path[700];
    snprintf(path, sizeof path, "%s/tokenizer.json", dir);
    json[len] = 0;
    return p3lm3_write_text(path, json);
}

static void smoke_p3lm3_causal(const char *dir) {
    int64_t family = -1, model = 0, result = 0;
    char text[4096];
    CHECK(p3lm3_write_model(dir) == 0, "p3lm3: cannot write the tiny model in %s", dir);
    CHECK(p3lm3_write_tokenizer(dir) == 0, "p3lm3: cannot write tokenizer.json in %s", dir);

    /* CausalLM.load with numeric_profile None: the transformer default fixed15_v1 (int15 layers and head); it
       generates ids in the vocabulary that keep the prompt, and its digest_ (which covers the profile and the int15
       planes) differs from the fp32_v1 model's below */
    char digest15[80] = {0};
    {
        const char *keys[1] = {"path"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        const char *texts[1] = {dir};
        int64_t model15 = 0, fam15 = -1;
        OK(p3lm3_new("CausalLM.load", 1, keys, kinds, NULL, texts, NULL, &fam15, &model15));
        if (model15) {
            int32_t p15[3] = {1, 2, 3};
            int64_t s15[2] = {1, 3};
            const void *a15[1] = {p15};
            int64_t r15[1] = {2};
            const int64_t *sh15[1] = {s15};
            int64_t d15[1] = {MOJOLEARN_DTYPE_I32};
            const char *gk[1] = {"max_new_tokens"};
            int64_t gkinds[1] = {MOJOLEARN_VALUE_INT};
            int64_t gint[1] = {3};
            int32_t g15[8] = {0};
            OK(p3lm3_callv(fam15, model15, 4, 1, gk, gkinds, gint, NULL, 1, a15, r15, sh15, d15, NULL, &result));
            if (result) {
                int64_t n = p3lm3_i32(result, "ids", g15, 8);
                CHECK(n == 6 && g15[0] == 1 && g15[1] == 2 && g15[2] == 3, "CausalLM (fixed15_v1).generate: %lld ids",
                      (long long)n);
                for (int k = 3; k < 6 && n == 6; k++)
                    CHECK(g15[k] >= 0 && g15[k] < P3LM3_VOCAB, "CausalLM (fixed15_v1).generate: id %d", g15[k]);
                OK(mojolearn_result_free(result));
            }
            int64_t r = 0, c = 0, d = 0;
            OK(mojolearn_estimator_attribute("CausalLM", model15, "digest_", digest15, sizeof digest15 - 1, -1, &r, &c,
                                             &d));
            OK(mojolearn_member_free(fam15, model15));
        }
    }
    {
        const char *keys[2] = {"path", "numeric_profile"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
        const char *texts[2] = {dir, "fp32_v1"};
        OK(p3lm3_new("CausalLM.load", 2, keys, kinds, NULL, texts, NULL, &family, &model));
    }
    if (!model) return;
    {
        int64_t v = -1, r = 0, c = 0, d = 0;
        OK(mojolearn_estimator_attribute("CausalLM", model, "vocab_size", &v, sizeof v, MOJOLEARN_DTYPE_I64, &r, &c, &d));
        CHECK(v == P3LM3_VOCAB, "CausalLM.vocab_size is %lld", (long long)v);
        char digest[80] = {0};
        OK(mojolearn_estimator_attribute("CausalLM", model, "digest_", digest, sizeof digest - 1, -1, &r, &c, &d));
        CHECK(strlen(digest) == 64, "CausalLM.digest_ is '%s'", digest);
        CHECK(strlen(digest15) == 64 && strcmp(digest, digest15) != 0,
              "CausalLM.digest_ of fixed15_v1 and fp32_v1 loads: '%s' / '%s'", digest15, digest);
    }
    int32_t prompt[3] = {1, 2, 3};
    int64_t prompt_shape[2] = {1, 3};
    const void *arrays[1] = {prompt};
    int64_t ranks[1] = {2};
    const int64_t *shapes[1] = {prompt_shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_I32};

    /* forward(prompt): (1, 3, V) logits; the greedy pick is the argmax of the last row, lowest id on a tie */
    static float logits[3 * P3LM3_VOCAB];
    int first_pick = -1;
    OK(p3lm3_callv(family, model, 0, 0, NULL, NULL, NULL, NULL, 1, arrays, ranks, shapes, dtypes, NULL, &result));
    if (result) {
        int64_t n = p3lm3_f32(result, "logits", logits, 3 * P3LM3_VOCAB);
        CHECK(n == 3 * P3LM3_VOCAB, "CausalLM.forward: %lld logits", (long long)n);
        first_pick = 0;
        for (int k = 1; k < P3LM3_VOCAB; k++)
            if (logits[2 * P3LM3_VOCAB + k] > logits[2 * P3LM3_VOCAB + first_pick]) first_pick = k;
        OK(mojolearn_result_free(result));
    }
    /* generate(prompt, 4): the prompt kept, ids in the vocabulary, the first new id the argmax above */
    int32_t generated[16] = {0};
    {
        const char *keys[1] = {"max_new_tokens"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        int64_t integers[1] = {4};
        OK(p3lm3_callv(family, model, 4, 1, keys, kinds, integers, NULL, 1, arrays, ranks, shapes, dtypes, NULL,
                       &result));
        if (result) {
            int64_t n = p3lm3_i32(result, "ids", generated, 16);
            CHECK(n == 7, "CausalLM.generate: %lld ids, want 7", (long long)n);
            CHECK(generated[0] == 1 && generated[1] == 2 && generated[2] == 3, "CausalLM.generate: the prompt changed");
            for (int k = 3; k < 7; k++)
                CHECK(generated[k] >= 0 && generated[k] < P3LM3_VOCAB, "CausalLM.generate: id %d", generated[k]);
            CHECK(generated[3] == first_pick, "CausalLM.generate: first new id %d, forward's argmax %d", generated[3],
                  first_pick);
            OK(mojolearn_result_free(result));
        }
    }
    /* stream(prompt, 4): two reads of 2 give the same ids as generate; info() says done */
    {
        const char *keys[1] = {"max_new_tokens"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        int64_t integers[1] = {4};
        int64_t made[2] = {-1, 0};
        OK(p3lm3_callv(family, model, 5, 1, keys, kinds, integers, NULL, 1, arrays, ranks, shapes, dtypes, made,
                       &result));
        if (made[1]) {
            int32_t piece[4];
            for (int r = 0; r < 2; r++) {
                const char *rk[1] = {"max_tokens"};
                int64_t rkinds[1] = {MOJOLEARN_VALUE_INT};
                int64_t rint[1] = {2};
                OK(p3lm3_callv(made[0], made[1], 0, 1, rk, rkinds, rint, NULL, 0, NULL, NULL, NULL, NULL, NULL,
                               &result));
                if (result) {
                    int64_t n = p3lm3_i32(result, "ids", piece, 4);
                    CHECK(n == 2 && piece[0] == generated[3 + 2 * r] && piece[1] == generated[4 + 2 * r],
                          "GenerationStream.read(2) #%d differs from generate", r);
                    OK(mojolearn_result_free(result));
                }
            }
            OK(p3lm3_callv(made[0], made[1], 1, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, &result));
            if (result) {
                p3lm3_bytes(result, "value", text, sizeof text);
                CHECK(strstr(text, "\"done\": true") != NULL || strstr(text, "\"done\":true") != NULL,
                      "GenerationStream.info: %s", text);
                OK(mojolearn_result_free(result));
            }
            OK(mojolearn_member_free(made[0], made[1]));
        }
    }
    /* allocate_state + forward(prompt, state) + step(next, state) is forward(prompt + next) at its last row */
    {
        const char *keys[2] = {"batch_size", "max_tokens"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        int64_t integers[2] = {1, 8};
        int64_t made[2] = {-1, 0};
        OK(p3lm3_callv(family, model, 2, 2, keys, kinds, integers, NULL, 0, NULL, NULL, NULL, NULL, made, &result));
        if (made[1]) {
            const char *sk[1] = {"state"};
            int64_t skinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
            int64_t sint[1] = {made[1]};
            OK(p3lm3_callv(family, model, 0, 1, sk, skinds, sint, NULL, 1, arrays, ranks, shapes, dtypes, NULL,
                           &result));
            if (result) OK(mojolearn_result_free(result));
            int32_t next[1] = {generated[3]};
            int64_t next_shape[1] = {1};
            const void *narrays[1] = {next};
            int64_t nranks[1] = {1};
            const int64_t *nshapes[1] = {next_shape};
            static float stepped[P3LM3_VOCAB];
            OK(p3lm3_callv(family, model, 1, 1, sk, skinds, sint, NULL, 1, narrays, nranks, nshapes, dtypes, NULL,
                           &result));
            int64_t got = -1;
            if (result) {
                got = p3lm3_f32(result, "logits", stepped, P3LM3_VOCAB);
                OK(mojolearn_result_free(result));
            }
            int32_t longer[4] = {1, 2, 3, generated[3]};
            int64_t longer_shape[2] = {1, 4};
            const void *larrays[1] = {longer};
            const int64_t *lshapes[1] = {longer_shape};
            static float whole[4 * P3LM3_VOCAB];
            OK(p3lm3_callv(family, model, 0, 0, NULL, NULL, NULL, NULL, 1, larrays, ranks, lshapes, dtypes, NULL,
                           &result));
            if (result && got == P3LM3_VOCAB) {
                p3lm3_f32(result, "logits", whole, 4 * P3LM3_VOCAB);
                float worst = 0.0f;
                for (int k = 0; k < P3LM3_VOCAB; k++) {
                    float e = stepped[k] - whole[3 * P3LM3_VOCAB + k];
                    if (e < 0) e = -e;
                    if (e > worst) worst = e;
                }
                CHECK(worst < 1e-4f, "CausalLM.step after forward differs from forward at the last row by %g",
                      (double)worst);
            }
            if (result) OK(mojolearn_result_free(result));
            int64_t positions = -1, r = 0, c = 0, d = 0;
            OK(mojolearn_estimator_attribute("CausalLMState", made[1], "positions", &positions, sizeof positions,
                                             MOJOLEARN_DTYPE_I64, &r, &c, &d));
            CHECK(positions == 4, "CausalLMState.positions is %lld, want 4", (long long)positions);
            OK(mojolearn_member_free(made[0], made[1]));
        }
    }
    /* state_dict(): the plan's checkpoint names */
    OK(p3lm3_callv(family, model, 9, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, &result));
    if (result) {
        int64_t n = p3lm3_bytes(result, "names", text, sizeof text);
        CHECK(n > 0 && strcmp(text, "model.embed_tokens.weight") == 0, "CausalLM.state_dict: first name '%s'", text);
        OK(mojolearn_result_free(result));
    }

    /* models.Tokenizer.from_pretrained: the merge, the NFC composition, decode, generate_text through it */
    int64_t tfam = -1, tok = 0;
    {
        const char *keys[1] = {"path"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        const char *texts[1] = {dir};
        OK(p3lm3_new("Tokenizer.from_pretrained", 1, keys, kinds, NULL, texts, NULL, &tfam, &tok));
    }
    if (tok) {
        int64_t ids[8] = {0};
        const char *keys[1] = {"text"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        const char *he[1] = {"he"};
        OK(p3lm3_callv(tfam, tok, 0, 1, keys, kinds, NULL, he, 0, NULL, NULL, NULL, NULL, NULL, &result));
        if (result) {
            int64_t n = p3lm3_i64(result, "ids", ids, 8);
            CHECK(n == 1 && ids[0] == 256, "Tokenizer.encode('he'): %lld ids, first %lld", (long long)n,
                  (long long)ids[0]);
            OK(mojolearn_result_free(result));
        }
        const char *decomposed[1] = {"e\xcc\x81"};  /* 'e' + U+0301: NFC composes it to U+00E9 (C3 A9) */
        OK(p3lm3_callv(tfam, tok, 0, 1, keys, kinds, NULL, decomposed, 0, NULL, NULL, NULL, NULL, NULL, &result));
        if (result) {
            int64_t n = p3lm3_i64(result, "ids", ids, 8);
            CHECK(n == 2 && ids[0] == 0xC3 && ids[1] == 0xA9, "Tokenizer.encode('e\\u0301'): %lld ids (NFC)",
                  (long long)n);
            OK(mojolearn_result_free(result));
        }
        int64_t he_id[1] = {256};
        int64_t id_shape[1] = {1};
        const void *iarrays[1] = {he_id};
        int64_t iranks[1] = {1};
        const int64_t *ishapes[1] = {id_shape};
        int64_t idtypes[1] = {MOJOLEARN_DTYPE_I64};
        OK(p3lm3_callv(tfam, tok, 2, 0, NULL, NULL, NULL, NULL, 1, iarrays, iranks, ishapes, idtypes, NULL, &result));
        if (result) {
            p3lm3_bytes(result, "text", text, sizeof text);
            CHECK(strcmp(text, "he") == 0, "Tokenizer.decode([256]) is '%s'", text);
            OK(mojolearn_result_free(result));
        }
        int64_t nv = -1, r = 0, c = 0, d = 0;
        OK(mojolearn_estimator_attribute("Tokenizer", tok, "n_vocab", &nv, sizeof nv, MOJOLEARN_DTYPE_I64, &r, &c, &d));
        CHECK(nv == 258, "Tokenizer.n_vocab is %lld", (long long)nv);
        /* generate_text("he", 2, tokenizer=tok): a text answer through the model and the tokenizer */
        const char *gk[3] = {"text", "max_new_tokens", "tokenizer"};
        int64_t gkinds[3] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_ESTIMATOR};
        int64_t gint[3] = {0, 2, tok};
        const char *gtexts[3] = {"he", NULL, NULL};
        OK(p3lm3_callv(family, model, 6, 3, gk, gkinds, gint, gtexts, 0, NULL, NULL, NULL, NULL, NULL, &result));
        if (result) OK(mojolearn_result_free(result));
        OK(mojolearn_member_free(tfam, tok));
    }

    /* ModelPlan from named fields: checkpoint_names() in the plan's order */
    {
        const char *keys[4] = {"kind", "n_layers", "embed_name", "layer_map"};
        int64_t kinds[4] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
        int64_t integers[4] = {0, 2, 0, 0};
        const char *texts[4] = {"transformer", NULL, "e", "[[\"w\", \"l.{i}.w\", null]]"};
        int64_t pfam = -1, plan = 0;
        OK(p3lm3_new("ModelPlan", 4, keys, kinds, integers, texts, NULL, &pfam, &plan));
        if (plan) {
            OK(p3lm3_callv(pfam, plan, 1, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, &result));
            if (result) {
                int64_t n = p3lm3_bytes(result, "names", text, sizeof text);
                CHECK(n == 14 && memcmp(text, "e\0l.0.w\0l.1.w\0", 14) == 0, "ModelPlan.checkpoint_names: %lld bytes",
                      (long long)n);
                OK(mojolearn_result_free(result));
            }
            OK(mojolearn_member_free(pfam, plan));
        }
    }
    OK(mojolearn_member_free(family, model));
    char path[700];
    snprintf(path, sizeof path, "%s/tokenizer.json", dir);
    remove(path);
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

    /* ---- (lane lm3b) the tiny CausalLM, models.Tokenizer and ModelPlan: the model files overwrite model.safetensors
       and config.json of the cases above, which are done with them */
    smoke_p3lm3_causal(dir);

    remove(file);
    remove(cfg);
    rmdir(dir);
}

#endif

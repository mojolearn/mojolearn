/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3lm3c.h: lane lm3c's part "p3lm3c" of the C smoke (2026-12-07), included by capi_smoke.c AFTER
 * smoke_p3lm3.h (it reuses that part's helpers and its tiny llama model: hidden 8, 2 heads, 1 layer, vocabulary 260).
 *
 * THE CASES (expectations from the Python source, never from our output):
 *   - THE CHECKPOINT IN THE PYTHON FORM: GenerationStream.state_dict() answers one RESULT field per key of the
 *     Python dict (schema 'mojolearn.generation.v2', sampling_policy, a 64-digit checksum, layers.0.k_cache ...); those
 *     fields given
 *     back to CausalLM.resume_generation as a named array block resume the stream: its next read equals the
 *     uninterrupted generate's ids (bindings/mojolearn/models/causal_lm.py: a checkpoint resumes the same stream).
 *     A moved count is refused: 'generation: checkpoint checksum differs'.
 *   - THE HOLD RULE: a stream outlives its freed model (C_LIBRARY_NN_SURFACE.md 3.3): free the model, then the
 *     stream's read still answers generate's ids.
 *   - CausalLMState FROM NAMED ARRAYS: zero caches and a zero count make the fresh state: forward(prompt, state)
 *     equals forward(prompt) (Python: the layers ARE the state).
 *   - CausalLM.blocks(0): an NN_BLOCK state (family 65).
 *   - THE ROUTES (lane causal-routes): two states' forwards on the kept resident set agree exactly; a sampled stream
 *     read in pieces answers the sampled generate (the resident read on a GPU column); CausalLM with devices
 *     (placed) forwards as CausalLM (resident on a GPU column) to 1e-3 (the placement computes the plain model).
 *   - numeric_profile as a per-part dict: the model's numeric_profile attribute is the canonical form, overrides equal
 *     to the preset's dropped ({'preset': 'fixed15_v1', 'lm_head': 'fp32_v1'}).
 */
#ifndef MOJOLEARN_SMOKE_P3LM3C_H
#define MOJOLEARN_SMOKE_P3LM3C_H

#include <math.h>

/* a method call with NAMED arrays (array_keys given) and no values */
static int64_t p3lm3c_named(int64_t family, int64_t state, int64_t query, int64_t n, const char *const *keys,
                            const int64_t *kinds, const int64_t *integers, int64_t n_arrays,
                            const char *const *array_keys, const void *const *arrays, const int64_t *ranks,
                            const int64_t *const *shapes, const int64_t *dtypes, int64_t *made, int64_t *result) {
    double numbers[8] = {0};
    for (int64_t i = 0; i < n && i < 8; i++) numbers[i] = integers ? (double)integers[i] : 0.0;
    void *dsts[1] = {made};
    int64_t dst_ranks[1] = {1};
    int64_t extent[1] = {2};
    const int64_t *dst_shapes[1] = {extent};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_I64};
    int64_t n_dst = made ? 1 : 0;
    *result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, n, n ? keys : NULL,
                                       n ? kinds : NULL, n ? numbers : NULL, n ? integers : NULL, NULL, NULL, NULL,
                                       n_arrays, array_keys, arrays, ranks, shapes, dtypes, n_dst,
                                       n_dst ? dsts : NULL, n_dst ? dst_ranks : NULL, n_dst ? dst_shapes : NULL,
                                       n_dst ? dst_dtypes : NULL, query + 1, NULL, result);
}

#define P3LM3C_FIELDS 17
static const char *const p3lm3c_keys[P3LM3C_FIELDS] = {
    "schema", "sampling_policy", "model", "maximum", "produced", "positions", "prompt", "current", "lengths",
    "finished", "text", "pending_bytes", "options", "layers.0.k_cache", "layers.0.v_cache", "layers.0.cached_tokens",
    "checksum"};
/* each key's rank in the Python form (0 a scalar, 2 the (B, L) ids, 1 the rest) */
static const int64_t p3lm3c_ranks[P3LM3C_FIELDS] = {1, 1, 1, 0, 0, 0, 2, 2, 1, 1, 0, 1, 1, 1, 1, 0, 1};

static void smoke_p3lm3c(void) {
    char dir[] = "/tmp/mojolearn_p3lm3c_XXXXXX";
    if (!mkdtemp(dir)) {
        CHECK(0, "p3lm3c: cannot make a temporary directory");
        return;
    }
    CHECK(p3lm3_write_model(dir) == 0, "p3lm3c: cannot write the tiny model in %s", dir);
    int64_t family = -1, model = 0, result = 0;
    {
        const char *keys[2] = {"path", "numeric_profile"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
        const char *texts[2] = {dir, "fp32_v1"};
        OK(p3lm3_new("CausalLM.load", 2, keys, kinds, NULL, texts, NULL, &family, &model));
    }
    if (!model) return;
    int32_t prompt[3] = {1, 2, 3};
    int64_t prompt_shape[2] = {1, 3};
    const void *arrays[1] = {prompt};
    int64_t ranks[1] = {2};
    const int64_t *shapes[1] = {prompt_shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_I32};
    const char *mk[1] = {"max_new_tokens"};
    int64_t mkinds[1] = {MOJOLEARN_VALUE_INT};
    int64_t mint[1] = {4};
    int32_t generated[16] = {0};
    OK(p3lm3_callv(family, model, 4, 1, mk, mkinds, mint, NULL, 1, arrays, ranks, shapes, dtypes, NULL, &result));
    if (result) {
        CHECK(p3lm3_i32(result, "ids", generated, 16) == 7, "p3lm3c: generate");
        OK(mojolearn_result_free(result));
    }
    const char *rk[1] = {"max_tokens"};
    int64_t rkinds[1] = {MOJOLEARN_VALUE_INT};
    int64_t rint[1] = {2};

    /* the checkpoint in the Python form, resumed */
    {
        int64_t made[2] = {-1, 0};
        OK(p3lm3_callv(family, model, 5, 1, mk, mkinds, mint, NULL, 1, arrays, ranks, shapes, dtypes, made, &result));
        if (made[1]) {
            OK(p3lm3_callv(made[0], made[1], 0, 1, rk, rkinds, rint, NULL, 0, NULL, NULL, NULL, NULL, NULL, &result));
            if (result) OK(mojolearn_result_free(result));
            OK(p3lm3_callv(made[0], made[1], 2, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, &result));
            static unsigned char store[P3LM3C_FIELDS][4096];
            const void *fa[P3LM3C_FIELDS];
            int64_t fr[P3LM3C_FIELDS], fd[P3LM3C_FIELDS], fext[P3LM3C_FIELDS][2];
            const int64_t *fs[P3LM3C_FIELDS];
            int ok = result != 0;
            for (int i = 0; ok && i < P3LM3C_FIELDS; i++) {
                int64_t rows = -1, cols = -1, dtype = -1;
                if (mojolearn_result_get(result, p3lm3c_keys[i], NULL, 0, -1, &rows, &cols, &dtype) != 0) {
                    CHECK(0, "GenerationStream.state_dict: no key %s", p3lm3c_keys[i]);
                    ok = 0;
                    break;
                }
                int64_t count = rows * (cols > 0 ? cols : 1);
                int64_t width = dtype == MOJOLEARN_DTYPE_I64 ? 8 : (dtype == MOJOLEARN_DTYPE_U8 ? 1 : 4);
                if (count * width > 4096 ||
                    mojolearn_result_get(result, p3lm3c_keys[i], store[i], count * width, -1, &rows, &cols, &dtype) != 0) {
                    CHECK(0, "GenerationStream.state_dict: key %s unreadable", p3lm3c_keys[i]);
                    ok = 0;
                    break;
                }
                fa[i] = store[i];
                fr[i] = p3lm3c_ranks[i];
                fd[i] = dtype;
                fext[i][0] = rows;
                fext[i][1] = cols > 0 ? cols : 1;
                if (fr[i] == 1) fext[i][0] = count;
                fs[i] = fext[i];
            }
            if (ok) {
                CHECK(memcmp(store[0], "mojolearn.generation.v2", 23) == 0, "state_dict: schema");
                CHECK(memcmp(store[1], "mojolearn.sampling.fp32-tiled.v1", 32) == 0, "state_dict: sampling_policy");
                if (result) OK(mojolearn_result_free(result));
                const char *tk[1] = {"tokenizer"};
                int64_t tkinds[1] = {MOJOLEARN_VALUE_NONE};
                int64_t tint[1] = {0};
                int64_t resumed[2] = {-1, 0};
                OK(p3lm3c_named(family, model, 8, 1, tk, tkinds, tint, P3LM3C_FIELDS, p3lm3c_keys, fa, fr, fs, fd,
                                resumed, &result));
                if (resumed[1]) {
                    int32_t piece[4];
                    OK(p3lm3_callv(resumed[0], resumed[1], 0, 1, rk, rkinds, rint, NULL, 0, NULL, NULL, NULL, NULL,
                                   NULL, &result));
                    if (result) {
                        int64_t n = p3lm3_i32(result, "value", piece, 4);
                        CHECK(n == 2 && piece[0] == generated[5] && piece[1] == generated[6],
                              "resume_generation (the Python form): the next read differs from generate");
                        OK(mojolearn_result_free(result));
                    }
                    OK(mojolearn_member_free(resumed[0], resumed[1]));
                }
                /* a moved count: the checksum refuses it */
                int64_t *maximum = (int64_t *)store[3];
                *maximum += 1;
                int64_t refused[2] = {-1, 0};
                REFUSED(p3lm3c_named(family, model, 8, 1, tk, tkinds, tint, P3LM3C_FIELDS, p3lm3c_keys, fa, fr, fs,
                                     fd, refused, &result), "a moved checkpoint count");
                EXPECT_TEXT("ValueError: generation: checkpoint checksum differs");
            }
            OK(mojolearn_member_free(made[0], made[1]));
        }
    }

    /* CausalLMState from named arrays: zero caches = the fresh state */
    {
        const char *keys[3] = {"batch_size", "max_tokens", "owner"};
        int64_t kinds[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_ESTIMATOR};
        int64_t integers[3] = {1, 8, model};
        int64_t sfam = -1, state = 0;
        double numbers[3] = {1.0, 8.0, 0.0};
        OK(mojolearn_estimator_new_with_handles("CausalLMState", 3, keys, kinds, numbers, integers, NULL, NULL, NULL,
                                                &sfam, &state));
        if (state) {
            static float zeros[64];
            int64_t zero_count[1] = {0};
            const char *lk[3] = {"0.k_cache", "0.v_cache", "0.cached_tokens"};
            const void *la[3] = {zeros, zeros, zero_count};
            int64_t lr[3] = {1, 1, 0};
            int64_t ext[1] = {64};
            const int64_t *ls[3] = {ext, ext, ext};
            int64_t ld[3] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_I64};
            OK(p3lm3c_named(sfam, state, 0, 0, NULL, NULL, NULL, 3, lk, la, lr, ls, ld, NULL, &result));
            if (result) OK(mojolearn_result_free(result));
            static float a[3 * P3LM3_VOCAB], b[3 * P3LM3_VOCAB];
            const char *sk[1] = {"state"};
            int64_t skinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
            int64_t sint[1] = {state};
            OK(p3lm3_callv(family, model, 0, 1, sk, skinds, sint, NULL, 1, arrays, ranks, shapes, dtypes, NULL,
                           &result));
            int64_t na = -1, nb = -2;
            if (result) {
                na = p3lm3_f32(result, "logits", a, 3 * P3LM3_VOCAB);
                OK(mojolearn_result_free(result));
            }
            OK(p3lm3_callv(family, model, 0, 0, NULL, NULL, NULL, NULL, 1, arrays, ranks, shapes, dtypes, NULL, &result));
            if (result) {
                nb = p3lm3_f32(result, "logits", b, 3 * P3LM3_VOCAB);
                OK(mojolearn_result_free(result));
            }
            CHECK(na == nb && na == 3 * P3LM3_VOCAB && memcmp(a, b, sizeof a) == 0,
                  "CausalLMState from zero arrays: forward differs from a fresh forward");
            OK(mojolearn_member_free(sfam, state));
        }
    }

    /* CausalLM.blocks(0): an NN_BLOCK state */
    {
        const char *bk[1] = {"index"};
        int64_t bkinds[1] = {MOJOLEARN_VALUE_INT};
        int64_t bint[1] = {0};
        int64_t made[2] = {-1, 0};
        OK(p3lm3_callv(family, model, 16, 1, bk, bkinds, bint, NULL, 0, NULL, NULL, NULL, NULL, made, &result));
        CHECK(made[0] == 65 && made[1] != 0, "CausalLM.blocks(0): family %lld", (long long)made[0]);
        if (made[1]) OK(mojolearn_member_free(made[0], made[1]));
    }

    /* THE ROUTES (lane causal-routes): the core model's forward routes, each once on a GPU column (the CPU column runs
       the local walk for every case, with the same expectations):
       - two states of one shape: the second forward runs on the set the first kept (the resident route's DECODE_LOAD;
         on the local route the state's own kept plan) and answers the first's logits exactly;
       - a sampled stream (do_sample=True, seed 7: the decode program on a GPU column, the host loop on the CPU column,
         the one FP32 policy on both) read 2 + 2 answers the sampled generate's ids;
       - CausalLM.load(dir, devices=[0]) (was the retired layer-placed causal LM class.load(dir, layer_devices=[0]), lane w540-p4; the placed
         route: the layer walk) forwards the prompt as
         CausalLM.load(dir) does (the resident route on a GPU column; the local walk on the CPU column), to 1e-3 */
    {
        static float r1[3 * P3LM3_VOCAB], r2[3 * P3LM3_VOCAB];
        const char *ak[2] = {"batch_size", "max_tokens"};
        int64_t akinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        int64_t aint[2] = {1, 8};
        int64_t s1[2] = {-1, 0}, s2[2] = {-1, 0};
        OK(p3lm3_callv(family, model, 2, 2, ak, akinds, aint, NULL, 0, NULL, NULL, NULL, NULL, s1, &result));
        if (result) OK(mojolearn_result_free(result));
        OK(p3lm3_callv(family, model, 2, 2, ak, akinds, aint, NULL, 0, NULL, NULL, NULL, NULL, s2, &result));
        if (result) OK(mojolearn_result_free(result));
        if (s1[1] && s2[1]) {
            const char *sk[1] = {"state"};
            int64_t skinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
            int64_t sint1[1] = {s1[1]};
            int64_t sint2[1] = {s2[1]};
            int64_t n1 = -1, n2 = -2;
            OK(p3lm3_callv(family, model, 0, 1, sk, skinds, sint1, NULL, 1, arrays, ranks, shapes, dtypes, NULL,
                           &result));
            if (result) {
                n1 = p3lm3_f32(result, "logits", r1, 3 * P3LM3_VOCAB);
                OK(mojolearn_result_free(result));
            }
            OK(p3lm3_callv(family, model, 0, 1, sk, skinds, sint2, NULL, 1, arrays, ranks, shapes, dtypes, NULL,
                           &result));
            if (result) {
                n2 = p3lm3_f32(result, "logits", r2, 3 * P3LM3_VOCAB);
                OK(mojolearn_result_free(result));
            }
            CHECK(n1 == 3 * P3LM3_VOCAB && n1 == n2 && memcmp(r1, r2, sizeof r1) == 0,
                  "routes: a second state's forward on the kept set differs from the first's");
        }
        if (s1[1]) OK(mojolearn_member_free(s1[0], s1[1]));
        if (s2[1]) OK(mojolearn_member_free(s2[0], s2[1]));

        const char *gk[3] = {"max_new_tokens", "do_sample", "seed"};
        int64_t gkinds[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT};
        int64_t gint[3] = {4, 1, 7};
        int32_t sampled[16] = {0};
        int64_t ns = -1;
        OK(p3lm3_callv(family, model, 4, 3, gk, gkinds, gint, NULL, 1, arrays, ranks, shapes, dtypes, NULL, &result));
        if (result) {
            ns = p3lm3_i32(result, "ids", sampled, 16);
            OK(mojolearn_result_free(result));
        }
        CHECK(ns == 7, "routes: sampled generate answered %lld ids", (long long)ns);
        int64_t made[2] = {-1, 0};
        OK(p3lm3_callv(family, model, 5, 3, gk, gkinds, gint, NULL, 1, arrays, ranks, shapes, dtypes, made, &result));
        if (made[1] && ns == 7) {
            int32_t piece[4];
            for (int r = 0; r < 2; r++) {
                OK(p3lm3_callv(made[0], made[1], 0, 1, rk, rkinds, rint, NULL, 0, NULL, NULL, NULL, NULL, NULL,
                               &result));
                if (result) {
                    int64_t n = p3lm3_i32(result, "value", piece, 4);
                    CHECK(n == 2 && piece[0] == sampled[3 + 2 * r] && piece[1] == sampled[4 + 2 * r],
                          "routes: sampled read(2) #%d differs from the sampled generate", r);
                    OK(mojolearn_result_free(result));
                }
            }
        }
        if (made[1]) OK(mojolearn_member_free(made[0], made[1]));

        static float plain[3 * P3LM3_VOCAB], placed[3 * P3LM3_VOCAB];
        int64_t np_ = -1, nq = -2;
        {
            const char *keys[1] = {"path"};
            int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
            const char *texts[1] = {dir};
            int64_t fam = -1, m1 = 0;
            OK(p3lm3_new("CausalLM.load", 1, keys, kinds, NULL, texts, NULL, &fam, &m1));
            if (m1) {
                OK(p3lm3_callv(fam, m1, 0, 0, NULL, NULL, NULL, NULL, 1, arrays, ranks, shapes, dtypes, NULL, &result));
                if (result) {
                    np_ = p3lm3_f32(result, "logits", plain, 3 * P3LM3_VOCAB);
                    OK(mojolearn_result_free(result));
                }
                OK(mojolearn_member_free(fam, m1));
            }
        }
        {
            const double owners[1] = {0.0};
            const char *keys[2] = {"path", "devices"};
            int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_NUMBERS};
            double numbers[2] = {0.0, 0.0};
            int64_t integers[2] = {0, 1};
            const char *texts[2] = {dir, NULL};
            const double *tuples[2] = {NULL, owners};
            int64_t fam = -1, m2 = 0;
            OK(mojolearn_estimator_new_with_handles("CausalLM.load", 2, keys, kinds, numbers, integers, texts,
                                                    tuples, NULL, &fam, &m2));
            if (m2) {
                OK(p3lm3_callv(fam, m2, 0, 0, NULL, NULL, NULL, NULL, 1, arrays, ranks, shapes, dtypes, NULL, &result));
                if (result) {
                    nq = p3lm3_f32(result, "logits", placed, 3 * P3LM3_VOCAB);
                    OK(mojolearn_result_free(result));
                }
                OK(mojolearn_member_free(fam, m2));
            }
        }
        float worst = 0.0f;
        for (int k = 0; k < 3 * P3LM3_VOCAB && np_ == nq; k++) {
            float e = plain[k] - placed[k];
            if (e < 0) e = -e;
            if (e > worst) worst = e;
        }
        CHECK(np_ == 3 * P3LM3_VOCAB && np_ == nq && worst < 1e-3f,
              "routes: CausalLM(devices)'s forward (placed) differs from CausalLM's (resident / local) by %g",
              (double)worst);
    }

    /* the hold rule: the stream outlives its freed model */
    {
        int64_t made[2] = {-1, 0};
        OK(p3lm3_callv(family, model, 5, 1, mk, mkinds, mint, NULL, 1, arrays, ranks, shapes, dtypes, made, &result));
        OK(mojolearn_member_free(family, model));
        model = 0;
        if (made[1]) {
            int32_t piece[4];
            OK(p3lm3_callv(made[0], made[1], 0, 1, rk, rkinds, rint, NULL, 0, NULL, NULL, NULL, NULL, NULL, &result));
            if (result) {
                CHECK(p3lm3_i32(result, "value", piece, 4) == 2 && piece[0] == generated[3] && piece[1] == generated[4],
                      "a stream of a freed model: its read differs from generate");
                OK(mojolearn_result_free(result));
            }
            OK(mojolearn_member_free(made[0], made[1]));
        }
    }

    /* numeric_profile as a per-part dict: the canonical form */
    {
        const char *keys[2] = {"path", "numeric_profile"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_DICT};
        const char *texts[2] = {dir, "preset\x1f" "lm_head\x1e" "fixed15_v1\x1f" "fp32_v1"};
        int64_t integers[2] = {0, 2};
        double values[2] = {NAN, NAN};
        const double *tuples[2] = {NULL, values};
        int64_t f2 = -1, m2 = 0;
        OK(p3lm3_new("CausalLM.load", 2, keys, kinds, integers, texts, tuples, &f2, &m2));
        if (m2) {
            char profile[256] = {0};
            int64_t r = 0, c = 0, d = 0;
            OK(mojolearn_estimator_attribute("CausalLM", m2, "numeric_profile", profile, sizeof profile - 1, -1, &r, &c,
                                             &d));
            CHECK(strcmp(profile, "{'preset': 'fixed15_v1', 'lm_head': 'fp32_v1'}") == 0,
                  "CausalLM.numeric_profile (dict): '%s'", profile);
            OK(mojolearn_member_free(f2, m2));
        }
    }
}

#endif

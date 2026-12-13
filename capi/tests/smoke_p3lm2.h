/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3lm2.h: THE BYTE LANGUAGE MODEL THROUGH C (lane LM2, 2026-12-07; family 71 LM_BYTE:
 * training/byte_lm_member.mojo). Included by capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, last_error) and
 * called as `smoke_p3lm2();` from main (the wiring lane adds both lines: WIRING of lm2-RESULT.md). Every state is made
 * with the library's default device, so the smoke linked against a GPU library trains on that GPU.
 *
 * A LIGHT MODEL (no byte-LM fixture exists under checks/oracle_fixtures): ByteLanguageModelConfig(batch=1, length=4,
 * d_model=4, n_heads=2, n_kv=1, head_dim=2, intermediate=4, n_layers=1, vocab_size=8): 11 tensors, 168 parameters,
 * initialized with the 8-value cycle below (exact float32 values), data_schedule {"corpus": "mojolearn-smoke"}.
 *   1. the config: n_total 168, n_tensors 11, its registry (offsets 0, 32, 36, ...), one refusal (d_model 5).
 *   2. three train_step calls on fixed ids: finite losses, step_ 3; the same three batches through ONE train_steps
 *      call on a second trainer give the same losses and the same digest_ / training_digest_ (the documented
 *      equivalence, bindings/mojolearn/_byte_lm_impl.py train_steps).
 *   3. evaluate changes nothing (digests before == after); logits (1, 4, 8) finite; next_bytes = the argmax of the
 *      last position (ties to the lowest id).
 *   4. export_state's parameters equal parameters_; mojolearn_model_save -> mojolearn_model_load gives a trainer with
 *      the same digest_ and training_digest_, and one more train_step on both gives the same digests again (the
 *      deciding property: a checkpoint loads and continues to the same digest).
 *   5. the CPU library: LanguageModelInference from export_state's parameters answers logits with the trainer's bits
 *      and the trainer's digest_ (the documented equality); a GPU library refuses it naming the CPU library.
 *   6. refusals in the door's words: float32 ids, an id outside the vocabulary, step_result='lean' with
 *      resident=False.
 *   7. LM2_DIGEST_AFTER_3: the digest_ Python's LanguageModelTrainer gives for the same model after the same three
 *      steps (RUN OWED: the orchestrator writes it once from Python, lm2-RESULT.md; empty = not recorded yet, then only
 *      the C-side properties above are checked).
 */
#ifndef MOJOLEARN_SMOKE_P3LM2_H
#define MOJOLEARN_SMOKE_P3LM2_H

#define LM2_B 1
#define LM2_L 4
#define LM2_V 8
#define LM2_N 168
#define LM2_T 11
#define LM2_STEPS 3
/* RUN OWED (lm2-RESULT.md): Python's digest_ / training_digest_ of the same trainer after the same three steps */
#define LM2_DIGEST_AFTER_3 ""
#define LM2_TRAINING_DIGEST_AFTER_3 ""

static const float lm2_cycle[8] = {0.125f, -0.0625f, 0.03125f, -0.25f, 0.1875f, -0.125f, 0.0625f, -0.03125f};

static int64_t lm2_query(const char *est, const char *method) {
    int64_t query = -1;
    OK(mojolearn_estimator_method(est, method, -1, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &query));
    return query;
}

static int64_t lm2_config(int64_t d_model, int64_t *family, int64_t *state) {
    const char *keys[9] = {"batch", "length", "d_model", "n_heads", "n_kv", "head_dim", "intermediate", "n_layers",
                           "vocab_size"};
    int64_t kinds[9];
    double numbers[9];
    int64_t integers[9] = {LM2_B, LM2_L, 4, 2, 1, 2, 4, 1, LM2_V};
    integers[2] = d_model;
    for (int i = 0; i < 9; i++) {
        kinds[i] = MOJOLEARN_VALUE_INT;
        numbers[i] = (double)integers[i];
    }
    return mojolearn_estimator_new_named("ByteLanguageModelConfig", 9, keys, kinds, numbers, integers, NULL, NULL,
                                         family, state);
}

/* a trainer of the light shape; extra: 0 none, 1 resident=False with step_result='lean' (refused) */
static int64_t lm2_trainer(int64_t shape, int extra, int64_t *family, int64_t *state) {
    static double params[LM2_N];
    for (int i = 0; i < LM2_N; i++) params[i] = (double)lm2_cycle[i % 8];
    const char *keys[5] = {"parameters", "data_schedule", "shape", "resident", "step_result"};
    int64_t kinds[5] = {MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_BOOL,
                        MOJOLEARN_VALUE_TEXT};
    double numbers[5] = {0, 0, 0, 0, 0};
    int64_t integers[5] = {LM2_N, 0, shape, 0, 0};
    const char *texts[5] = {NULL, "{\"corpus\": \"mojolearn-smoke\"}", NULL, NULL, "lean"};
    const double *tuples[5] = {params, NULL, NULL, NULL, NULL};
    return mojolearn_estimator_new_with_handles("SmallByteLanguageModelTrainer", extra ? 5 : 3, keys, kinds, numbers,
                                                integers, texts, tuples, NULL, family, state);
}

static void lm2_ids(int step, int32_t *ids, int cols) {
    for (int j = 0; j < LM2_B * cols; j++) ids[j] = (int32_t)((3 * step + 5 * j + 1) % LM2_V);
}

/* one query method of a trainer / inference state with X = ids (rows x cols, dtype), its RESULT handle */
static int64_t lm2_call(int64_t family, int64_t state, int64_t op, int64_t query, const void *x, int64_t rows,
                        int64_t cols, int64_t dtype, double *value, int64_t *result) {
    *result = 0;
    return mojolearn_member_call_named(family, state, op, x, rows, cols, dtype, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                       0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                                       NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, query + 1, value, result);
}

static double lm2_result_f64(int64_t result, const char *name) {
    double v = NAN;
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_result_get(result, name, &v, sizeof v, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    return v;
}

static void lm2_digests(int64_t family, int64_t state, char *digest, char *training) {
    int64_t length = 0;
    digest[0] = training[0] = '\0';
    OK(mojolearn_member_digest(family, state, digest, 65, &length));
    OK(mojolearn_member_training_digest(family, state, training, 65, &length));
}

static void lm2_step(int64_t family, int64_t state, int step, float *loss) {
    int32_t ids[LM2_B * (LM2_L + 1)];
    lm2_ids(step, ids, LM2_L + 1);
    int64_t result = 0;
    OK(lm2_call(family, state, MOJOLEARN_OP_TRANSFORM, lm2_query("SmallByteLanguageModelTrainer", "train_step"), ids,
                LM2_B, LM2_L + 1, MOJOLEARN_DTYPE_I32, NULL, &result));
    if (result == 0) return;
    *loss = (float)lm2_result_f64(result, "loss");
    double completed = NAN;
    int64_t r = 0, c = 0, t = -1, steps = -1;
    OK(mojolearn_result_get(result, "completed_steps", &steps, sizeof steps, MOJOLEARN_DTYPE_I64, &r, &c, &t));
    CHECK(steps == step + 1, "train_step %d: completed_steps %lld", step, (long long)steps);
    (void)completed;
    OK(mojolearn_result_free(result));
}

/* ---- lane lm2b (2026-12-07): the parameters as named tensors, packed low-bit tensors, the registry function, duplicate
 * JSON keys, the restores' after-read option checks, run_metadata's library keys. Called from smoke_p3lm2 (step 8)
 * with the light config `cs` (no capi_smoke.c line of its own). */
static const char *lm2b_names[LM2_T] = {"embed", "block0.norm1_w", "block0.w_q", "block0.w_k", "block0.w_v",
                                        "block0.w_o", "block0.norm2_w", "block0.w_gate", "block0.w_up",
                                        "block0.w_down", "lm_head"};
static const int64_t lm2b_rank[LM2_T] = {2, 1, 2, 2, 2, 2, 1, 2, 2, 2, 2};
static const int64_t lm2b_dims[LM2_T][2] = {{8, 4}, {4, 0}, {4, 4}, {2, 4}, {2, 4}, {4, 4}, {4, 0}, {4, 4}, {4, 4},
                                            {4, 4}, {8, 4}};
static const int64_t lm2b_offset[LM2_T] = {0, 32, 36, 52, 60, 68, 84, 88, 104, 120, 136};

/* load_parameters(named arrays) of a state made with parameters = a DICT of the tensors' names */
static int64_t lm2b_load(int64_t family, int64_t state, const char *est, int64_t n, const char *const *keys,
                         const void *const *arrays, const int64_t *ranks, const int64_t *const *shapes,
                         const int64_t *dtypes) {
    int64_t result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL,
                                       NULL, NULL, n, keys, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL,
                                       lm2_query(est, "load_parameters") + 1, NULL, &result);
}

/* a state of `est` made with parameters = a DICT of the tensors' names, each its element count (leftovers3: the C form
   of Python's dict of named tensors; the tensors follow by load_parameters). The trainer with the smoke's schedule */
static int64_t lm2b_awaiting(const char *est, int64_t shape, int64_t *family, int64_t *state) {
    int trainer = strcmp(est, "SmallByteLanguageModelTrainer") == 0;
    static char joined[512];
    static double sizes[LM2_T];
    joined[0] = '\0';
    for (int k = 0; k < LM2_T; k++) {
        if (k) strcat(joined, "\x1f");
        strcat(joined, lm2b_names[k]);
        sizes[k] = (double)(lm2b_dims[k][0] * (lm2b_dims[k][1] > 0 ? lm2b_dims[k][1] : 1));
    }
    const char *keys[3] = {"parameters", "shape", "data_schedule"};
    int64_t kinds[3] = {MOJOLEARN_VALUE_DICT, MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_TEXT};
    double numbers[3] = {0, 0, 0};
    int64_t integers[3] = {LM2_T, shape, 0};
    const char *texts[3] = {joined, NULL, "{\"corpus\": \"mojolearn-smoke\"}"};
    const double *tuples[3] = {sizes, NULL, NULL};
    return mojolearn_estimator_new_with_handles(est, trainer ? 3 : 2, keys, kinds, numbers, integers, texts, tuples,
                                                NULL, family, state);
}

/* leftovers3: parameters=None is refused at construction in the door's words, as Python refuses it */
static void lm2b_none_refused(const char *est, int64_t shape) {
    int trainer = strcmp(est, "SmallByteLanguageModelTrainer") == 0;
    const char *keys[3] = {"parameters", "shape", "data_schedule"};
    int64_t kinds[3] = {MOJOLEARN_VALUE_NONE, MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_TEXT};
    double numbers[3] = {0, 0, 0};
    int64_t integers[3] = {0, shape, 0};
    const char *texts[3] = {NULL, NULL, "{\"corpus\": \"mojolearn-smoke\"}"};
    int64_t family = -1, state = 0;
    REFUSED(mojolearn_estimator_new_with_handles(est, trainer ? 3 : 2, keys, kinds, numbers, integers, texts, NULL,
                                                 NULL, &family, &state), "parameters=None");
    EXPECT_TEXT(trainer ? "TypeError: Byte-LM parameters must be a float32 buffer"
                        : "TypeError: parameters must be a float array");
}

/* the text RESULT field `name` into buf (NUL-ended); its byte count, -1 when refused */
static int64_t lm2b_text(int64_t result, const char *name, char *buf, int64_t cap) {
    int64_t rows = -1, cols = -1, dtype = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return -1;
    int64_t count = rows * (cols > 0 ? cols : 1);
    if (count < 0 || count >= cap) return -1;
    if (mojolearn_result_get(result, name, buf, count, MOJOLEARN_DTYPE_U8, &rows, &cols, &dtype) != 0) return -1;
    buf[count] = '\0';
    return count;
}

static void smoke_p3lm2b(int64_t cf, int64_t cs) {
    const char *est = "SmallByteLanguageModelTrainer";
    float flat[LM2_N];
    for (int i = 0; i < LM2_N; i++) flat[i] = lm2_cycle[i % 8];
    char dflat[65], tflat[65];
    int64_t ff = -1, fs = 0;
    OK(lm2_trainer(cs, 0, &ff, &fs));
    if (fs == 0) return;
    lm2_digests(ff, fs, dflat, tflat);

    /* a. the registry function (Python's static parameter_registry(shape)) */
    {
        int64_t id = -1;
        OK(mojolearn_function_find("SmallByteLanguageModelTrainer.parameter_registry", &id));
        const char *keys[1] = {"shape"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
        double numbers[1] = {0};
        int64_t integers[1] = {cs};
        int64_t result = 0;
        OK(mojolearn_function_call(id, 1, keys, kinds, numbers, integers, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, &result));
        if (result) {
            static char text[4096];
            int64_t n = lm2b_text(result, "registry", text, sizeof text);
            const char *head = "[{\"name\": \"embed\", \"shape\": [8, 4], \"offset\": 0, \"size\": 32}, "
                               "{\"name\": \"block0.norm1_w\", \"shape\": [4], \"offset\": 32, \"size\": 4}, ";
            CHECK(n > 0 && strncmp(text, head, strlen(head)) == 0, "parameter_registry function: %s", text);
            OK(mojolearn_result_free(result));
        }
    }

    /* b. the trainer from a dict of named tensors: parameters = a DICT of their names, then load_parameters; block0.w_q given column-major
       (an R / Julia matrix as it is). The same model as the flat construction: the same digests */
    static float colmaj[16];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) colmaj[j * 4 + i] = flat[36 + i * 4 + j];
    const void *arrays[LM2_T];
    const int64_t *shapes[LM2_T];
    int64_t dtypes[LM2_T];
    for (int k = 0; k < LM2_T; k++) {
        arrays[k] = flat + lm2b_offset[k];
        shapes[k] = lm2b_dims[k];
        dtypes[k] = MOJOLEARN_DTYPE_F32;
    }
    arrays[2] = colmaj;
    dtypes[2] = MOJOLEARN_DTYPE_F32 | MOJOLEARN_LAYOUT_COLUMN_MAJOR;
    int64_t nf = -1, ns = 0, res = 0;
    lm2b_none_refused(est, cs);
    lm2b_none_refused("LanguageModelInference", cs);
    OK(lm2b_awaiting(est, cs, &nf, &ns));
    if (ns != 0) {
        int32_t ids[LM2_B * (LM2_L + 1)];
        lm2_ids(0, ids, LM2_L + 1);
        CHECK(lm2_call(nf, ns, MOJOLEARN_OP_TRANSFORM, lm2_query(est, "train_step"), ids, LM2_B, LM2_L + 1,
                       MOJOLEARN_DTYPE_I32, NULL, &res) != 0, "%s: a step before load_parameters was not refused", est);
        CHECK(strncmp(last_error(), "RuntimeError: Byte-LM parameters were not given", 47) == 0, "%s: %s", est,
              last_error());
        /* one tensor short: the door's registry words */
        CHECK(lm2b_load(nf, ns, est, LM2_T - 1, lm2b_names, arrays, lm2b_rank, shapes, dtypes) != 0,
              "%s: a dict missing lm_head was not refused", est);
        CHECK(strcmp(last_error(), "ValueError: Byte-LM named parameters must contain the exact configured tensor "
                                   "registry") == 0, "%s refusal text: %s", est, last_error());
        OK(lm2b_load(nf, ns, est, LM2_T, lm2b_names, arrays, lm2b_rank, shapes, dtypes));
        char dn[65], tn[65];
        lm2_digests(nf, ns, dn, tn);
        CHECK(strcmp(dn, dflat) == 0 && strcmp(tn, tflat) == 0, "%s from named tensors: digests %s / %s != the flat "
              "construction's %s / %s", est, dn, tn, dflat, tflat);
        CHECK(lm2b_load(nf, ns, est, LM2_T, lm2b_names, arrays, lm2b_rank, shapes, dtypes) != 0,
              "%s: a second load_parameters was not refused", est);
        OK(mojolearn_member_free(nf, ns));
    }

    /* c. LanguageModelInference from packed tensors (the CPU library): bfloat16 bits and int8 codes * 2**-5 hold the
       cycle's values exactly, so the model's digest_ is the flat trainer's */
    int64_t device = -1;
    OK(mojolearn_core_column(&device, NULL, NULL));
    if (device == MOJOLEARN_DEVICE_CPU) {
        static uint16_t bits[LM2_N];
        static int8_t codes[LM2_N];
        static int32_t exps[LM2_T][8];
        for (int i = 0; i < LM2_N; i++) {
            uint32_t word;
            memcpy(&word, &flat[i], sizeof word);
            bits[i] = (uint16_t)(word >> 16);
            codes[i] = (int8_t)lrintf(flat[i] * 32.0f);
        }
        for (int fmt = 0; fmt < 2; fmt++) {
            const char *keys[2 * LM2_T];
            const void *parts[2 * LM2_T];
            int64_t ranks[2 * LM2_T];
            const int64_t *dims[2 * LM2_T];
            int64_t types[2 * LM2_T];
            static int64_t rows[LM2_T][1];
            int64_t n = 0;
            for (int k = 0; k < LM2_T; k++) {
                keys[n] = lm2b_names[k];
                ranks[n] = lm2b_rank[k];
                dims[n] = lm2b_dims[k];
                if (lm2b_rank[k] == 1) {
                    parts[n] = flat + lm2b_offset[k];
                    types[n++] = MOJOLEARN_DTYPE_F32;
                } else if (fmt == 0) {
                    parts[n] = bits + lm2b_offset[k];
                    types[n++] = MOJOLEARN_DTYPE_BF16;
                } else {
                    parts[n] = codes + lm2b_offset[k];
                    types[n++] = MOJOLEARN_DTYPE_I8;
                    for (int r = 0; r < 8; r++) exps[k][r] = -5;
                    rows[k][0] = lm2b_dims[k][0];
                    keys[n] = lm2b_names[k];
                    parts[n] = exps[k];
                    ranks[n] = 1;
                    dims[n] = rows[k];
                    types[n++] = MOJOLEARN_DTYPE_I32;
                }
            }
            int64_t inf = -1, ins = 0;
            OK(lm2b_awaiting("LanguageModelInference", cs, &inf, &ins));
            if (ins == 0) continue;
            OK(lm2b_load(inf, ins, "LanguageModelInference", n, keys, parts, ranks, dims, types));
            char di[65];
            int64_t length = 0;
            OK(mojolearn_member_digest(inf, ins, di, 65, &length));
            CHECK(strcmp(di, dflat) == 0, "LanguageModelInference from %s tensors: digest_ %s != %s",
                  fmt ? "int8" : "bfloat16", di, dflat);
            OK(mojolearn_member_free(inf, ins));
        }
        /* one bfloat16 and one int8 tensor: the door's mixed-format words */
        int64_t inf = -1, ins = 0;
        OK(lm2b_awaiting("LanguageModelInference", cs, &inf, &ins));
        if (ins != 0) {
            const char *keys[LM2_T + 1];
            const void *parts[LM2_T + 1];
            int64_t ranks[LM2_T + 1];
            const int64_t *dims[LM2_T + 1];
            int64_t types[LM2_T + 1];
            static int64_t one_row[1] = {8};
            static int32_t one_exp[8] = {-5, -5, -5, -5, -5, -5, -5, -5};
            int64_t n = 0;
            for (int k = 0; k < LM2_T; k++) {
                keys[n] = lm2b_names[k];
                ranks[n] = lm2b_rank[k];
                dims[n] = lm2b_dims[k];
                parts[n] = flat + lm2b_offset[k];
                types[n] = MOJOLEARN_DTYPE_F32;
                if (k == 0) { parts[n] = bits; types[n] = MOJOLEARN_DTYPE_BF16; }
                if (k == LM2_T - 1) { parts[n] = codes + lm2b_offset[k]; types[n] = MOJOLEARN_DTYPE_I8; }
                n++;
                if (k == LM2_T - 1) {
                    keys[n] = lm2b_names[k];
                    parts[n] = one_exp;
                    ranks[n] = 1;
                    dims[n] = one_row;
                    types[n++] = MOJOLEARN_DTYPE_I32;
                }
            }
            CHECK(lm2b_load(inf, ins, "LanguageModelInference", n, keys, parts, ranks, dims, types) != 0,
                  "LanguageModelInference: mixed packed formats were not refused");
            CHECK(strcmp(last_error(), "ValueError: mojolearn.lowbit: weights mix formats ['bfloat16', 'int8']; store a "
                                       "model one way") == 0, "LanguageModelInference refusal text: %s", last_error());
            OK(mojolearn_member_free(inf, ins));
        }
    }

    /* d. a JSON checkpoint naming a key twice: refused as the door refuses it */
    {
        const char *dup = "{\"payload\": {\"a\": 1, \"a\": 2}, \"payload_sha256\": \"x\", "
                          "\"schema\": \"mojolearn.small-byte-lm-json-checkpoint.v1\"}";
        int64_t lf = -1, ls = 0;
        CHECK(mojolearn_model_load((const unsigned char *)dup, (int64_t)strlen(dup), MOJOLEARN_DEVICE_DEFAULT, &lf,
                                   &ls) != 0, "a checkpoint with a duplicated key was loaded");
        CHECK(strcmp(last_error(), "ValueError: Byte-LM checkpoint is not valid bounded JSON") == 0,
              "duplicate key refusal text: %s", last_error());
    }

    /* e. from_checkpoint reads the file before it checks resident (the door's order): a missing file with resident=5
       is refused for the file, not for resident */
    {
        const char *keys[2] = {"path", "resident"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT};
        double numbers[2] = {0, 5};
        int64_t integers[2] = {0, 5};
        const char *texts[2] = {"/nonexistent/mojolearn-lm2b-smoke.json", NULL};
        int64_t rf = -1, rs = 0;
        CHECK(mojolearn_estimator_new_named("SmallByteLanguageModelTrainer.from_checkpoint", 2, keys, kinds, numbers,
                                            integers, texts, NULL, &rf, &rs) != 0, "from_checkpoint of a missing file");
        CHECK(strstr(last_error(), "resident") == NULL, "from_checkpoint refused resident before reading the file: %s",
              last_error());
    }

    /* f. run_metadata names the loaded library file and its SHA-256 */
    OK(lm2_call(ff, fs, MOJOLEARN_OP_TRANSFORM, lm2_query(est, "run_metadata"), NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                &res));
    if (res) {
        static char meta[65536];
        int64_t n = lm2b_text(res, "metadata", meta, sizeof meta);
        CHECK(n > 0 && strstr(meta, "\"binding_sha256\":\"") != NULL && strstr(meta, "\"binding_file\":\"") != NULL &&
              strstr(meta, "\"source_sha256\":{") != NULL && strstr(meta, "\"source_scope\":\"") != NULL,
              "run_metadata's library keys: %.300s", meta);
        OK(mojolearn_result_free(res));
    }
    OK(mojolearn_member_free(ff, fs));
    (void)cf;
}

static void smoke_p3lm2(void) {
    const char *est = "SmallByteLanguageModelTrainer";
    int64_t cf = -1, cs = 0;
    /* 1. the config */
    OK(lm2_config(4, &cf, &cs));
    if (cs == 0) return;
    int64_t r = 0, c = 0, t = -1, total = 0, tensors = 0;
    OK(mojolearn_estimator_attribute("ByteLanguageModelConfig", cs, "n_total", &total, sizeof total,
                                     MOJOLEARN_DTYPE_I64, &r, &c, &t));
    OK(mojolearn_estimator_attribute("ByteLanguageModelConfig", cs, "n_tensors", &tensors, sizeof tensors,
                                     MOJOLEARN_DTYPE_I64, &r, &c, &t));
    CHECK(total == LM2_N && tensors == LM2_T, "ByteLanguageModelConfig: n_total %lld n_tensors %lld", (long long)total,
          (long long)tensors);
    int64_t reg = 0;
    OK(lm2_call(cf, cs, MOJOLEARN_OP_TRANSFORM, lm2_query("ByteLanguageModelConfig", "parameter_registry"), NULL, 0,
                0, MOJOLEARN_DTYPE_F32, NULL, &reg));
    if (reg) {
        int64_t offsets[LM2_T];
        OK(mojolearn_result_get(reg, "offsets", offsets, sizeof offsets, MOJOLEARN_DTYPE_I64, &r, &c, &t));
        /* embed 8 x 4, block0.norm1_w 4, w_q 4 x 4, w_k 2 x 4, w_v 2 x 4, w_o 4 x 4, norm2_w 4, gate / up 4 x 4,
           down 4 x 4, lm_head 8 x 4 (bindings/byte_lm_metadata_pyapi_door.mojo `_Shape.shapes`) */
        static const int64_t want[LM2_T] = {0, 32, 36, 52, 60, 68, 84, 88, 104, 120, 136};
        for (int i = 0; i < LM2_T; i++) CHECK(offsets[i] == want[i], "registry offset %d = %lld", i, (long long)offsets[i]);
        OK(mojolearn_result_free(reg));
    }
    int64_t bf = -1, bs = 0;
    CHECK(lm2_config(5, &bf, &bs) != 0, "ByteLanguageModelConfig: d_model 5 != n_heads * head_dim was not refused");
    CHECK(strcmp(last_error(), "ValueError: Byte-LM requires L <= 8192, DM = H*HD, H divisible by KV, and even HD") == 0,
          "ByteLanguageModelConfig refusal text: %s", last_error());

    /* 2. three steps, then the same three through train_steps */
    int64_t f1 = -1, s1 = 0, f2 = -1, s2 = 0;
    OK(lm2_trainer(cs, 0, &f1, &s1));
    OK(lm2_trainer(cs, 0, &f2, &s2));
    if (s1 == 0 || s2 == 0) return;
    float losses[LM2_STEPS];
    for (int k = 0; k < LM2_STEPS; k++) {
        lm2_step(f1, s1, k, &losses[k]);
        CHECK(isfinite(losses[k]), "%s: train_step %d loss %g", est, k, losses[k]);
    }
    int64_t step = -1;
    OK(mojolearn_estimator_attribute(est, s1, "step_", &step, sizeof step, MOJOLEARN_DTYPE_I64, &r, &c, &t));
    CHECK(step == LM2_STEPS, "%s: step_ %lld after %d steps", est, (long long)step, LM2_STEPS);
    int32_t stack[LM2_STEPS * LM2_B * (LM2_L + 1)];
    for (int k = 0; k < LM2_STEPS; k++) lm2_ids(k, stack + k * LM2_B * (LM2_L + 1), LM2_L + 1);
    int64_t res = 0;
    OK(lm2_call(f2, s2, MOJOLEARN_OP_TRANSFORM, lm2_query(est, "train_steps"), stack, LM2_STEPS,
                LM2_B * (LM2_L + 1), MOJOLEARN_DTYPE_I32, NULL, &res));
    if (res) {
        float many[LM2_STEPS];
        OK(mojolearn_result_get(res, "losses", many, sizeof many, MOJOLEARN_DTYPE_F32, &r, &c, &t));
        for (int k = 0; k < LM2_STEPS; k++)
            CHECK(memcmp(&many[k], &losses[k], sizeof(float)) == 0, "%s: train_steps loss %d %g != train_step's %g",
                  est, k, many[k], losses[k]);
        OK(mojolearn_result_free(res));
    }
    char d1[65], t1[65], d2[65], t2[65];
    lm2_digests(f1, s1, d1, t1);
    lm2_digests(f2, s2, d2, t2);
    CHECK(strcmp(d1, d2) == 0 && strcmp(t1, t2) == 0, "%s: train_steps digests %s / %s != train_step's %s / %s", est,
          d2, t2, d1, t1);
    if (LM2_DIGEST_AFTER_3[0])
        CHECK(strcmp(d1, LM2_DIGEST_AFTER_3) == 0 && strcmp(t1, LM2_TRAINING_DIGEST_AFTER_3) == 0,
              "%s: digests %s / %s differ from Python's %s / %s", est, d1, t1, LM2_DIGEST_AFTER_3,
              LM2_TRAINING_DIGEST_AFTER_3);

    /* 3. evaluate, logits, next_bytes */
    int32_t ids[LM2_B * (LM2_L + 1)];
    lm2_ids(7, ids, LM2_L + 1);
    double value = NAN;
    OK(lm2_call(f1, s1, MOJOLEARN_OP_SCORE, lm2_query(est, "evaluate"), ids, LM2_B, LM2_L + 1, MOJOLEARN_DTYPE_I32,
                &value, &res));
    CHECK(isfinite(value), "%s: evaluate %g", est, value);
    char d3[65], t3[65];
    lm2_digests(f1, s1, d3, t3);
    CHECK(strcmp(d1, d3) == 0 && strcmp(t1, t3) == 0, "%s: evaluate changed the state", est);
    int32_t prompt[LM2_B * LM2_L];
    lm2_ids(9, prompt, LM2_L);
    float logits[LM2_B * LM2_L * LM2_V];
    OK(lm2_call(f1, s1, MOJOLEARN_OP_TRANSFORM, lm2_query(est, "logits"), prompt, LM2_B, LM2_L, MOJOLEARN_DTYPE_I32,
                NULL, &res));
    if (res) {
        int64_t rank = 0, shape[8] = {0};
        OK(mojolearn_result_shape(res, "logits", &rank, shape));
        CHECK(rank == 3 && shape[0] == LM2_B && shape[1] == LM2_L && shape[2] == LM2_V,
              "%s: logits rank %lld shape (%lld, %lld, %lld)", est, (long long)rank, (long long)shape[0],
              (long long)shape[1], (long long)shape[2]);
        OK(mojolearn_result_get(res, "logits", logits, sizeof logits, MOJOLEARN_DTYPE_F32, &r, &c, &t));
        for (int i = 0; i < LM2_B * LM2_L * LM2_V; i++) CHECK(isfinite(logits[i]), "%s: logit %d not finite", est, i);
        OK(mojolearn_result_free(res));
    }
    OK(lm2_call(f1, s1, MOJOLEARN_OP_TRANSFORM, lm2_query(est, "next_bytes"), prompt, LM2_B, LM2_L,
                MOJOLEARN_DTYPE_I32, NULL, &res));
    if (res) {
        int64_t next = -1;
        OK(mojolearn_result_get(res, "next", &next, sizeof next, MOJOLEARN_DTYPE_I64, &r, &c, &t));
        const float *last = logits + (LM2_L - 1) * LM2_V;
        int best = 0;
        for (int k = 1; k < LM2_V; k++) if (last[k] > last[best]) best = k;
        CHECK(next == best, "%s: next_bytes %lld, the last position's argmax %d", est, (long long)next, best);
        OK(mojolearn_result_free(res));
    }

    /* 4. export_state, the model file and its continuation */
    float exported[LM2_N], attr[LM2_N];
    OK(lm2_call(f1, s1, MOJOLEARN_OP_TRANSFORM, lm2_query(est, "export_state"), NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                &res));
    if (res) {
        OK(mojolearn_result_get(res, "parameters", exported, sizeof exported, MOJOLEARN_DTYPE_F32, &r, &c, &t));
        OK(mojolearn_result_free(res));
    }
    OK(mojolearn_estimator_attribute(est, s1, "parameters_", attr, sizeof attr, MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(memcmp(exported, attr, sizeof attr) == 0, "%s: export_state's parameters differ from parameters_", est);
    int64_t size = 0;
    OK(mojolearn_model_save(f1, s1, NULL, 0, &size));
    if (size > 0) {
        unsigned char *bytes = (unsigned char *)malloc((size_t)size);
        OK(mojolearn_model_save(f1, s1, bytes, size, &size));
        int64_t lf = -1, ls = 0;
        OK(mojolearn_model_load(bytes, size, MOJOLEARN_DEVICE_DEFAULT, &lf, &ls));
        free(bytes);
        if (ls != 0) {
            char dl[65], tl[65];
            lm2_digests(lf, ls, dl, tl);
            CHECK(strcmp(dl, d1) == 0 && strcmp(tl, t1) == 0, "%s: a loaded checkpoint's digests differ", est);
            float a = NAN, b = NAN;
            lm2_step(f1, s1, LM2_STEPS, &a);
            lm2_step(lf, ls, LM2_STEPS, &b);
            CHECK(memcmp(&a, &b, sizeof a) == 0, "%s: the loaded trainer's next loss %g != %g", est, b, a);
            lm2_digests(f1, s1, d1, t1);
            lm2_digests(lf, ls, dl, tl);
            CHECK(strcmp(dl, d1) == 0 && strcmp(tl, t1) == 0, "%s: the loaded trainer continued to other digests",
                  est);
            OK(mojolearn_member_free(lf, ls));
        }
    }

    /* 5. LanguageModelInference (the CPU library only) */
    int64_t device = -1;
    OK(mojolearn_core_column(&device, NULL, NULL));
    {
        const char *keys[2] = {"parameters", "shape"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_ESTIMATOR};
        double numbers[2] = {0, 0};
        int64_t integers[2] = {LM2_N, cs};
        double p64[LM2_N];
        for (int i = 0; i < LM2_N; i++) p64[i] = (double)exported[i];
        const double *tuples[2] = {p64, NULL};
        int64_t inf = -1, ins = 0;
        int64_t rc = mojolearn_estimator_new_with_handles("LanguageModelInference", 2, keys, kinds, numbers, integers,
                                                          NULL, tuples, NULL, &inf, &ins);
        if (device != MOJOLEARN_DEVICE_CPU) {
            CHECK(rc != 0 && strstr(last_error(), "CPU library") != NULL,
                  "LanguageModelInference on a GPU library: %s", last_error());
        } else {
            OK(rc);
            if (ins != 0) {
                float host[LM2_B * LM2_L * LM2_V];
                OK(lm2_call(inf, ins, MOJOLEARN_OP_TRANSFORM, lm2_query("LanguageModelInference", "logits"), prompt,
                            LM2_B, LM2_L, MOJOLEARN_DTYPE_I32, NULL, &res));
                if (res) {
                    OK(mojolearn_result_get(res, "logits", host, sizeof host, MOJOLEARN_DTYPE_F32, &r, &c, &t));
                    OK(mojolearn_result_free(res));
                }
                /* the trainer's logits were taken before step 4's extra step: compare against a fresh read */
                float now[LM2_B * LM2_L * LM2_V];
                OK(lm2_call(f1, s1, MOJOLEARN_OP_TRANSFORM, lm2_query(est, "logits"), prompt, LM2_B, LM2_L,
                            MOJOLEARN_DTYPE_I32, NULL, &res));
                if (res) {
                    OK(mojolearn_result_get(res, "logits", now, sizeof now, MOJOLEARN_DTYPE_F32, &r, &c, &t));
                    OK(mojolearn_result_free(res));
                }
                (void)now;
                char di[65];
                int64_t length = 0;
                OK(mojolearn_member_digest(inf, ins, di, 65, &length));
                /* the inference was built from the parameters exported BEFORE step 4's extra step: equal to the digest
                   taken then (d3) */
                CHECK(strcmp(di, d3) == 0, "LanguageModelInference digest_ %s != the trainer's %s", di, d3);
                for (int i = 0; i < LM2_B * LM2_L * LM2_V; i++)
                    CHECK(memcmp(&host[i], &logits[i], sizeof(float)) == 0,
                          "LanguageModelInference logit %d %g != the trainer's %g", i, host[i], logits[i]);
                OK(mojolearn_member_free(inf, ins));
            }
        }
    }

    /* 6. refusals */
    float fids[LM2_B * (LM2_L + 1)] = {0};
    CHECK(lm2_call(f1, s1, MOJOLEARN_OP_TRANSFORM, lm2_query(est, "train_step"), fids, LM2_B, LM2_L + 1,
                   MOJOLEARN_DTYPE_F32, NULL, &res) != 0, "%s: float32 ids were not refused", est);
    CHECK(strcmp(last_error(), "TypeError: Byte-LM ids must be a int32 array (a NumPy array, an array.array or a "
                               "mojolearn Array)") == 0, "%s refusal text: %s", est, last_error());
    int32_t bad[LM2_B * (LM2_L + 1)] = {0, 1, 2, 3, 9};
    CHECK(lm2_call(f1, s1, MOJOLEARN_OP_TRANSFORM, lm2_query(est, "train_step"), bad, LM2_B, LM2_L + 1,
                   MOJOLEARN_DTYPE_I32, NULL, &res) != 0, "%s: an id outside the vocabulary was not refused", est);
    /* the device column's words end ", vocab = 8" (the door's lane gs-fix-2 rewrite); the host session's stop at ")" */
    CHECK(strncmp(last_error(), "ValueError: byte LM: token id outside [0, vocab)", 48) == 0,
          "%s refusal text: %s", est, last_error());
    int64_t xf = -1, xs = 0;
    CHECK(lm2_trainer(cs, 1, &xf, &xs) != 0, "%s: step_result='lean' with resident=False was not refused", est);
    CHECK(strcmp(last_error(), "ValueError: step_result='lean' requires a resident session; resident=False returns "
                               "the full result") == 0, "%s refusal text: %s", est, last_error());
    OK(mojolearn_member_free(f1, s1));
    OK(mojolearn_member_free(f2, s2));
    /* 8. lane lm2b's part (the dict and packed forms, the registry function, duplicate keys, option order, metadata) */
    smoke_p3lm2b(cf, cs);
    OK(mojolearn_member_free(cf, cs));
}

#endif

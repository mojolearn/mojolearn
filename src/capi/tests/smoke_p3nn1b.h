/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3nn1b.h: lane nn1b's Session methods from plain C (2026-12-07). Included by capi_smoke.c AFTER smoke_p3nn1.h
 * (part `p3nn1b`, WIRING W5); uses its helpers (nn1_call, nn1_session, nn1_tensor, nn1_numpy, nn1_f32) and capi_smoke.c's
 * CHECK / OK / REFUSED. Expectations come from the operations' definitions (a load copies the source's values; a
 * transpose swaps the two axes; a loaded program runs to the bits of the one saved), never from this library's output.
 *
 *   load_weights torch    Python's mapping as a NAMED array block: names a TREE of (handle, name, "transpose"), the
 *                         name holding U+001F (lane w712a: it was a separator); the tensor's values become the (3, 2)
 *                         source transposed, exactly (float32 to float32)
 *   load_weights path     a safetensors file this part writes (one F32 (2, 2) tensor "a"): the tensor holds its values
 *   refusals              load_weights: source 'numpy' (the door's words), a name the source lacks, a third item that
 *                         is not 'transpose'
 *
 * The load_weights checks stay here: each names tuple holds a tensor id answered at run time, a value the
 * member case form cannot build. (load_control's if-bundle walk is member case conv_b.p3nn1b_control_case_load_control
 * of capi/tests/member_cases_conv_b.json; lane conv-b, 2026-12-09. nn1b_unary / nn1b_capture stay: smoke_device_array.h
 * uses them.)
 */
#ifndef MOJOLEARN_SMOKE_P3NN1B_H
#define MOJOLEARN_SMOKE_P3NN1B_H

enum {
    NN1B_Q_LOAD_WEIGHTS = 20, NN1B_Q_RELU = 52,
};

/* Session.load_weights(path or None, [(handle, name[, third])], source=): names ONE TREE, a list of one tuple; the named
 * block given when keys != NULL */
static int64_t nn1b_load_weights(int64_t family, int64_t state, const char *path, int64_t handle, const char *name,
                                 const char *third, const char *source, const char *const *keys,
                                 const void *const *arrays, const int64_t *ranks, const int64_t *const *shapes,
                                 const int64_t *dtypes, int64_t n_arrays) {
    int64_t kinds[3] = {path ? MOJOLEARN_VALUE_TEXT : MOJOLEARN_VALUE_NONE, MOJOLEARN_VALUE_TREE,
                        source ? MOJOLEARN_VALUE_TEXT : MOJOLEARN_VALUE_NONE};
    const int64_t nodes = third ? 5 : 4;  /* the list, the tuple, its two or three fields */
    int64_t words[10] = {MOJOLEARN_TREE_LIST | (1 << 8), 0, MOJOLEARN_TREE_TUPLE | ((third ? 3 : 2) << 8), 0,
                         MOJOLEARN_VALUE_INT, handle, MOJOLEARN_VALUE_TEXT, 0, MOJOLEARN_VALUE_TEXT, 0};
    double doubles[5] = {0.0, 0.0, (double)handle, 0.0, 0.0};
    char node_texts[96];
    memset(node_texts, 0, sizeof node_texts);  /* (the first three nodes' empty texts) */
    size_t used = 3 + strlen(name) + 1;
    if (used + (third ? strlen(third) + 1 : 0) > sizeof node_texts) return -1;
    memcpy(node_texts + 3, name, strlen(name));
    if (third) memcpy(node_texts + used, third, strlen(third));
    double numbers[3] = {0.0, 0.0, 0.0};
    int64_t integers[3] = {0, nodes, 0};
    const char *texts[3] = {path, node_texts, source};
    const double *tuples[3] = {NULL, doubles, NULL};
    const int64_t *handles[3] = {NULL, words, NULL};
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 3, NULL, kinds, numbers,
                                       integers, texts, tuples, handles, n_arrays, keys, arrays, ranks, shapes, dtypes, 0,
                                       NULL, NULL, NULL, NULL, NN1B_Q_LOAD_WEIGHTS + 1, NULL, NULL);
}

/* one-tensor op (relu / sigmoid / sum) -> the new id */
static int64_t nn1b_unary(int64_t family, int64_t state, int64_t q, int64_t x) {
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {(double)x};
    int64_t integers[1] = {x};
    int64_t id = 0;
    void *dsts[1] = {&id};
    int64_t dst_ranks[1] = {0};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_I64};
    OK(nn1_call(family, state, q, 1, kinds, numbers, integers, NULL, NULL, 0, NULL, NULL, NULL, NULL, 1, dsts, dst_ranks,
                NULL, dst_dtypes, NULL, NULL));
    return id;
}

/* capture([x], [o]) -> the Program's handle (its family into *pf) */
static int64_t nn1b_capture(int64_t family, int64_t state, int64_t x, int64_t o, int64_t *pf) {
    int64_t kinds[2] = {MOJOLEARN_VALUE_TENSORS, MOJOLEARN_VALUE_TENSORS};
    double numbers[2] = {1.0, 1.0};
    int64_t counts[2] = {1, 1};
    const int64_t *lists[2] = {&x, &o};
    int64_t made[2] = {0, 0};
    void *dsts[1] = {made};
    int64_t dst_ranks[1] = {1};
    int64_t two[1] = {2};
    const int64_t *dst_shapes[1] = {two};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_I64};
    OK(nn1_call(family, state, NN1_Q_CAPTURE, 2, kinds, numbers, counts, NULL, lists, 0, NULL, NULL, NULL, NULL, 1, dsts,
                dst_ranks, dst_shapes, dst_dtypes, NULL, NULL));
    *pf = made[0];
    return made[1];
}

static void nn1b_weights_case(void) {
    int64_t family = 0, state = 0;
    OK(nn1_session(0, &family, &state));
    if (state == 0) return;
    /* the target (2, 3), zeros; the source `weight` (3, 2) loaded transposed */
    static float zeros[6] = {0, 0, 0, 0, 0, 0};
    static const float source[6] = {0.5f, -1.0f, 0.25f, 2.0f, -0.75f, 0.125f};
    int64_t w = nn1_tensor(family, state, zeros, 2, 3, 0);
    static const char weight[] = "fc\x1fweight";
    const char *keys[1] = {weight};
    const void *arrays[1] = {source};
    int64_t ranks[1] = {2};
    int64_t extents[2] = {3, 2};
    const int64_t *shapes[1] = {extents};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    OK(nn1b_load_weights(family, state, NULL, w, weight, "transpose", "torch", keys, arrays, ranks, shapes, dtypes, 1));
    float got[6];
    nn1_numpy(family, state, w, got, 6);
    /* got[r][c] = source[c][r] */
    for (int r = 0; r < 2; r++)
        for (int c = 0; c < 3; c++)
            CHECK(got[r * 3 + c] == source[c * 2 + r], "nn1b load_weights torch transpose [%d][%d]: %g against %g", r, c,
                  (double)got[r * 3 + c], (double)source[c * 2 + r]);
    /* refusals in the door's words */
    REFUSED(nn1b_load_weights(family, state, NULL, w, weight, NULL, "numpy", keys, arrays, ranks, shapes, dtypes, 1),
            "ValueError: source must be 'torch' or 'safetensors'");
    REFUSED(nn1b_load_weights(family, state, NULL, w, "fc.bias", NULL, "torch", keys, arrays, ranks, shapes, dtypes, 1),
            "ValueError: load_weights source has no tensor 'fc.bias'");
    REFUSED(nn1b_load_weights(family, state, NULL, w, weight, "flip", "torch", keys, arrays, ranks, shapes, dtypes, 1),
            "ValueError: the third item of a names entry must be 'transpose'");
    /* a safetensors file: header {"a": F32 (2, 2) at [0, 16)} then the 16 bytes */
    const char *path = "nn1b_smoke_weights.safetensors";
    const char *header = "{\"a\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
    static const float stored[4] = {1.5f, -2.0f, 0.375f, 4.0f};
    FILE *fh = fopen(path, "wb");
    if (fh) {
        uint64_t n = (uint64_t)strlen(header);
        unsigned char len8[8];
        for (int k = 0; k < 8; k++) len8[k] = (unsigned char)((n >> (8 * k)) & 0xff);
        fwrite(len8, 1, 8, fh);
        fwrite(header, 1, (size_t)n, fh);
        fwrite(stored, sizeof(float), 4, fh);
        fclose(fh);
        int64_t t = nn1_tensor(family, state, zeros, 2, 2, 0);
        OK(nn1b_load_weights(family, state, path, t, "a", NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0));
        float loaded[4];
        nn1_numpy(family, state, t, loaded, 4);
        CHECK(memcmp(loaded, stored, sizeof stored) == 0, "nn1b load_weights path: the tensor differs from the file's");
        remove(path);
    }
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3nn1b(void) {
    nn1b_weights_case();
}

#endif

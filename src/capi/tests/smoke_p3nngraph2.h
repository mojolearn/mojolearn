/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3nngraph2.h: DEVICE TENSORS, EMBEDDING'S MODEL FILE AND MoEBlock's WEIGHT CHECK FROM PLAIN C (lane nn-graph2,
 * 2026-12-07). Included by capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK, REFUSED, EXPECT_TEXT) and
 * conformance.h, run from main() as smoke_p3nngraph2() (part "p3nngraph2"). A device tensor through C is a tensor id
 * of an ops.Session state (autograd/session_tensor_io.mojo): every layer call below that takes or answers one names
 * the session (an ESTIMATOR value). Expectations are properties, never numbers this lane computed:
 *
 *   Embedding  forward(ids, device=True, session=S) answers a tensor whose numpy() is BIT FOR BIT the host
 *              forward's y; to_device(dy) then backward(ids, dy_tensor=..., session=S) answers a tensor whose numpy()
 *              is the host backward's dW; the model file (mojolearn_model_save) loads back (mojolearn_model_load)
 *              into a layer whose forward gives the same bytes and whose format is mojolearn-embedding-1.
 *   MoEBlock   forward_tensor(x=to_device(X), session=S) equals the host forward bit for bit, and the routing
 *              weights read after it sum to one per token; set_weights(router=<wrong shape>) is TAKEN (Python's
 *              attribute assignment) and the next forward is refused in `_check`'s words; the right shape back runs.
 *   Conv2d     forward_tensor / backward_tensor of Session tensors equal the host forward / backward bit for bit
 *              (the same entries; on a GPU column with the input and output resident), and grad_weight_ agrees.
 *   (SAGEConv's sub-layer attribute by Python's dotted name lin_l.grad_bias_: part p3nngraph.)
 *
 * Columns: the Embedding and MoEBlock device cases run on a GPU column. On the CPU library they are REFUSED in the
 * words of Python's CPU build (leftovers, audit-nn W1): Embedding forward(device=True), backward of a device dy and
 * to_device "no device I/O entries"; MoEBlock to_device / backward_tensor "no device tensors", forward_tensor "no
 * device forward". Conv2d's tensor calls run on both columns (a CPU session's tensors are host words).
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3NNGRAPH2_H
#define MOJOLEARN_SMOKE_P3NNGRAPH2_H

#include <math.h>
#include <string.h>
#include <stdlib.h>

/* the layers' method queries (sequence/nn_graph_layer_member.mojo, x_cnn/nn_cnn_layer_member.mojo) and the
 * Session's (autograd/autograd_ops_frontend_run.mojo) */
enum {
    NG2_E_FORWARD = 0, NG2_E_BACKWARD = 1, NG2_E_SET_WEIGHTS = 2, NG2_E_TO_DEVICE = 3,
    NG2_M_SET_WEIGHTS = 3, NG2_M_TO_DEVICE = 4, NG2_M_FORWARD_TENSOR = 5,
    NG2_C_FORWARD = 0, NG2_C_BACKWARD = 1, NG2_C_FORWARD_TENSOR = 13, NG2_C_BACKWARD_TENSOR = 14,
    NG2_S_TENSOR = 21, NG2_S_NUMPY = 24,
};

static int64_t ng2_call(int64_t family, int64_t state, int64_t op, int64_t q, int64_t n, const int64_t *kinds,
                        const double *numbers, const int64_t *integers, int64_t n_arrays, const char *const *keys,
                        const void *const *arrays, const int64_t *ranks, const int64_t *const *shapes,
                        const int64_t *dtypes, int64_t n_dst, void *const *dsts, const int64_t *dst_ranks,
                        const int64_t *const *dst_shapes, const int64_t *dst_dtypes) {
    int64_t result = 0;
    return mojolearn_member_call_named(family, state, op, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, n, NULL, kinds, numbers,
                                       integers, NULL, NULL, NULL, n_arrays, keys, arrays, ranks, shapes, dtypes,
                                       n_dst, dsts, dst_ranks, dst_shapes, dst_dtypes, q + 1, NULL, &result);
}

/* an id output at dst `at` (int64) of a call whose other outputs are not asked */
typedef struct {
    void *dsts[2];
    int64_t ranks[2];
    int64_t dtypes[2];
    int64_t id;
} ng2_id_out;

static void ng2_id_at(ng2_id_out *o, int at) {
    o->dsts[0] = NULL;
    o->dsts[1] = NULL;
    o->dsts[at] = &o->id;
    o->ranks[0] = o->ranks[1] = 0;
    o->dtypes[0] = o->dtypes[1] = MOJOLEARN_DTYPE_I64;
    o->id = 0;
}

static int64_t ng2_session(int64_t *family) {
    const char *keys[1] = {"record"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL};
    double numbers[1] = {0.0};
    int64_t integers[1] = {0};
    int64_t state = 0;
    OK(mojolearn_estimator_new_named("Session", 1, keys, kinds, numbers, integers, NULL, NULL, family, &state));
    return state;
}

/* Session.tensor(x) of a float32 array of rank `rank` */
static int64_t ng2_tensor(int64_t sf, int64_t ss, const float *x, int64_t rank, const int64_t *extents) {
    int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL};
    double numbers[1] = {0.0};
    int64_t integers[1] = {0};
    const void *arrays[1] = {x};
    int64_t ranks[1] = {rank};
    const int64_t *shapes[1] = {extents};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    ng2_id_out o;
    ng2_id_at(&o, 0);
    OK(ng2_call(sf, ss, MOJOLEARN_OP_PREDICT, NG2_S_TENSOR, 1, kinds, numbers, integers, 1, NULL, arrays, ranks,
                shapes, dtypes, 1, o.dsts, o.ranks, NULL, o.dtypes));
    return o.id;
}

/* Session.numpy(h) into `count` floats */
static void ng2_numpy(int64_t sf, int64_t ss, int64_t h, float *dst, int64_t count) {
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {(double)h};
    int64_t integers[1] = {h};
    void *dsts[1] = {dst};
    int64_t dst_ranks[1] = {1};
    int64_t extent[1] = {count};
    const int64_t *dst_shapes[1] = {extent};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_F32};
    OK(ng2_call(sf, ss, MOJOLEARN_OP_PREDICT, NG2_S_NUMPY, 1, kinds, numbers, integers, 0, NULL, NULL, NULL, NULL,
                NULL, 1, dsts, dst_ranks, dst_shapes, dst_dtypes));
}

/* <layer>.to_device(a, session=S): the new tensor's id */
static int64_t ng2_to_device(int64_t f, int64_t s, int64_t q, int64_t ss, const float *a, int64_t rank,
                             const int64_t *extents) {
    int64_t kinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    double numbers[1] = {0.0};
    int64_t integers[1] = {ss};
    const void *arrays[1] = {a};
    int64_t ranks[1] = {rank};
    const int64_t *shapes[1] = {extents};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    ng2_id_out o;
    ng2_id_at(&o, 0);
    OK(ng2_call(f, s, MOJOLEARN_OP_PREDICT, q, 1, kinds, numbers, integers, 1, NULL, arrays, ranks, shapes, dtypes, 1,
                o.dsts, o.ranks, NULL, o.dtypes));
    return o.id;
}

/* the last refusal's text CONTAINS `part` (EXPECT_TEXT compares the whole text) */
#define NG2_EXPECT_HAS(part)                                                                \
    CHECK(strstr(last_error(), (part)) != NULL, "refusal text\n  got:  %s\n  want a text containing: %s", \
          last_error(), (part))

/* 1 on the CPU library (no device tensors for Embedding / MoEBlock, as Python's CPU build) */
static int ng2_on_cpu(void) {
    int64_t device = 0;
    OK(mojolearn_core_column(&device, NULL, NULL));
    return device == MOJOLEARN_DEVICE_CPU;
}

/* <layer>.to_device(a, session=S) refused on the CPU library in `words` */
static void ng2_to_device_refused(int64_t f, int64_t s, int64_t q, int64_t ss, const float *a, int64_t rank,
                                  const int64_t *extents, const char *what, const char *words) {
    int64_t kinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    double numbers[1] = {0.0};
    int64_t integers[1] = {ss};
    const void *arrays[1] = {a};
    int64_t ranks[1] = {rank};
    const int64_t *shapes[1] = {extents};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    ng2_id_out o;
    ng2_id_at(&o, 0);
    REFUSED(ng2_call(f, s, MOJOLEARN_OP_PREDICT, q, 1, kinds, numbers, integers, 1, NULL, arrays, ranks, shapes,
                     dtypes, 1, o.dsts, o.ranks, NULL, o.dtypes), what);
    NG2_EXPECT_HAS(words);
}

static int64_t ng2_embedding(int64_t *f) {
    static const double table[4 * 3] = {0.5, -1.0, 0.25, 1.5, 0.0, -0.5, -0.75, 2.0, 1.0, 0.125, -0.25, 0.75};
    const char *k[4] = {"num_embeddings", "embedding_dim", "padding_idx", "weight"};
    int64_t kk[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_ARRAY};
    double nn[4] = {4, 3, 1, 3};
    int64_t ii[4] = {4, 3, 1, 12};
    const double *tuples[4] = {NULL, NULL, NULL, table};
    int64_t s = 0;
    OK(mojolearn_estimator_new_named("Embedding", 4, k, kk, nn, ii, NULL, tuples, f, &s));
    return s;
}

/* Embedding.forward(ids) on the host into y (5 x 3) */
static void ng2_emb_forward_host(int64_t f, int64_t s, const int64_t *ids, float *y) {
    const void *arrays[1] = {ids};
    int64_t ranks[1] = {1};
    int64_t is[1] = {5};
    const int64_t *shapes[1] = {is};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_I64};
    void *dsts[1] = {y};
    int64_t dst_ranks[1] = {2};
    int64_t extent[2] = {5, 3};
    const int64_t *dst_shapes[1] = {extent};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_F32};
    int64_t vk[2] = {MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_NONE};
    double vn[2] = {0, 0};
    int64_t vi[2] = {0, 0};
    OK(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_E_FORWARD, 2, vk, vn, vi, 1, NULL, arrays, ranks, shapes, dtypes, 1,
                dsts, dst_ranks, dst_shapes, dst_dtypes));
}

static void ng2_embedding_case(void) {
    int cpu = ng2_on_cpu();
    int64_t sf = -1, f = -1;
    int64_t ss = ng2_session(&sf);
    int64_t s = ng2_embedding(&f);
    int64_t ids[5] = {0, 2, 2, 3, 1};
    float y_host[15], y_dev[15];
    ng2_emb_forward_host(f, s, ids, y_host);
    /* forward(ids, device=True, session=S): output 1 is the tensor */
    {
        const void *arrays[1] = {ids};
        int64_t ranks[1] = {1};
        int64_t is[1] = {5};
        const int64_t *shapes[1] = {is};
        int64_t dtypes[1] = {MOJOLEARN_DTYPE_I64};
        int64_t vk[2] = {MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_ESTIMATOR};
        double vn[2] = {1, 0};
        int64_t vi[2] = {1, ss};
        ng2_id_out o;
        ng2_id_at(&o, 1);
        int64_t vk2[2] = {MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_NONE};
        int64_t vi2[2] = {1, 0};
        if (cpu) {
            /* the CPU library has no device I/O: refused before the session is read, with or without one */
            REFUSED(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_E_FORWARD, 2, vk, vn, vi, 1, NULL, arrays, ranks, shapes,
                             dtypes, 2, o.dsts, o.ranks, NULL, o.dtypes), "Embedding.forward(device=True) on the CPU library");
            NG2_EXPECT_HAS("has no device I/O entries; use host arrays (device=False)");
            REFUSED(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_E_FORWARD, 2, vk2, vn, vi2, 1, NULL, arrays, ranks, shapes,
                             dtypes, 2, o.dsts, o.ranks, NULL, o.dtypes), "Embedding.forward(device=True), CPU, no session");
            NG2_EXPECT_HAS("has no device I/O entries");
        } else {
            OK(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_E_FORWARD, 2, vk, vn, vi, 1, NULL, arrays, ranks, shapes, dtypes,
                        2, o.dsts, o.ranks, NULL, o.dtypes));
            CHECK(o.id != 0, "Embedding.forward(device=True) answered no tensor");
            ng2_numpy(sf, ss, o.id, y_dev, 15);
            CHECK(!memcmp(y_host, y_dev, sizeof y_host), "Embedding.forward(device=True) differs from the host forward");
            /* device=True with no session: refused in words */
            REFUSED(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_E_FORWARD, 2, vk2, vn, vi2, 1, NULL, arrays, ranks, shapes,
                             dtypes, 2, o.dsts, o.ranks, NULL, o.dtypes), "Embedding.forward(device=True) without a session");
            NG2_EXPECT_HAS("requires session=");
        }
    }
    /* backward: host dW, then the device dW of a to_device dy */
    float ones[15], dw_host[12], dw_dev[12];
    for (int i = 0; i < 15; i++) ones[i] = 1.0f;
    {
        const void *arrays[2] = {ids, ones};
        int64_t ranks[2] = {1, 2};
        int64_t is[1] = {5};
        int64_t ys[2] = {5, 3};
        const int64_t *shapes[2] = {is, ys};
        int64_t dtypes[2] = {MOJOLEARN_DTYPE_I64, MOJOLEARN_DTYPE_F32};
        void *dsts[1] = {dw_host};
        int64_t dst_ranks[1] = {2};
        int64_t extent[2] = {4, 3};
        const int64_t *dst_shapes[1] = {extent};
        int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_F32};
        OK(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_E_BACKWARD, 0, NULL, NULL, NULL, 2, NULL, arrays, ranks, shapes,
                    dtypes, 1, dsts, dst_ranks, dst_shapes, dst_dtypes));
    }
    if (cpu) {
        int64_t ys[2] = {5, 3};
        ng2_to_device_refused(f, s, NG2_E_TO_DEVICE, ss, ones, 2, ys, "Embedding.to_device on the CPU library",
                              "RuntimeError: mojolearn Embedding: this binding has no device I/O entries");
        /* a Session tensor as dy: refused in the same words */
        int64_t dy = ng2_tensor(sf, ss, ones, 2, ys);
        const void *arrays[1] = {ids};
        int64_t ranks[1] = {1};
        int64_t is[1] = {5};
        const int64_t *shapes[1] = {is};
        int64_t dtypes[1] = {MOJOLEARN_DTYPE_I64};
        int64_t vk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_NONE, MOJOLEARN_VALUE_ESTIMATOR};
        double vn[3] = {(double)dy, 0, 0};
        int64_t vi[3] = {dy, 0, ss};
        ng2_id_out o;
        ng2_id_at(&o, 1);
        REFUSED(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_E_BACKWARD, 3, vk, vn, vi, 1, NULL, arrays, ranks, shapes,
                         dtypes, 2, o.dsts, o.ranks, NULL, o.dtypes), "Embedding.backward of a device dy on the CPU library");
        NG2_EXPECT_HAS("RuntimeError: mojolearn Embedding: this binding has no device I/O entries");
    } else {
        int64_t ys[2] = {5, 3};
        int64_t dy = ng2_to_device(f, s, NG2_E_TO_DEVICE, ss, ones, 2, ys);
        CHECK(dy != 0, "Embedding.to_device answered no tensor");
        const void *arrays[1] = {ids};
        int64_t ranks[1] = {1};
        int64_t is[1] = {5};
        const int64_t *shapes[1] = {is};
        int64_t dtypes[1] = {MOJOLEARN_DTYPE_I64};
        int64_t vk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_NONE, MOJOLEARN_VALUE_ESTIMATOR};
        double vn[3] = {(double)dy, 0, 0};
        int64_t vi[3] = {dy, 0, ss};
        ng2_id_out o;
        ng2_id_at(&o, 1);
        OK(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_E_BACKWARD, 3, vk, vn, vi, 1, NULL, arrays, ranks, shapes, dtypes,
                    2, o.dsts, o.ranks, NULL, o.dtypes));
        ng2_numpy(sf, ss, o.id, dw_dev, 12);
        CHECK(!memcmp(dw_host, dw_dev, sizeof dw_host), "Embedding.backward of a device dy differs from the host dW");
    }
    /* the model file: saved, its format named, loaded back, the same forward */
    {
        int64_t length = 0;
        OK(mojolearn_model_save(f, s, NULL, 0, &length));
        CHECK(length > 0, "Embedding model file of %lld bytes", (long long)length);
        void *bytes = malloc((size_t)length);
        OK(mojolearn_model_save(f, s, bytes, length, &length));
        char tag[64] = {0};
        int64_t tag_len = 0;
        OK(mojolearn_model_format(bytes, length, tag, (int64_t)sizeof tag, &tag_len));
        CHECK(!strcmp(tag, "mojolearn-embedding-1"), "Embedding model format '%s'", tag);
        int64_t lf = -1, ls = 0;
        OK(mojolearn_model_load(bytes, length, MOJOLEARN_DEVICE_DEFAULT, &lf, &ls));
        float y_loaded[15];
        ng2_emb_forward_host(lf, ls, ids, y_loaded);
        CHECK(!memcmp(y_host, y_loaded, sizeof y_host), "the loaded Embedding's forward differs");
        mojolearn_member_free(lf, ls);
        free(bytes);
    }
    mojolearn_member_free(f, s);
    mojolearn_member_free(sf, ss);
}

static void ng2_moe_case(void) {
    enum { R = MOJOLEARN_CONFORMANCE_ROWS, C = MOJOLEARN_CONFORMANCE_COLS };
    const char *k[4] = {"hidden_size", "intermediate_size", "num_experts", "top_k"};
    int64_t kk[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[4] = {C, 4, 4, 2};
    int64_t ii[4] = {C, 4, 4, 2};
    int64_t f = -1, s = 0, sf = -1;
    OK(mojolearn_estimator_new_named("MoEBlock", 4, k, kk, nn, ii, NULL, NULL, &f, &s));
    int64_t ss = ng2_session(&sf);
    float y_host[R * C], y_dev[R * C];
    void *dsts[1] = {y_host};
    int64_t dst_ranks[1] = {2};
    int64_t extent[2] = {R, C};
    const int64_t *dst_shapes[1] = {extent};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_F32};
    int64_t result = 0;
    OK(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, MOJOLEARN_CONFORMANCE_X, R, C, MOJOLEARN_DTYPE_F32,
                                   NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL,
                                   NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts, dst_ranks,
                                   dst_shapes, dst_dtypes, 0 + 1, NULL, &result));
    float xs[R * C];
    for (int i = 0; i < R * C; i++) xs[i] = (float)MOJOLEARN_CONFORMANCE_X[i];
    int64_t xe[2] = {R, C};
    if (ng2_on_cpu()) {
        ng2_to_device_refused(f, s, NG2_M_TO_DEVICE, ss, xs, 2, xe, "MoEBlock.to_device on the CPU library",
                              "RuntimeError: this native sequence binding has no device tensors");
        /* a Session tensor as x: forward_tensor refused as Python's CPU build */
        int64_t xt = ng2_tensor(sf, ss, xs, 2, xe);
        int64_t vk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_ESTIMATOR};
        double vn[2] = {(double)xt, 0};
        int64_t vi[2] = {xt, ss};
        ng2_id_out o;
        ng2_id_at(&o, 0);
        REFUSED(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_M_FORWARD_TENSOR, 2, vk, vn, vi, 0, NULL, NULL, NULL, NULL,
                         NULL, 1, o.dsts, o.ranks, NULL, o.dtypes), "MoEBlock.forward_tensor on the CPU library");
        NG2_EXPECT_HAS("RuntimeError: MoEBlock: this binding has no device forward; pass a host input");
    } else {
        int64_t x = ng2_to_device(f, s, NG2_M_TO_DEVICE, ss, xs, 2, xe);
        int64_t vk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_ESTIMATOR};
        double vn[2] = {(double)x, 0};
        int64_t vi[2] = {x, ss};
        ng2_id_out o;
        ng2_id_at(&o, 0);
        OK(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_M_FORWARD_TENSOR, 2, vk, vn, vi, 0, NULL, NULL, NULL, NULL, NULL, 1,
                    o.dsts, o.ranks, NULL, o.dtypes));
        ng2_numpy(sf, ss, o.id, y_dev, R * C);
        CHECK(!memcmp(y_host, y_dev, sizeof y_host), "MoEBlock forward of a device x differs from the host forward");
    }
    /* the routing weights of the last forward (the device one on a GPU column, the host one on the CPU library) */
    float w[R * 2];
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("MoEBlock", s, "routing_weights_", w, (int64_t)sizeof w, MOJOLEARN_DTYPE_F32, &r,
                                     &c, &t));
    for (int i = 0; i < R; i++)
        CHECK(fabsf(w[2 * i] + w[2 * i + 1] - 1.0f) < 1e-5f, "MoEBlock device routing token %d sums %g", i,
              w[2 * i] + w[2 * i + 1]);
    /* set_weights(router=<(E, D + 1)>) is taken; the forward refuses it in _check's words; the right shape runs */
    float wrong[4 * (C + 1)];
    for (int i = 0; i < 4 * (C + 1); i++) wrong[i] = 0.01f * (float)i;
    {
        const char *keys[1] = {"router"};
        const void *arrays[1] = {wrong};
        int64_t ranks[1] = {2};
        int64_t ext[2] = {4, C + 1};
        const int64_t *shapes[1] = {ext};
        int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
        OK(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_M_SET_WEIGHTS, 0, NULL, NULL, NULL, 1, keys, arrays, ranks, shapes,
                    dtypes, 0, NULL, NULL, NULL, NULL));
    }
    REFUSED(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, MOJOLEARN_CONFORMANCE_X, R, C,
                                        MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                        MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                                        NULL, NULL, NULL, 1, dsts, dst_ranks, dst_shapes, dst_dtypes, 0 + 1, NULL,
                                        &result), "MoEBlock.forward after router = (E, D + 1)");
    /* origin/main bindings/sequence_moe_native_door.mojo:231: the ValueError's own words (lane leftovers-a) */
    EXPECT_TEXT("ValueError: MoEBlock weight shape does not match the block");
    {
        float right[4 * C];
        for (int i = 0; i < 4 * C; i++) right[i] = 0.01f * (float)i;
        const char *keys[1] = {"router"};
        const void *arrays[1] = {right};
        int64_t ranks[1] = {2};
        int64_t ext[2] = {4, C};
        const int64_t *shapes[1] = {ext};
        int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
        OK(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_M_SET_WEIGHTS, 0, NULL, NULL, NULL, 1, keys, arrays, ranks, shapes,
                    dtypes, 0, NULL, NULL, NULL, NULL));
    }
    OK(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, MOJOLEARN_CONFORMANCE_X, R, C, MOJOLEARN_DTYPE_F32,
                                   NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL,
                                   NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts, dst_ranks,
                                   dst_shapes, dst_dtypes, 0 + 1, NULL, &result));
    mojolearn_member_free(f, s);
    mojolearn_member_free(sf, ss);
}

static void ng2_conv_case(void) {
    const char *k[3] = {"in_channels", "out_channels", "kernel_size"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {1, 2, 2};
    int64_t ii[3] = {1, 2, 2};
    int64_t f = -1, s = 0, sf = -1;
    OK(mojolearn_estimator_new_named("Conv2d", 3, k, kk, nn, ii, NULL, NULL, &f, &s));
    int64_t ss = ng2_session(&sf);
    static const float x[9] = {0.5f, -1.0f, 0.25f, 1.5f, 0.0f, -0.5f, -0.75f, 2.0f, 1.0f};
    int64_t xe[4] = {1, 1, 3, 3};
    int64_t ye[4] = {1, 2, 2, 2};
    float y_host[8], y_dev[8], dx_host[9], dx_dev[9], gw_host[8], gw_dev[8], ones[8];
    for (int i = 0; i < 8; i++) ones[i] = 1.0f;
    {
        const void *arrays[1] = {x};
        int64_t ranks[1] = {4};
        const int64_t *shapes[1] = {xe};
        int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
        void *dsts[1] = {y_host};
        int64_t dst_ranks[1] = {4};
        const int64_t *dst_shapes[1] = {ye};
        int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_F32};
        OK(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_C_FORWARD, 0, NULL, NULL, NULL, 1, NULL, arrays, ranks, shapes,
                    dtypes, 1, dsts, dst_ranks, dst_shapes, dst_dtypes));
        const void *garrays[1] = {ones};
        const int64_t *gshapes[1] = {ye};
        void *ddsts[1] = {dx_host};
        const int64_t *dshapes[1] = {xe};
        OK(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_C_BACKWARD, 0, NULL, NULL, NULL, 1, NULL, garrays, ranks, gshapes,
                    dtypes, 1, ddsts, dst_ranks, dshapes, dst_dtypes));
    }
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("Conv2d", s, "grad_weight_", gw_host, (int64_t)sizeof gw_host,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    int64_t xt = ng2_tensor(sf, ss, x, 4, xe);
    int64_t gt = ng2_tensor(sf, ss, ones, 4, ye);
    {
        int64_t vk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_ESTIMATOR};
        double vn[2] = {(double)xt, 0};
        int64_t vi[2] = {xt, ss};
        ng2_id_out o;
        ng2_id_at(&o, 0);
        OK(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_C_FORWARD_TENSOR, 2, vk, vn, vi, 0, NULL, NULL, NULL, NULL, NULL, 1,
                    o.dsts, o.ranks, NULL, o.dtypes));
        ng2_numpy(sf, ss, o.id, y_dev, 8);
        CHECK(!memcmp(y_host, y_dev, sizeof y_host), "Conv2d.forward of a device tensor differs from the host forward");
        /* rt-cnn: backward_tensor's positional order is the schema's (grad_out, x, session; core/schema/
           nn_cnn_layers.json): x is None (the forward's own input), as Python's backward(grad_out, x=None,
           session=S); two positional values put the session on x ("x=Session() is an estimator") */
        int64_t gk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_NONE, MOJOLEARN_VALUE_ESTIMATOR};
        double gn[3] = {(double)gt, 0, 0};
        int64_t gi[3] = {gt, 0, ss};
        ng2_id_at(&o, 0);
        OK(ng2_call(f, s, MOJOLEARN_OP_PREDICT, NG2_C_BACKWARD_TENSOR, 3, gk, gn, gi, 0, NULL, NULL, NULL, NULL, NULL, 1,
                    o.dsts, o.ranks, NULL, o.dtypes));
        ng2_numpy(sf, ss, o.id, dx_dev, 9);
        CHECK(!memcmp(dx_host, dx_dev, sizeof dx_host), "Conv2d.backward of a device tensor differs from the host dx");
    }
    OK(mojolearn_estimator_attribute("Conv2d", s, "grad_weight_", gw_dev, (int64_t)sizeof gw_dev, MOJOLEARN_DTYPE_F32,
                                     &r, &c, &t));
    CHECK(!memcmp(gw_host, gw_dev, sizeof gw_host), "Conv2d grad_weight_ of the device backward differs");
    mojolearn_member_free(f, s);
    mojolearn_member_free(sf, ss);
}

static void smoke_p3nngraph2(void) {
    ng2_embedding_case();
    ng2_moe_case();
    ng2_conv_case();
    /* SAGEConv's dotted sub-layer name (lin_l.grad_bias_) is read in part p3nngraph's SAGEConv case */
}

#endif /* MOJOLEARN_SMOKE_P3NNGRAPH2_H */

/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3nngraph.h: GCNConv, SAGEConv, MoEBlock AND Embedding FROM PLAIN C (lane nn-graph, pass 3 wave 2,
 * 2026-12-07; family 64 kinds 12, 13, 15, 16: sequence/nn_graph_layer_member.mojo). Included by
 * capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK, REFUSED, EXPECT_TEXT) and conformance.h, run from main() as
 * smoke_p3nngraph() (part "p3nngraph"). Every state is made BY NAME on MOJOLEARN_DEVICE_DEFAULT. Expectations are
 * properties of the layers or the Python doors' words (file:line beside each), never numbers this lane computed:
 *
 *   GCNConv    two forwards on the same edge arrays (the cached graph) give the same bytes; backward(ones) gives
 *              grad_bias_ = the rows' sum of grad_out (n); a different graph changes the output; an edge index
 *              out of range is refused in the door's words (x_cnn/graph_run.mojo:189).
 *   SAGEConv   backward(ones) gives lin_l.grad_bias_ = n (Python's dotted sub-layer name, lane nn-graph2); a (3, E) edge index is refused (graph_run.mojo:52).
 *   MoEBlock   forward on the conformance X: every selected expert is in [0, E), the kept routing weights of a
 *              token sum to one (norm_topk_prob); hidden_act='gelu' refused (sequence_moe_native_door.mojo:280).
 *   Embedding  forward gathers the table's rows exactly; backward(ones) gives row i = the count of i in ids and the
 *              padding row +0.0; a float id is refused (embedding_layer_native_door.mojo:312).
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3NNGRAPH_H
#define MOJOLEARN_SMOKE_P3NNGRAPH_H

#include <math.h>
#include <string.h>

enum { NNG_N = 4, NNG_D = 3, NNG_F = 2, NNG_E = 5 };

static const float NNG_X[NNG_N * NNG_D] = {0.5f, -1.0f, 0.25f, 1.5f, 0.0f, -0.5f,
                                           -0.75f, 2.0f, 1.0f, 0.125f, -0.25f, 0.75f};
static const int64_t NNG_EDGES[2 * NNG_E] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 2};
static const int64_t NNG_EDGES2[2 * NNG_E] = {1, 2, 3, 0, 2, 0, 1, 2, 3, 1};

/* one admit method: positional values, an array block, one float32 dst of rank 2 (rows x cols); method query q */
static int64_t nng_call(int64_t family, int64_t state, int64_t q, int64_t n_values, const int64_t *kinds,
                        const double *numbers, const int64_t *integers, int64_t n_arrays,
                        const void *const *arrays, const int64_t *ranks, const int64_t *const *shapes,
                        const int64_t *dtypes, float *dst, int64_t rows, int64_t cols) {
    void *dsts[1] = {dst};
    int64_t dst_ranks[1] = {2};
    int64_t extent[2] = {rows, cols};
    const int64_t *dst_shapes[1] = {extent};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_F32};
    int64_t result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                       0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, n_values, NULL, kinds,
                                       numbers, integers, NULL, NULL, NULL, n_arrays, NULL, arrays, ranks, shapes,
                                       dtypes, dst ? 1 : 0, dst ? dsts : NULL, dst_ranks, dst_shapes, dst_dtypes,
                                       q + 1, NULL, &result);
}

static int64_t nng_graph(const char *name, int64_t *family) {
    const char *k[3] = {"in_channels", "out_channels", "aggr"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double nn[3] = {NNG_D, NNG_F, 0};
    int64_t ii[3] = {NNG_D, NNG_F, 0};
    const char *tt[3] = {NULL, NULL, "mean"};
    int64_t state = 0;
    int sage = !strcmp(name, "SAGEConv");
    OK(mojolearn_estimator_new_named(name, sage ? 3 : 2, k, kk, nn, ii, tt, NULL, family, &state));
    return state;
}

/* forward(x, edges) into y (NNG_N x NNG_F) */
static int64_t nng_forward(int64_t f, int64_t s, const int64_t *edges, int64_t rows_of_edges, float *y) {
    const void *arrays[2] = {NNG_X, edges};
    int64_t ranks[2] = {2, 2};
    int64_t xs[2] = {NNG_N, NNG_D};
    int64_t es[2] = {rows_of_edges, NNG_E};
    const int64_t *shapes[2] = {xs, es};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_I64};
    return nng_call(f, s, 0, 0, NULL, NULL, NULL, 2, arrays, ranks, shapes, dtypes, y, NNG_N, NNG_F);
}

static void nng_backward_ones(int64_t f, int64_t s, float *dx) {
    float ones[NNG_N * NNG_F];
    for (int i = 0; i < NNG_N * NNG_F; i++) ones[i] = 1.0f;
    const void *arrays[1] = {ones};
    int64_t ranks[1] = {2};
    int64_t gs[2] = {NNG_N, NNG_F};
    const int64_t *shapes[1] = {gs};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    OK(nng_call(f, s, 1, 0, NULL, NULL, NULL, 1, arrays, ranks, shapes, dtypes, dx, NNG_N, NNG_D));
}

static void nngraph_gcn_case(void) {
    int64_t f = -1;
    int64_t s = nng_graph("GCNConv", &f);
    float y1[NNG_N * NNG_F], y2[NNG_N * NNG_F], y3[NNG_N * NNG_F], dx[NNG_N * NNG_D];
    OK(nng_forward(f, s, NNG_EDGES, 2, y1));
    OK(nng_forward(f, s, NNG_EDGES, 2, y2));
    CHECK(!memcmp(y1, y2, sizeof y1), "GCNConv: two forwards on the same graph differ");
    for (int i = 0; i < NNG_N * NNG_F; i++) CHECK(isfinite(y1[i]), "GCNConv.forward y[%d] = %g", i, y1[i]);
    nng_backward_ones(f, s, dx);
    float gb[NNG_F];
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("GCNConv", s, "grad_bias_", gb, (int64_t)sizeof gb, MOJOLEARN_DTYPE_F32, &r, &c,
                                     &t));
    /* out = A_hat h + b: d out / d b sums grad_out over the rows */
    for (int j = 0; j < NNG_F; j++) CHECK(gb[j] == (float)NNG_N, "GCNConv grad_bias_[%d] = %g, want %d", j, gb[j], NNG_N);
    OK(nng_forward(f, s, NNG_EDGES2, 2, y3));
    CHECK(memcmp(y1, y3, sizeof y1) != 0, "GCNConv: another graph gave the same output (stale cache)");
    int64_t bad[2 * NNG_E] = {0, 1, 2, 3, 9, 1, 2, 3, 0, 2};
    REFUSED(nng_forward(f, s, bad, 2, y3), "GCNConv.forward(node 9 of 4)");
    /* rt-cnn: the whole text, as origin/main x_cnn/graph_run.mojo:189 raised it (EXPECT_TEXT compares exactly) */
    EXPECT_TEXT("mojolearn: edge_index refers to a node that does not exist");
    mojolearn_member_free(f, s);
}

static void nngraph_sage_case(void) {
    int64_t f = -1;
    int64_t s = nng_graph("SAGEConv", &f);
    float y[NNG_N * NNG_F], dx[NNG_N * NNG_D];
    OK(nng_forward(f, s, NNG_EDGES, 2, y));
    nng_backward_ones(f, s, dx);
    float gb[NNG_F];
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("SAGEConv", s, "lin_l.grad_bias_", gb, (int64_t)sizeof gb, MOJOLEARN_DTYPE_F32,
                                     &r, &c, &t));
    for (int j = 0; j < NNG_F; j++) CHECK(gb[j] == (float)NNG_N, "SAGEConv lin_l.grad_bias_[%d] = %g", j, gb[j]);
    int64_t three[3 * NNG_E] = {0};
    REFUSED(nng_forward(f, s, three, 3, y), "SAGEConv.forward(edge_index (3, E))");
    EXPECT_TEXT("mojolearn: edge_index must be (2, E)");  /* origin/main x_cnn/graph_run.mojo:52 (rt-cnn) */
    mojolearn_member_free(f, s);
}

static void nngraph_moe_case(void) {
    const char *k[4] = {"hidden_size", "intermediate_size", "num_experts", "top_k"};
    int64_t kk[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[4] = {MOJOLEARN_CONFORMANCE_COLS, 4, 4, 2};
    int64_t ii[4] = {MOJOLEARN_CONFORMANCE_COLS, 4, 4, 2};
    int64_t f = -1, s = 0;
    OK(mojolearn_estimator_new_named("MoEBlock", 4, k, kk, nn, ii, NULL, NULL, &f, &s));
    enum { R = MOJOLEARN_CONFORMANCE_ROWS, C = MOJOLEARN_CONFORMANCE_COLS };
    float y[R * C];
    void *dsts[1] = {y};
    int64_t dst_ranks[1] = {2};
    int64_t extent[2] = {R, C};
    const int64_t *dst_shapes[1] = {extent};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_F32};
    int64_t result = 0;
    OK(mojolearn_member_call_named(f, s, MOJOLEARN_OP_TRANSFORM, MOJOLEARN_CONFORMANCE_X, R, C, MOJOLEARN_DTYPE_F32,
                                   NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL,
                                   NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts, dst_ranks,
                                   dst_shapes, dst_dtypes, 0 + 1, NULL, &result));
    int64_t sel[R * 2];
    float w[R * 2];
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("MoEBlock", s, "selected_experts_", sel, (int64_t)sizeof sel,
                                     MOJOLEARN_DTYPE_I64, &r, &c, &t));
    OK(mojolearn_estimator_attribute("MoEBlock", s, "routing_weights_", w, (int64_t)sizeof w, MOJOLEARN_DTYPE_F32, &r,
                                     &c, &t));
    for (int i = 0; i < R; i++) {
        CHECK(sel[2 * i] >= 0 && sel[2 * i] < 4 && sel[2 * i + 1] >= 0 && sel[2 * i + 1] < 4,
              "MoEBlock token %d picks %lld, %lld", i, (long long)sel[2 * i], (long long)sel[2 * i + 1]);
        CHECK(fabsf(w[2 * i] + w[2 * i + 1] - 1.0f) < 1e-5f, "MoEBlock token %d weights sum %g", i,
              w[2 * i] + w[2 * i + 1]);
    }
    mojolearn_member_free(f, s);
    const char *k2[5] = {"hidden_size", "intermediate_size", "num_experts", "top_k", "hidden_act"};
    int64_t kk2[5] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT,
                      MOJOLEARN_VALUE_TEXT};
    double nn2[5] = {3, 4, 4, 2, 0};
    int64_t ii2[5] = {3, 4, 4, 2, 0};
    const char *tt2[5] = {NULL, NULL, NULL, NULL, "gelu"};
    int64_t bf = -1, bs = 0;
    REFUSED(mojolearn_estimator_new_named("MoEBlock", 5, k2, kk2, nn2, ii2, tt2, NULL, &bf, &bs),
            "MoEBlock(hidden_act='gelu')");
    /* origin/main bindings/sequence_moe_native_door.mojo:280 (rt-cnn: the whole text; EXPECT_TEXT compares exactly) */
    EXPECT_TEXT("NotImplementedError: MoEBlock: hidden_act other than 'silu' is not implemented");
}

static void nngraph_embedding_case(void) {
    /* Embedding(4, 3, padding_idx=1, weight=NNG_X as a 4 x 3 table) */
    double table[NNG_N * NNG_D];
    for (int i = 0; i < NNG_N * NNG_D; i++) table[i] = NNG_X[i];
    const char *k[4] = {"num_embeddings", "embedding_dim", "padding_idx", "weight"};
    int64_t kk[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_ARRAY};
    double nn[4] = {NNG_N, NNG_D, 1, NNG_D};
    int64_t ii[4] = {NNG_N, NNG_D, 1, NNG_N * NNG_D};
    const double *tuples[4] = {NULL, NULL, NULL, table};
    int64_t f = -1, s = 0;
    OK(mojolearn_estimator_new_named("Embedding", 4, k, kk, nn, ii, NULL, tuples, &f, &s));
    int64_t ids[NNG_E] = {0, 2, 2, 3, 1};
    float y[NNG_E * NNG_D];
    const void *arrays[2] = {ids, NULL};
    int64_t ranks[2] = {1, 2};
    int64_t is[1] = {NNG_E};
    int64_t ys[2] = {NNG_E, NNG_D};
    const int64_t *shapes[2] = {is, ys};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_I64, MOJOLEARN_DTYPE_F32};
    int64_t vk[1] = {MOJOLEARN_VALUE_BOOL};
    double vn[1] = {0};
    int64_t vi[1] = {0};
    OK(nng_call(f, s, 0, 1, vk, vn, vi, 1, arrays, ranks, shapes, dtypes, y, NNG_E, NNG_D));
    for (int p = 0; p < NNG_E; p++)
        for (int j = 0; j < NNG_D; j++)
            CHECK(y[p * NNG_D + j] == NNG_X[ids[p] * NNG_D + j], "Embedding.forward y[%d][%d]", p, j);
    float ones[NNG_E * NNG_D], dw[NNG_N * NNG_D];
    for (int i = 0; i < NNG_E * NNG_D; i++) ones[i] = 1.0f;
    arrays[1] = ones;
    OK(nng_call(f, s, 1, 0, NULL, NULL, NULL, 2, arrays, ranks, shapes, dtypes, dw, NNG_N, NNG_D));
    /* row i of dW = how often i is an id (dy is ones); the padding row (1) is +0.0 (contract 8) */
    const float want[NNG_N] = {1, 0, 2, 1};
    for (int i = 0; i < NNG_N; i++)
        for (int j = 0; j < NNG_D; j++)
            CHECK(dw[i * NNG_D + j] == want[i], "Embedding.backward dW[%d][%d] = %g", i, j, dw[i * NNG_D + j]);
    float fids[NNG_E] = {0, 1, 2, 3, 1};
    const void *farrays[1] = {fids};
    int64_t fdtypes[1] = {MOJOLEARN_DTYPE_F32};
    REFUSED(nng_call(f, s, 0, 1, vk, vn, vi, 1, farrays, ranks, shapes, fdtypes, y, NNG_E, NNG_D),
            "Embedding.forward(float ids)");
    /* origin/main bindings/embedding_layer_native_door.mojo:309 (rt-cnn: the whole text) */
    EXPECT_TEXT("TypeError: mojolearn Embedding: ids must be integers; float and bool ids are refused");
    mojolearn_member_free(f, s);
}

static void smoke_p3nngraph(void) {
    nngraph_gcn_case();
    nngraph_sage_case();
    nngraph_moe_case();
    nngraph_embedding_case();
}

#endif /* MOJOLEARN_SMOKE_P3NNGRAPH_H */

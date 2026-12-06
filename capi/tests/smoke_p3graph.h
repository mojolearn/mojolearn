/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3graph.h: the GRAPH family (59) through the C library (lane N-GRAPH, pass 3, 2026-12-06), included
 * by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error / attr_i64). Part "p3graph".
 *
 * THE DECIDING TEST (C_LIBRARY_PASS3_SPEC.md 7.1 row N-GRAPH): PageRank, Louvain, Leiden, PAGA and PhenoGraph made BY
 * NAME, fitted on a dense and a CSR graph (MOJOLEARN_LAYOUT_SPARSE with the mojolearn_sparse descriptor,
 * core/member_csr_input.mojo after lane M-MANI's audit: zero- and one-based, int32 and int64 indices, the NULL-data
 * pattern form), every method and every attribute read, refusals in the Python door's words (each cites its source),
 * two equal fits giving equal bytes.
 * Expectations:
 *   Louvain on the oracle graph checks/oracle_fixtures/cluster/Louvain.oracle case "two_cliques" (networkx 3.7
 *     louvain_communities, seed 0): the 16 x 16 adjacency below is that case's "in" line (1065353216 = 1.0f), its
 *     labels 0 x 8 then 1 x 8 (label_order 'first') and its modularity, float64 bits 4601341882820455604, rtol 1e-5,
 *     atol 1e-6 (the case's "out" lines; "why": the partition is unique and Mojolearn sums the modularity in float32).
 *   Leiden: the same unique partition of the same graph and the same modularity (objective 'modularity',
 *     resolution 1: the quality IS the modularity) at the same tolerance.
 *   PageRank: a directed cycle (every node one out-edge and one in-edge): the scores are uniform, 1/n, by the power
 *     iteration's fixed point (networkx pagerank's definition, the class docstring); the oracle file
 *     checks/oracle_fixtures/neighbors/PageRank.oracle pins the dense and CSR forms to the same values, so both are
 *     checked here.
 *   PAGA: the two cliques with their groups: two groups of 8 (group_sizes_, n_groups_), one symmetric connection
 *     between them in (0, 1], the diagonal empty, and the spanning tree of two groups its one edge in both directions
 *     (the class docstring).
 *   PhenoGraph: two blobs 10 apart, k 3: no community spans the blobs (no edge joins them), labels in [-1, n_c),
 *     graph_ a symmetric CSR with sorted columns (the class docstring), fit_predict equal to labels_.
 * One small part, serial by nature.
 */
#ifndef MOJOLEARN_SMOKE_P3GRAPH_H
#define MOJOLEARN_SMOKE_P3GRAPH_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef MOJOLEARN_LAYOUT_SPARSE
/* the sparse X form of docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.1 (core/member_csr_input.mojo MEMBER_LAYOUT_SPARSE and
   its descriptor words); the header struct and constants are W1's to add (audit-p3-m-mani-RESULT.md SHARED NEED 1):
   until then the case names the core's values (the same guard as smoke_p3mani.h) */
#define MOJOLEARN_LAYOUT_SPARSE 1024
#define MOJOLEARN_SPARSE_CSR 1
#define MOJOLEARN_SPARSE_CSC 2
#define MOJOLEARN_SPARSE_ONE_BASED 1
#endif

enum { P3G_N = 16, P3G_CAP = 512 };

/* checks/oracle_fixtures/cluster/Louvain.oracle case two_cliques, its "in" line (0 / 1065353216 read as 0 / 1) */
static const unsigned char p3g_cliques[P3G_N][P3G_N] = {
    {0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0},
    {1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0}, {1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1},
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1},
    {0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1}, {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1},
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1}, {0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0}};

/* the graph in the two forms: dense float32 n x n, and its CSR (int64 offsets, int32 columns, float32 weights) as
   the mojolearn_sparse descriptor's twelve int64 words (layout, rows, cols, nnz, data, data dtype, indices, index
   dtype, pointers, pointer dtype, flags, reserved: core/member_csr_input.mojo, C_LIBRARY_SPARSE_INPUT.md 2.1) */
typedef struct {
    int64_t n, nnz;
    float dense[P3G_CAP];
    int64_t indptr[P3G_N + 1];
    int32_t indices[P3G_CAP];
    float data[P3G_CAP];
    int64_t words[12];
} p3g_graph;

static void p3g_descriptor(int64_t *w, int64_t n, int64_t nnz, const void *data, int64_t data_dtype,
                           const void *indices, int64_t index_dtype, const void *pointers, int64_t pointer_dtype,
                           int64_t flags) {
    w[0] = MOJOLEARN_SPARSE_CSR;
    w[1] = n;
    w[2] = n;
    w[3] = nnz;
    w[4] = (int64_t)(intptr_t)data;
    w[5] = data_dtype;
    w[6] = (int64_t)(intptr_t)indices;
    w[7] = index_dtype;
    w[8] = (int64_t)(intptr_t)pointers;
    w[9] = pointer_dtype;
    w[10] = flags;
    w[11] = 0;
}

static void p3g_csr_words(p3g_graph *g) {
    p3g_descriptor(g->words, g->n, g->nnz, g->data, MOJOLEARN_DTYPE_F32, g->indices, MOJOLEARN_DTYPE_I32, g->indptr,
                   MOJOLEARN_DTYPE_I64, 0);
}

/* the dense matrix's nonzeros as its CSR, row by row in ascending column */
static void p3g_from_dense(p3g_graph *g) {
    int64_t at = 0;
    g->indptr[0] = 0;
    for (int64_t i = 0; i < g->n; i++) {
        for (int64_t j = 0; j < g->n; j++) {
            float v = g->dense[i * g->n + j];
            if (v != 0.0f) {
                g->indices[at] = (int32_t)j;
                g->data[at] = v;
                at++;
            }
        }
        g->indptr[i + 1] = at;
    }
    g->nnz = at;
    p3g_csr_words(g);
}

static void p3g_cliques_graph(p3g_graph *g) {
    g->n = P3G_N;
    for (int i = 0; i < P3G_N; i++)
        for (int j = 0; j < P3G_N; j++) g->dense[i * P3G_N + j] = (float)p3g_cliques[i][j];
    p3g_from_dense(g);
}

/* a directed cycle of n nodes (i -> i + 1 mod n, weight 1) */
static void p3g_cycle_graph(p3g_graph *g, int64_t n) {
    g->n = n;
    memset(g->dense, 0, sizeof g->dense);
    for (int64_t i = 0; i < n; i++) g->dense[i * n + (i + 1) % n] = 1.0f;
    p3g_from_dense(g);
}

/* a directed star: 0 -> every other node, every other node -> 0 */
static void p3g_star_graph(p3g_graph *g, int64_t n) {
    g->n = n;
    memset(g->dense, 0, sizeof g->dense);
    for (int64_t i = 1; i < n; i++) {
        g->dense[i] = 1.0f;
        g->dense[i * n] = 1.0f;
    }
    p3g_from_dense(g);
}

/* an estimator by name from up to 4 named values (kinds MOJOLEARN_VALUE_*; texts for TEXT, tuples / integers for
   NUMBERS) */
static int64_t p3g_new(const char *name, int n, const char *const *keys, const int64_t *kinds, const double *numbers,
                       const int64_t *integers, const char *const *texts, const double *const *tuples,
                       int64_t *family, int64_t *state) {
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(name, n, n ? keys : NULL, n ? kinds : NULL, n ? numbers : NULL,
                                         n ? integers : NULL, n ? texts : NULL, n ? tuples : NULL, family, state);
}

/* fit (fit_output 0) or fit_predict (fit_output MOJOLEARN_OP_PREDICT, labels into dst: rows int32) */
static int64_t p3g_fit(int64_t family, int64_t state, const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
                       const void *y, int64_t y_dtype, int64_t fit_output, int32_t *dst) {
    return mojolearn_member_fit(family, state, x, rows, cols, x_dtype, y, y ? rows : 0, y ? 1 : 0, y_dtype, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, fit_output, dst, fit_output ? rows : 0,
                                fit_output ? 1 : 0, MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

static int64_t p3g_fit_dense(int64_t family, int64_t state, p3g_graph *g, int64_t fit_output, int32_t *dst) {
    return p3g_fit(family, state, g->dense, g->n, g->n, MOJOLEARN_DTYPE_F32, NULL, 0, fit_output, dst);
}

static int64_t p3g_fit_csr(int64_t family, int64_t state, p3g_graph *g, int64_t fit_output, int32_t *dst) {
    return p3g_fit(family, state, g->words, g->n, g->n, MOJOLEARN_LAYOUT_SPARSE, NULL, 0, fit_output, dst);
}

/* a fit of the sparse X whose descriptor is `w` (n x n), no y */
static int64_t p3g_fit_sparse(int64_t family, int64_t state, const int64_t *w, int64_t n, int64_t fit_output,
                              int32_t *dst) {
    return p3g_fit(family, state, w, n, n, MOJOLEARN_LAYOUT_SPARSE, NULL, 0, fit_output, dst);
}

/* labels_ (int32, n) into buf; its count */
static int64_t p3g_labels(const char *est, int64_t state, int32_t *buf, int64_t cap) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, "labels_", buf, cap * 4, -1, &r, &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_I32, "%s.labels_ dtype %lld (expected int32)", est, (long long)t);
    return r * c;
}

static double p3g_f64(const char *est, int64_t state, const char *name) {
    int64_t r = 0, c = 0, t = -1;
    double v = NAN;
    OK(mojolearn_estimator_attribute(est, state, name, &v, (int64_t)sizeof v, -1, &r, &c, &t));
    CHECK(r == 1 && c == 1 && t == MOJOLEARN_DTYPE_F64, "%s.%s: %lld x %lld dtype %lld", est, name, (long long)r,
          (long long)c, (long long)t);
    return v;
}

static double p3g_bits(uint64_t bits) {
    double v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

/* the oracle's modularity (Louvain.oracle two_cliques: rtol 1e-5, atol 1e-6) */
static int p3g_modularity_ok(double got) {
    double want = p3g_bits(4601341882820455604ull);
    return fabs(got - want) <= 1e-6 + 1e-5 * fabs(want);
}

/* the oracle's labels of two_cliques: 0 x 8 then 1 x 8 */
static int p3g_cliques_labels_ok(const int32_t *labels, int64_t count) {
    if (count != P3G_N) return 0;
    for (int i = 0; i < P3G_N; i++)
        if (labels[i] != (i < 8 ? 0 : 1)) return 0;
    return 1;
}

/* ---- Louvain */
static void p3g_louvain(void) {
    const char *est = "Louvain";
    static p3g_graph g;
    p3g_cliques_graph(&g);
    int64_t family = -1, state = 0;
    const char *k[2] = {"resolution", "threshold"};
    int64_t kk[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT};
    double nn[2] = {1.0, 1e-7};
    int64_t ii[2] = {0, 0};
    OK(p3g_new(est, 2, k, kk, nn, ii, NULL, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_GRAPH, "Louvain's family %lld (expected GRAPH 59)", (long long)family);
    int32_t a[P3G_N], b[P3G_N], fp[P3G_N];
    OK(p3g_fit_dense(family, state, &g, 0, NULL));
    CHECK(p3g_cliques_labels_ok(a, p3g_labels(est, state, a, P3G_N)), "Louvain dense: labels_ differ from the oracle's");
    double q_dense = p3g_f64(est, state, "modularity_");
    CHECK(p3g_modularity_ok(q_dense), "Louvain dense: modularity_ %.9g outside the oracle's tolerance", q_dense);
    CHECK(attr_i64(est, state, "n_communities_") == 2, "Louvain: n_communities_ (expected 2)");
    CHECK(attr_i64(est, state, "n_levels_") >= 1, "Louvain: n_levels_ (expected >= 1)");
    /* the same graph as a CSR X: the same partition and modularity (the oracle's dense and CSR forms agree) */
    OK(p3g_fit_csr(family, state, &g, 0, NULL));
    CHECK(p3g_cliques_labels_ok(b, p3g_labels(est, state, b, P3G_N)), "Louvain CSR: labels_ differ from the oracle's");
    CHECK(p3g_modularity_ok(p3g_f64(est, state, "modularity_")), "Louvain CSR: modularity_ outside the oracle's tolerance");
    /* the pattern form (data NULL): Python's (indptr, indices, n) tuple, every edge weight 1 (bindings/
       neighbors_graph_native_door.mojo `_csr_lists`, vals None); the oracle graph is 0 / 1, so the unweighted graph is
       the same graph: the oracle's partition and modularity (audit-p3-n-graph) */
    int64_t pattern[12];
    p3g_descriptor(pattern, g.n, g.nnz, NULL, MOJOLEARN_DTYPE_F32, g.indices, MOJOLEARN_DTYPE_I32, g.indptr,
                   MOJOLEARN_DTYPE_I64, 0);
    OK(p3g_fit_sparse(family, state, pattern, g.n, 0, NULL));
    CHECK(p3g_cliques_labels_ok(b, p3g_labels(est, state, b, P3G_N)), "Louvain pattern CSR: labels_ differ from the oracle's");
    CHECK(p3g_modularity_ok(p3g_f64(est, state, "modularity_")), "Louvain pattern CSR: modularity_ outside the oracle's tolerance");
    /* a descriptor whose nnz exceeds indptr[n]: the door's CSR check (neighbors/neighbors_graph_run.mojo:154-164,
       `_csr_graph_of`), its words */
    int64_t longer[12];
    p3g_descriptor(longer, g.n, g.nnz + 1, g.data, MOJOLEARN_DTYPE_F32, g.indices, MOJOLEARN_DTYPE_I32, g.indptr,
                   MOJOLEARN_DTYPE_I64, 0);
    REFUSED(p3g_fit_sparse(family, state, longer, g.n, 0, NULL), "Louvain CSR with nnz != indptr[n]");
    EXPECT_TEXT("the CSR adjacency's indices must hold indptr[n] entries");
    /* a refused fit keeps the last one: the pattern fit's labels */
    CHECK(p3g_cliques_labels_ok(b, p3g_labels(est, state, b, P3G_N)), "Louvain: a refused fit changed labels_");
    /* fit_predict writes labels_ */
    memset(fp, 0xff, sizeof fp);
    OK(p3g_fit_dense(family, state, &g, MOJOLEARN_OP_PREDICT, fp));
    CHECK(p3g_cliques_labels_ok(fp, P3G_N), "Louvain.fit_predict: labels differ from the oracle's");
    /* two equal fits: equal bytes */
    OK(p3g_fit_dense(family, state, &g, 0, NULL));
    CHECK(p3g_f64(est, state, "modularity_") == q_dense, "Louvain: two equal fits give two modularities");
    OK(mojolearn_member_free(family, state));
    /* max_level=0: bindings/xneighbors_public_door.mojo:2719-2720, at fit */
    const char *km[1] = {"max_level"};
    int64_t kkm[1] = {MOJOLEARN_VALUE_INT};
    double nm[1] = {0};
    int64_t im[1] = {0};
    OK(p3g_new(est, 1, km, kkm, nm, im, NULL, NULL, &family, &state));
    REFUSED(p3g_fit_dense(family, state, &g, 0, NULL), "Louvain max_level=0");
    EXPECT_TEXT("ValueError: max_level must be a positive integer or None");
    OK(mojolearn_member_free(family, state));
    /* a dense X that is not square: neighbors/neighbors_graph_run.mojo:86-88 (the door's `_adjacency`) */
    OK(p3g_new(est, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    REFUSED(p3g_fit(family, state, g.dense, 4, 3, MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL), "Louvain on a 4 x 3 X");
    EXPECT_TEXT("the adjacency matrix must be square");
    /* a dense X of no columns: admit_family's emptiness words under the name X (the lifecycle's admission,
       bindings/family_public_lifecycle_pyapi_door.mojo:163, before the door's own; bindings/admitted_family_door.mojo
       :134-142), before the square test (needs the host door's GRAPH row: audit-p3-n-graph-RESULT.md SHARED NEED 2) */
    REFUSED(p3g_fit(family, state, g.dense, 4, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL), "Louvain on a 4 x 0 X");
    EXPECT_TEXT("mojolearn: X is empty, shape (4, 0): Found array with 0 feature(s) (shape=(4, 0)) while a "
                "minimum of 1 is required.");
    /* label_order: bindings/neighbors_graph_native_door.mojo:119 -> neighbors/neighbors_graph_run.mojo:451-458 */
    OK(mojolearn_member_free(family, state));
    const char *kl[1] = {"label_order"};
    int64_t kkl[1] = {MOJOLEARN_VALUE_TEXT};
    double nl[1] = {0};
    int64_t il[1] = {0};
    const char *tl[1] = {"largest"};
    OK(p3g_new(est, 1, kl, kkl, nl, il, tl, NULL, &family, &state));
    REFUSED(p3g_fit_dense(family, state, &g, 0, NULL), "Louvain label_order='largest'");
    EXPECT_TEXT("ValueError: label_order must be 'first' or 'size', got 'largest'");
    OK(mojolearn_member_free(family, state));
}

/* ---- Leiden */
static void p3g_leiden(void) {
    const char *est = "Leiden";
    static p3g_graph g;
    p3g_cliques_graph(&g);
    int64_t family = -1, state = 0;
    int32_t a[P3G_N], fp[P3G_N];
    const char *k[1] = {"random_state"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {3};
    int64_t ii[1] = {3};
    OK(p3g_new(est, 1, k, kk, nn, ii, NULL, NULL, &family, &state));
    OK(p3g_fit_dense(family, state, &g, 0, NULL));
    CHECK(p3g_cliques_labels_ok(a, p3g_labels(est, state, a, P3G_N)), "Leiden dense: not the oracle's unique partition");
    double q = p3g_f64(est, state, "quality_");
    CHECK(p3g_modularity_ok(q), "Leiden: quality_ %.9g (modularity) outside the oracle's tolerance", q);
    CHECK(attr_i64(est, state, "n_communities_") == 2, "Leiden: n_communities_ (expected 2)");
    CHECK(attr_i64(est, state, "n_iterations_") >= 1, "Leiden: n_iterations_ (expected >= 1)");
    OK(p3g_fit_csr(family, state, &g, MOJOLEARN_OP_PREDICT, fp));
    CHECK(p3g_cliques_labels_ok(fp, P3G_N), "Leiden CSR fit_predict: not the oracle's unique partition");
    OK(mojolearn_member_free(family, state));
    /* use_weights=False on the dense graph: its nonzeros as unweighted CSR lists (the door's `_csr_of_dense`); the
       0 / 1 graph clusters the same */
    const char *kw[1] = {"use_weights"};
    int64_t kkw[1] = {MOJOLEARN_VALUE_BOOL};
    double nw[1] = {0};
    int64_t iw[1] = {0};
    OK(p3g_new(est, 1, kw, kkw, nw, iw, NULL, NULL, &family, &state));
    OK(p3g_fit_dense(family, state, &g, 0, NULL));
    CHECK(p3g_cliques_labels_ok(a, p3g_labels(est, state, a, P3G_N)), "Leiden use_weights=False: another partition");
    OK(mojolearn_member_free(family, state));
    /* n_iterations=0: neighbors/neighbors_graph_run.mojo:364-369 */
    const char *ki[1] = {"n_iterations"};
    int64_t kki[1] = {MOJOLEARN_VALUE_INT};
    double ni[1] = {0};
    int64_t ii0[1] = {0};
    OK(p3g_new(est, 1, ki, kki, ni, ii0, NULL, NULL, &family, &state));
    REFUSED(p3g_fit_dense(family, state, &g, 0, NULL), "Leiden n_iterations=0");
    EXPECT_TEXT("ValueError: n_iterations must be a positive integer, or negative to run until stable");
    OK(mojolearn_member_free(family, state));
    /* Significance on a weighted graph: neighbors/neighbors_graph_run.mojo:358-361 (the member, after the graph) */
    const char *ks[1] = {"objective_function"};
    int64_t kks[1] = {MOJOLEARN_VALUE_TEXT};
    double ns[1] = {0};
    int64_t is[1] = {0};
    const char *ts[1] = {"Significance"};
    OK(p3g_new(est, 1, ks, kks, ns, is, ts, NULL, &family, &state));
    REFUSED(p3g_fit_dense(family, state, &g, 0, NULL), "Leiden Significance on a weighted graph");
    EXPECT_TEXT("ValueError: Leiden: the Significance quality is defined for unweighted graphs (leidenalg's "
                "SignificanceVertexPartition takes no weights); pass use_weights=False, or an (indptr, indices, n) CSR "
                "tuple, to cluster every edge at weight 1");
    OK(mojolearn_member_free(family, state));
    /* directed=5: bindings/xneighbors_public_door.mojo:2843-2845 */
    const char *kd[1] = {"directed"};
    int64_t kkd[1] = {MOJOLEARN_VALUE_INT};
    double nd[1] = {5};
    int64_t id[1] = {5};
    OK(p3g_new(est, 1, kd, kkd, nd, id, NULL, NULL, &family, &state));
    REFUSED(p3g_fit_dense(family, state, &g, 0, NULL), "Leiden directed=5");
    EXPECT_TEXT("ValueError: Leiden: directed must be None, True or False");
    OK(mojolearn_member_free(family, state));
}

/* ---- PageRank */
static void p3g_pagerank(void) {
    const char *est = "PageRank";
    static p3g_graph g;
    float rank[P3G_N];
    int64_t r = 0, c = 0, t = -1;
    int64_t family = -1, state = 0;
    p3g_cycle_graph(&g, 5);
    OK(p3g_new(est, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_GRAPH, "PageRank's family %lld (expected GRAPH 59)", (long long)family);
    for (int form = 0; form < 2; form++) {
        OK(form ? p3g_fit_csr(family, state, &g, 0, NULL) : p3g_fit_dense(family, state, &g, 0, NULL));
        OK(mojolearn_estimator_attribute(est, state, "pagerank_", rank, (int64_t)sizeof rank, -1, &r, &c, &t));
        CHECK(r * c == 5 && t == MOJOLEARN_DTYPE_F32, "PageRank.pagerank_: %lld values dtype %lld", (long long)(r * c),
              (long long)t);
        for (int i = 0; i < 5; i++)
            CHECK(fabs((double)rank[i] - 0.2) <= 1e-6, "PageRank on a cycle (%s): score %d is %.9g, not 1/5",
                  form ? "CSR" : "dense", i, (double)rank[i]);
        CHECK(attr_i64(est, state, "n_iter_") >= 1, "PageRank: n_iter_ (expected >= 1)");
    }
    OK(mojolearn_member_free(family, state));
    /* personalization of 3 values for 5 nodes: neighbors/neighbors_graph_run.mojo:170-172 */
    const double three[3] = {1.0, 1.0, 1.0};
    const char *kp[1] = {"personalization"};
    int64_t kkp[1] = {MOJOLEARN_VALUE_NUMBERS};
    double np[1] = {0};
    int64_t ip[1] = {3};
    const double *up[1] = {three};
    OK(p3g_new(est, 1, kp, kkp, np, ip, NULL, up, &family, &state));
    REFUSED(p3g_fit_dense(family, state, &g, 0, NULL), "PageRank personalization of length 3 on 5 nodes");
    EXPECT_TEXT("personalization must be n non-negative values, not all zero");
    OK(mojolearn_member_free(family, state));
    /* a personalization toward node 0 on the star: the scores still sum to one, node 0 first */
    p3g_star_graph(&g, 5);
    const double toward[5] = {4.0, 1.0, 1.0, 1.0, 1.0};
    const double *ut[1] = {toward};
    int64_t it5[1] = {5};
    OK(p3g_new(est, 1, kp, kkp, np, it5, NULL, ut, &family, &state));
    OK(p3g_fit_csr(family, state, &g, 0, NULL));
    OK(mojolearn_estimator_attribute(est, state, "pagerank_", rank, (int64_t)sizeof rank, -1, &r, &c, &t));
    double sum = 0.0;
    for (int i = 0; i < 5; i++) sum += rank[i];
    CHECK(fabs(sum - 1.0) <= 1e-5 && rank[0] > rank[1], "PageRank personalized star: sum %.9g, scores %.9g %.9g", sum,
          (double)rank[0], (double)rank[1]);
    OK(mojolearn_member_free(family, state));
    /* max_iter=1 on the star does not converge: neighbors/neighbors_graph_run.mojo:216-219 with max_iter's text */
    const char *ki[1] = {"max_iter"};
    int64_t kki[1] = {MOJOLEARN_VALUE_INT};
    double ni[1] = {1};
    int64_t ii[1] = {1};
    OK(p3g_new(est, 1, ki, kki, ni, ii, NULL, NULL, &family, &state));
    REFUSED(p3g_fit_dense(family, state, &g, 0, NULL), "PageRank max_iter=1 on a star");
    EXPECT_TEXT("RuntimeError: PageRank: power iteration failed to converge within 1 iterations");
    OK(mojolearn_member_free(family, state));
    /* max_iter=1.5: the door runs int(1.5) = 1 iteration and names str(max_iter) as given
       (bindings/xneighbors_public_door.mojo:2618, :2656 family_str) */
    int64_t kkf[1] = {MOJOLEARN_VALUE_FLOAT};
    double nf[1] = {1.5};
    int64_t if0[1] = {0};
    OK(p3g_new(est, 1, ki, kkf, nf, if0, NULL, NULL, &family, &state));
    REFUSED(p3g_fit_dense(family, state, &g, 0, NULL), "PageRank max_iter=1.5 on a star");
    EXPECT_TEXT("RuntimeError: PageRank: power iteration failed to converge within 1.5 iterations");
    OK(mojolearn_member_free(family, state));
    /* personalization given as text: the sequence reader's words (bindings/sequential_inputs_door.mojo:170-171) */
    int64_t kkt[1] = {MOJOLEARN_VALUE_TEXT};
    const char *tt[1] = {"abc"};
    REFUSED(p3g_new(est, 1, kp, kkt, np, if0, tt, NULL, &family, &state) == 0
                ? p3g_fit_dense(family, state, &g, 0, NULL) : 1,
            "PageRank personalization='abc'");
    EXPECT_TEXT("TypeError: inputs must contain numeric scalars");
    if (state) OK(mojolearn_member_free(family, state));
}

/* ---- PAGA */
static void p3g_paga(void) {
    const char *est = "PAGA";
    static p3g_graph g;
    p3g_cliques_graph(&g);
    int32_t groups[P3G_N];
    int64_t groups64[P3G_N];
    for (int i = 0; i < P3G_N; i++) {
        groups[i] = i < 8 ? 0 : 1;
        groups64[i] = groups[i];
    }
    /* the third form (audit-p3-n-graph): the same graph one-based, int32 offsets, int64 columns and no values (PAGA
       never reads them: the door's `_csr_of`), with the groups as floats truncated toward zero by Array.astype's rule
       (bindings/xneighbors_public_door.mojo:2971 admit_typed(labels, '<i4')): 0.5 -> 0, 1.75 -> 1, the same groups */
    int32_t one_ptr[P3G_N + 1];
    int64_t one_idx[P3G_CAP];
    float groups_f[P3G_N];
    for (int i = 0; i <= P3G_N; i++) one_ptr[i] = (int32_t)g.indptr[i] + 1;
    for (int64_t e = 0; e < g.nnz; e++) one_idx[e] = (int64_t)g.indices[e] + 1;
    for (int i = 0; i < P3G_N; i++) groups_f[i] = i < 8 ? 0.5f : 1.75f;
    int64_t one_based[12];
    p3g_descriptor(one_based, P3G_N, g.nnz, NULL, MOJOLEARN_DTYPE_F32, one_idx, MOJOLEARN_DTYPE_I64, one_ptr,
                   MOJOLEARN_DTYPE_I32, MOJOLEARN_SPARSE_ONE_BASED);
    int64_t family = -1, state = 0;
    OK(p3g_new(est, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    float conn_bytes[3][2];
    for (int form = 0; form < 3; form++) {
        if (form == 0)
            OK(p3g_fit(family, state, g.dense, P3G_N, P3G_N, MOJOLEARN_DTYPE_F32, groups, MOJOLEARN_DTYPE_I32, 0, NULL));
        else if (form == 1)
            OK(p3g_fit(family, state, g.words, P3G_N, P3G_N, MOJOLEARN_LAYOUT_SPARSE, groups64, MOJOLEARN_DTYPE_I64, 0,
                       NULL));
        else
            OK(p3g_fit(family, state, one_based, P3G_N, P3G_N, MOJOLEARN_LAYOUT_SPARSE, groups_f, MOJOLEARN_DTYPE_F32,
                       0, NULL));
        CHECK(attr_i64(est, state, "n_groups_") == 2, "PAGA: n_groups_ (expected 2)");
        int32_t sizes[2] = {0, 0};
        int64_t r = 0, c = 0, t = -1;
        OK(mojolearn_estimator_attribute(est, state, "group_sizes_", sizes, (int64_t)sizeof sizes, -1, &r, &c, &t));
        CHECK(sizes[0] == 8 && sizes[1] == 8, "PAGA: group_sizes_ %d %d (expected 8 8)", sizes[0], sizes[1]);
        const char *names[2] = {"connectivities_", "connectivities_tree_"};
        for (int a = 0; a < 2; a++) {
            int64_t items = -1;
            OK(mojolearn_estimator_attribute_items(est, state, names[a], &items));
            CHECK(items == 3, "PAGA.%s has %lld items (expected indptr, indices, data)", names[a], (long long)items);
            int32_t indptr[3] = {-1, -1, -1}, indices[2] = {-1, -1};
            float data[2] = {0.0f, 0.0f};
            OK(mojolearn_estimator_attribute_item(est, state, names[a], 0, indptr, (int64_t)sizeof indptr, -1, &r, &c,
                                                  &t));
            CHECK(r * c == 3 && indptr[0] == 0 && indptr[1] == 1 && indptr[2] == 2,
                  "PAGA.%s indptr (expected 0 1 2: one connection a row, the diagonal empty)", names[a]);
            OK(mojolearn_estimator_attribute_item(est, state, names[a], 1, indices, (int64_t)sizeof indices, -1, &r, &c,
                                                  &t));
            CHECK(indices[0] == 1 && indices[1] == 0, "PAGA.%s indices %d %d (expected 1 0)", names[a], indices[0],
                  indices[1]);
            OK(mojolearn_estimator_attribute_item(est, state, names[a], 2, data, (int64_t)sizeof data, -1, &r, &c, &t));
            CHECK(data[0] == data[1] && data[0] > 0.0f && data[0] <= 1.0f, "PAGA.%s data %g %g (symmetric, in (0, 1])",
                  names[a], (double)data[0], (double)data[1]);
            conn_bytes[form][a] = data[0];
        }
    }
    /* the dense and the two CSR forms (int32, int64 and float groups) are the same graph: the same connectivity */
    CHECK(conn_bytes[0][0] == conn_bytes[1][0] && conn_bytes[0][1] == conn_bytes[1][1]
              && conn_bytes[0][0] == conn_bytes[2][0] && conn_bytes[0][1] == conn_bytes[2][1],
          "PAGA: the dense and CSR forms of one graph give two connectivities");
    /* a NaN group: Array.astype's refusal (core/admitted_convert.mojo:124-125, Python's words) */
    groups_f[3] = NAN;
    REFUSED(p3g_fit(family, state, g.dense, P3G_N, P3G_N, MOJOLEARN_DTYPE_F32, groups_f, MOJOLEARN_DTYPE_F32, 0, NULL),
            "PAGA with a NaN group");
    EXPECT_TEXT("cannot convert float NaN to integer");
    /* one node: the door's size check (neighbors/neighbors_graph_run.mojo:469-473) inside the Python lifecycle's
       wrapper of a one-row fit (bindings/neighbors_public_lifecycle_pyapi_door.mojo:414-416: not one of the six
       excluded classes, rows 1), so its words carry the wrapper's prefix */
    const float one_node[1] = {0.0f};
    const int32_t one_group[1] = {0};
    REFUSED(p3g_fit(family, state, one_node, 1, 1, MOJOLEARN_DTYPE_F32, one_group, MOJOLEARN_DTYPE_I32, 0, NULL),
            "PAGA on one node");
    EXPECT_TEXT("ValueError: PAGA cannot be fit on n_samples=1: ValueError: PAGA needs a graph of at least 2 nodes, "
                "got 1");
    /* fit without y: Python's argument binding (PAGA.fit(self, A, y)) */
    REFUSED(p3g_fit(family, state, g.dense, P3G_N, P3G_N, MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL), "PAGA.fit without y");
    EXPECT_TEXT("TypeError: PAGA.fit() missing 1 required positional argument: 'y'");
    OK(mojolearn_member_free(family, state));
    /* model='v1.3': bindings/xneighbors_public_door.mojo:2958-2960 */
    const char *km[1] = {"model"};
    int64_t kkm[1] = {MOJOLEARN_VALUE_TEXT};
    double nm[1] = {0};
    int64_t im[1] = {0};
    const char *tm[1] = {"v1.3"};
    OK(p3g_new(est, 1, km, kkm, nm, im, tm, NULL, &family, &state));
    REFUSED(p3g_fit(family, state, g.dense, P3G_N, P3G_N, MOJOLEARN_DTYPE_F32, groups, MOJOLEARN_DTYPE_I32, 0, NULL),
            "PAGA model='v1.3'");
    EXPECT_TEXT("ValueError: PAGA: model must be 'v1.2', got 'v1.3'");
    OK(mojolearn_member_free(family, state));
}

/* ---- PhenoGraph */
static void p3g_phenograph_check(const char *what, int64_t state) {
    const char *est = "PhenoGraph";
    enum { N = 12 };
    int32_t labels[N];
    int64_t count = p3g_labels(est, state, labels, N);
    CHECK(count == N, "%s: labels_ has %lld values", what, (long long)count);
    int64_t communities = attr_i64(est, state, "n_communities_");
    CHECK(communities >= 2, "%s: n_communities_ %lld (two blobs: at least 2)", what, (long long)communities);
    for (int i = 0; i < N; i++) {
        CHECK(labels[i] >= -1 && labels[i] < communities, "%s: label %d outside [-1, %lld)", what, labels[i],
              (long long)communities);
        for (int j = 0; j < N; j++)
            if ((i < 6) != (j < 6) && labels[i] >= 0)
                CHECK(labels[i] != labels[j], "%s: rows %d and %d of two blobs share community %d", what, i, j,
                      labels[i]);
    }
    CHECK(isfinite(p3g_f64(est, state, "Q_")), "%s: Q_ is not finite", what);
    CHECK(attr_i64(est, state, "n_iterations_") >= 1, "%s: n_iterations_ (expected >= 1)", what);
    int64_t items = -1, r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute_items(est, state, "graph_", &items));
    CHECK(items == 3, "%s: graph_ has %lld items (expected indptr, indices, data)", what, (long long)items);
    int32_t indptr[N + 1], indices[P3G_CAP];
    float data[P3G_CAP];
    OK(mojolearn_estimator_attribute_item(est, state, "graph_", 0, indptr, (int64_t)sizeof indptr, -1, &r, &c, &t));
    CHECK(r * c == N + 1 && t == MOJOLEARN_DTYPE_I32, "%s: graph_ indptr %lld values dtype %lld", what,
          (long long)(r * c), (long long)t);
    int64_t nnz = indptr[N];
    CHECK(indptr[0] == 0 && nnz > 0 && nnz <= P3G_CAP, "%s: graph_ nnz %lld", what, (long long)nnz);
    if (nnz <= 0 || nnz > P3G_CAP) return;
    OK(mojolearn_estimator_attribute_item(est, state, "graph_", 1, indices, nnz * 4, -1, &r, &c, &t));
    OK(mojolearn_estimator_attribute_item(est, state, "graph_", 2, data, nnz * 4, -1, &r, &c, &t));
    for (int i = 0; i < N; i++)
        for (int e = indptr[i]; e < indptr[i + 1]; e++) {
            int j = indices[e];
            CHECK(j >= 0 && j < N && (i < 6) == (j < 6), "%s: graph_ edge %d -> %d joins the blobs", what, i, j);
            if (e > indptr[i]) CHECK(indices[e] > indices[e - 1], "%s: graph_ row %d columns not ascending", what, i);
            int found = 0;
            if (j >= 0 && j < N)
                for (int f = indptr[j]; f < indptr[j + 1]; f++)
                    if (indices[f] == i) found = (data[f] == data[e]);
            CHECK(found, "%s: graph_ is not symmetric at (%d, %d)", what, i, j);
        }
}

static void p3g_phenograph(void) {
    const char *est = "PhenoGraph";
    enum { N = 12, D = 2 };
    float x[N * D];
    for (int i = 0; i < N; i++) {
        float base = i < 6 ? 0.0f : 10.0f;
        x[i * D] = base + 0.25f * (float)(i % 6);
        x[i * D + 1] = base + 0.125f * (float)((i * 5) % 6);
    }
    int64_t family = -1, state = 0;
    /* the default k=30 on 12 samples: neighbors/neighbors_graph_run.mojo:608-614 */
    OK(p3g_new(est, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    REFUSED(p3g_fit(family, state, x, N, D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL), "PhenoGraph k=30 on 12 samples");
    EXPECT_TEXT("ValueError: PhenoGraph: k must be smaller than the number of samples (12), got 30");
    OK(mojolearn_member_free(family, state));
    for (int algo = 0; algo < 2; algo++) {
        const char *k[3] = {"k", "min_cluster_size", "clustering_algo"};
        int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
        double nn[3] = {3, 1, 0};
        int64_t ii[3] = {3, 1, 0};
        const char *tt[3] = {NULL, NULL, algo ? "leiden" : "louvain"};
        OK(p3g_new(est, 3, k, kk, nn, ii, tt, NULL, &family, &state));
        OK(p3g_fit(family, state, x, N, D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL));
        p3g_phenograph_check(algo ? "PhenoGraph leiden" : "PhenoGraph louvain", state);
        int32_t first[N], again[N], fp[N];
        p3g_labels(est, state, first, N);
        double q = p3g_f64(est, state, "Q_");
        /* fit_predict: labels_ written to dst; two equal fits, equal bytes */
        OK(p3g_fit(family, state, x, N, D, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_OP_PREDICT, fp));
        p3g_labels(est, state, again, N);
        CHECK(memcmp(first, again, sizeof first) == 0 && memcmp(first, fp, sizeof first) == 0
                  && p3g_f64(est, state, "Q_") == q,
              "PhenoGraph (%s): two equal fits differ, or fit_predict is not labels_", algo ? "leiden" : "louvain");
        OK(mojolearn_member_free(family, state));
    }
    /* clustering_algo='bogus': neighbors/neighbors_graph_run.mojo:580-586 */
    const char *kb[1] = {"clustering_algo"};
    int64_t kkb[1] = {MOJOLEARN_VALUE_TEXT};
    double nb[1] = {0};
    int64_t ib[1] = {0};
    const char *tb[1] = {"bogus"};
    OK(p3g_new(est, 1, kb, kkb, nb, ib, tb, NULL, &family, &state));
    REFUSED(p3g_fit(family, state, x, N, D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL), "PhenoGraph clustering_algo='bogus'");
    EXPECT_TEXT("ValueError: PhenoGraph: clustering_algo must be 'louvain' or 'leiden', got 'bogus'");
    OK(mojolearn_member_free(family, state));
    /* jaccard=False: bindings/xneighbors_public_door.mojo:3071-3073 */
    const char *kj[1] = {"jaccard"};
    int64_t kkj[1] = {MOJOLEARN_VALUE_BOOL};
    double nj[1] = {0};
    int64_t ij[1] = {0};
    OK(p3g_new(est, 1, kj, kkj, nj, ij, NULL, NULL, &family, &state));
    REFUSED(p3g_fit(family, state, x, N, D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL), "PhenoGraph jaccard=False");
    EXPECT_TEXT("ValueError: PhenoGraph: jaccard=False (phenograph's Gaussian kernel weights) is not supported; the "
                "edge weights are the Jaccard indices of the neighbor lists");
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3graph(void) {
    p3g_louvain();
    p3g_leiden();
    p3g_pagerank();
    p3g_paga();
    p3g_phenograph();
}

#endif /* MOJOLEARN_SMOKE_P3GRAPH_H */

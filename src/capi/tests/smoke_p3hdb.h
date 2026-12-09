/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3hdb.h: HDBSCAN THROUGH C (lane M-HDB, pass 3 wave 1, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 2.1,
 * 2.3 and the HDBX row: the estimator, its fitted attributes, and the module functions approximate_predict,
 * membership_vector and all_points_membership_vectors as its query methods). Included by capi/tests/capi_smoke.c
 * AFTER its macros (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and conformance.h, called as `smoke_p3hdb();` (the
 * wiring lane adds the include, the part name `p3hdb` and the call). Every state is made with the library's default
 * device, so the smoke linked against a GPU library runs every case on that GPU (and its query snapshots).
 *
 * The fixture is the conformance fixture (12 rows x 3: two groups of six around 0 and 10). Expectations are
 * properties, no stored numbers: HDBSCAN(min_cluster_size=4, min_samples=3, prediction_data=True) finds exactly the
 * two groups (a group of six cannot hold two clusters of at least four, and the root is not selectable without
 * allow_single_cluster), labels_ / fit_predict agree, probabilities in [0, 1], approximate_predict of the training
 * rows returns their own labels, every membership row (membership_vector of the training rows, and
 * all_points_membership_vectors with a batch of 5, which the result does not depend on) lies in [0, 1] and sums to at
 * most 1. Two fits of one library give the same bytes
 * of labels_, core_distances_ and probabilities_ (the bits rule within a column). Refusal texts are the Python door's
 * (file:line at each case). Audit lane AUDIT-P3-M-HDB added the stored scikit-learn fixture
 * (checks/oracle_fixtures/cluster/HDBSCAN.oracle, `p3hdb_oracle`), the empty-points, other-device, unfitted
 * membership and y-length refusals, and approximate_predict after the membership queries (the one snapshot).
 */
#ifndef MOJOLEARN_SMOKE_P3HDB_H
#define MOJOLEARN_SMOKE_P3HDB_H

#define P3HDB_ROWS MOJOLEARN_CONFORMANCE_ROWS
#define P3HDB_COLS MOJOLEARN_CONFORMANCE_COLS

/* HDBSCAN(min_cluster_size=4, min_samples=3, prediction_data=<pd>, cluster_selection_method=<method>) */
static int64_t p3hdb_new(int pd, const char *method, int64_t *family, int64_t *state) {
    const char *keys[4] = {"min_cluster_size", "min_samples", "prediction_data", "cluster_selection_method"};
    int64_t kinds[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_TEXT};
    double numbers[4] = {4, 3, pd ? 1.0 : 0.0, 0};
    const char *texts[4] = {NULL, NULL, NULL, method};
    return mojolearn_estimator_new_named("HDBSCAN", 4, keys, kinds, numbers, NULL, texts, NULL, family, state);
}

static int64_t p3hdb_fit(int64_t family, int64_t state, const float *x, int32_t *labels) {
    return mojolearn_member_fit(family, state, x, P3HDB_ROWS, P3HDB_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                                labels ? MOJOLEARN_OP_PREDICT : 0, labels, labels ? P3HDB_ROWS : 0, labels ? 1 : 0,
                                MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* a rank-1 attribute of `n` elements of `dtype` (4-byte), copied as stored */
static void p3hdb_vector(int64_t state, const char *attribute, void *dst, int64_t dtype) {
    int64_t rows = 0, cols = 0, got = -1;
    OK(mojolearn_estimator_attribute("HDBSCAN", state, attribute, NULL, 0, -1, &rows, &cols, &got));
    CHECK(rows * cols == P3HDB_ROWS && got == dtype, "HDBSCAN.%s: %lld x %lld of dtype %lld", attribute,
          (long long)rows, (long long)cols, (long long)got);
    OK(mojolearn_estimator_attribute("HDBSCAN", state, attribute, dst, P3HDB_ROWS * 4, -1, &rows, &cols, &got));
}

static int64_t p3hdb_scalar(int64_t state, const char *attribute) {
    int64_t v = -1, rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_estimator_attribute("HDBSCAN", state, attribute, &v, sizeof v, MOJOLEARN_DTYPE_I64, &rows, &cols,
                                     &dtype));
    return v;
}

/* the query word a call passes as its flags (mojolearn_estimator_method's *query + 1; 0 none) */
static int64_t p3hdb_flags(const char *method) {
    int64_t query = -1;
    OK(mojolearn_estimator_method("HDBSCAN", method, 0, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &query));
    return query >= 0 ? query + 1 : 0;
}

/* membership_vector(points, batch_size) or all_points_membership_vectors(batch_size) (x NULL) into dst rows x k */
static int64_t p3hdb_membership(int64_t state, const float *x, int64_t rows, int64_t k, float *dst, int64_t batch) {
    const char *method = x ? "membership_vector" : "all_points_membership_vectors";
    const char *keys[1] = {"batch_size"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {(double)batch};
    void *dsts[1] = {dst};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {rows, k};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    return mojolearn_member_call_named(MOJOLEARN_FAMILY_HDBSCAN, state, MOJOLEARN_OP_TRANSFORM, x, x ? rows : 0,
                                       x ? P3HDB_COLS : 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                       0, MOJOLEARN_DTYPE_F32, 1, keys, kinds, numbers, NULL, NULL, NULL, NULL, 0,
                                       NULL, NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes, dtypes,
                                       p3hdb_flags(method), NULL, NULL);
}

/* every row's sum at most 1 (a membership row: soft_clustering's normalized, scaled form; each value's [0, 1] is the
   member case csmoke_b.p3hdb_leaf_fit_and_queries) */
static void p3hdb_rows_unit(const char *what, const float *v, int64_t rows, int64_t k) {
    for (int64_t i = 0; i < rows; i++) {
        double sum = 0.0;
        for (int64_t j = 0; j < k; j++) sum += v[i * k + j];
        CHECK(sum <= 1.0 + 1e-5, "%s row %lld sums to %g", what, (long long)i, sum);
    }
}

/* THE STORED FIXTURE (audit lane AUDIT-P3-M-HDB): checks/oracle_fixtures/cluster/HDBSCAN.oracle case mcs5_msNone,
 * scikit-learn 1.9.1 sklearn.cluster.HDBSCAN(min_cluster_size=5, min_samples=None) on 92 x 2 float32 points (three
 * separated blobs and two far outliers; tools/oracle/gen_cluster.py `gen_hdbscan`). The three strings are the
 * fixture's lines 14-16 copied verbatim after their headers: "in 184 0", then each "out 92 1 plain" line's
 * [rtol, atol, values] (float64 bit patterns as signed integers; X float32 bit patterns). The fixture's own rule
 * ("why"): labels canonical (each cluster numbered by its first row, noise -1) and exact; probabilities
 * |got - want| <= atol + rtol |want| (rtol 1e-4, atol 1e-5: float32 core distances).
 * Lane sfix-geo: the fixture gave scikit-learn the SAME min_samples, but scikit-learn's counts the point itself and
 * ours (cuML's, the docstring's core_distances_) does not, so every probability came from a core distance one
 * neighbour apart (75 cells off). tools/oracle/gen_cluster.py `gen_hdbscan` now fits scikit-learn with min_samples =
 * (ours or min_cluster_size) + 1; the two strings below are re-copied from the regenerated fixture's lines 15-16 (RUN
 * OWED: they are the old fixture's until then, and this case fails until they are). */
#define P3HDB_ORACLE_ROWS 92
static const char P3HDB_ORACLE_X[] =
    "1042381512 3204011910 1023805856 1093639221 1034929004 1053069743 1015401497 1056965899 3205655416 3210444593 1092381457 3205010132 1091003573 3207311411 1093985469 1055279364 1055644301 1093445936 3193597751 1059630186 3209978498 1055060705 1055612367 1092376243 3204889170 1092698822 3213987071 1061164251 1023299104 1059223188 1057842787 1092973009 1057757699 3211366760 3203892524 1092582025 3175334222 1093567535 1094124574 3199042419 3212141464 3209069691 1092746839 3208540352 1066703098 1092320814 1093002284 3207154242 1063433345 1062784932 1092482593 1070539345 3204601164 1092810036 1062012849 3206307194 1093655257 3207781880 1061729924 3216051748 1065530125 1062991820 1092409196 3204860501 1059150766 3203926150 3190765828 1091344738 1092275672 3200857515 3192781992 1058905892 1093276344 3214635816 3205238733 1076122864 1052807486 3206026100 1045288070 3190530819 1093432717 1041075321 1052827656 1048809839 3193387588 1093232991 3209385546 1092895982 1093521828 1046630582 3208483437 1092799769 1094309749 3214994758 3196134626 1091499711 1093277957 1052164563 1065453718 1093686062 1065114229 1093304066 1092993160 1055834939 1091065225 1010543871 1093102417 1051058395 1092946544 3211278908 3188852494 1059520869 1093107444 1059971614 3201663461 1093330424 1054065196 1064955887 3206948972 1036046612 1021789247 3196649012 1093389587 3184493842 1071525949 1093094637 1063852259 1065992757 1093461931 3208058734 1049583835 1047287918 3207722852 1092959195 1092999255 1060136590 1033725161 1092954363 1059330081 1092777423 1063564162 1092987094 3196679800 1093747553 1092537403 3204465536 1093047925 1040749868 3214654175 1064716924 1060829319 1092365436 3182869540 1092674008 1092732008 1061195573 3212760491 1031994621 3205469366 1093758942 3205873043 1093133065 1091702286 1066561145 1094399275 3185685892 1016105558 1066391991 1093488868 3208636240 3205908616 1091520458 1060995298 1092696919 1058379583 1093487113 1034767603 3198517072 1093279090 3199689465 1106247680 1106247680 3251109888 1101004800";
static const char P3HDB_ORACLE_LABELS[] =
    "0 0 0 4607182418800017408 0 0 0 4611686018427387904 4611686018427387904 4611686018427387904 4607182418800017408 0 0 4607182418800017408 4607182418800017408 0 0 4607182418800017408 0 4607182418800017408 4607182418800017408 4611686018427387904 0 4611686018427387904 4607182418800017408 4611686018427387904 0 4611686018427387904 4607182418800017408 0 4611686018427387904 0 0 4611686018427387904 0 4607182418800017408 4611686018427387904 0 4611686018427387904 0 0 0 4611686018427387904 0 4607182418800017408 4607182418800017408 4611686018427387904 4607182418800017408 4611686018427387904 4607182418800017408 4611686018427387904 4607182418800017408 4607182418800017408 4611686018427387904 4611686018427387904 4611686018427387904 4611686018427387904 0 4611686018427387904 4607182418800017408 0 0 0 4611686018427387904 4607182418800017408 0 4611686018427387904 0 4607182418800017408 4611686018427387904 4607182418800017408 4607182418800017408 4607182418800017408 4607182418800017408 4611686018427387904 4611686018427387904 0 4607182418800017408 4607182418800017408 4611686018427387904 0 4607182418800017408 4607182418800017408 4611686018427387904 4611686018427387904 0 4611686018427387904 4607182418800017408 4607182418800017408 4607182418800017408 0 4611686018427387904 -4616189618054758400 -4616189618054758400";
static const char P3HDB_ORACLE_PROBS[] =
    "4547007122018943789 4532020583610935537 4605179082808145743 4603712357351716721 4607182418800017408 4607182418800017408 4600632510332764015 4603632727633232363 4598147184004439574 4602023220006678586 4603664544653820336 4606353058697077631 4603273735147936772 4602991513458348068 4607182418800017408 4600830185172772406 4607182418800017408 4603664544653820336 4603935628598724893 4605306636024775741 4603882992383847555 4602604508590270781 4599516435165293263 4604858362098424487 4602137414027547560 4604858362098424487 4601364261978943209 4598958148402760325 4607182418800017408 4602581504854958723 4603474003663973847 4599749260901423628 4600510922620120450 4603855950463784417 4604402743691891313 4598357962132221009 4602568720599655390 4607182418800017408 4603424354592298359 4596026832607839945 4605179082808145743 4605179082808145743 4607182418800017408 4604665329838328579 4604684808382256606 4607182418800017408 4605355650203101104 4607182418800017408 4600373616628436521 4598932045802016292 4607182418800017408 4600924661710968008 4603664544653820336 4607182418800017408 4598430372911914854 4607182418800017408 4604289338912589227 4607182418800017408 4607182418800017408 4605045680916459402 4603545889131054593 4602488404968619941 4604125916379230467 4605201316337576113 4599259383488260003 4600467607124006903 4604439929849340141 4605179082808145743 4607182418800017408 4605946246412651708 4603153631460492231 4603664544653820336 4603413587303650554 4604198601393423070 4604858362098424487 4606407025374459622 4600011831489325440 4603085860187524859 4603620517779089715 4603232171778600845 4600856208589126432 4603099563260753548 4606586229207225261 4598376251948869897 4600596756595946130 4604181226954558485 4604693986689190424 4598601799748783196 4603664544653820336 4603413587303650554 4604014778338357458 4604858362098424487 0 0";

/* `count` float64 words from a string of their bit patterns (signed decimal); returns how many were read */
static int64_t p3hdb_f64_bits(const char *text, double *dst, int64_t count) {
    int64_t got = 0;
    char *end = NULL;
    while (got < count) {
        long long bits = strtoll(text, &end, 10);
        if (end == text) break;
        memcpy(&dst[got++], &bits, sizeof bits);
        text = end;
    }
    return got;
}

static void p3hdb_oracle(void) {
    float x[P3HDB_ORACLE_ROWS * 2];
    double want_labels[P3HDB_ORACLE_ROWS + 2], want_probs[P3HDB_ORACLE_ROWS + 2];
    int64_t words = 0;
    const char *text = P3HDB_ORACLE_X;
    char *end = NULL;
    while (words < P3HDB_ORACLE_ROWS * 2) {
        unsigned long word = strtoul(text, &end, 10);
        if (end == text) break;
        uint32_t w32 = (uint32_t)word;
        memcpy(&x[words++], &w32, sizeof w32);
        text = end;
    }
    CHECK(words == P3HDB_ORACLE_ROWS * 2, "HDBSCAN oracle X: %lld words read (want 184)", (long long)words);
    CHECK(p3hdb_f64_bits(P3HDB_ORACLE_LABELS, want_labels, P3HDB_ORACLE_ROWS + 2) == P3HDB_ORACLE_ROWS + 2,
          "HDBSCAN oracle labels: want rtol, atol and 92 words");
    CHECK(p3hdb_f64_bits(P3HDB_ORACLE_PROBS, want_probs, P3HDB_ORACLE_ROWS + 2) == P3HDB_ORACLE_ROWS + 2,
          "HDBSCAN oracle probabilities: want rtol, atol and 92 words");
    if (words != P3HDB_ORACLE_ROWS * 2) return;
    const char *keys[1] = {"min_cluster_size"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {5};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named("HDBSCAN", 1, keys, kinds, numbers, NULL, NULL, NULL, &family, &state));
    if (state == 0) return;
    int32_t got[P3HDB_ORACLE_ROWS];
    float probs[P3HDB_ORACLE_ROWS];
    OK(mojolearn_member_fit(family, state, x, P3HDB_ORACLE_ROWS, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                            MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_PREDICT, got,
                            P3HDB_ORACLE_ROWS, 1, MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_estimator_attribute("HDBSCAN", state, "probabilities_", probs, sizeof probs, -1, &rows, &cols,
                                     &dtype));
    /* the fixture's canonical numbering: each cluster by its first row in index order, noise -1 */
    int32_t seen[P3HDB_ORACLE_ROWS];
    int32_t clusters = 0;
    for (int i = 0; i < P3HDB_ORACLE_ROWS; i++) {
        int32_t canonical = -1;
        if (got[i] >= 0) {
            int32_t j = 0;
            while (j < clusters && seen[j] != got[i]) j++;
            if (j == clusters) seen[clusters++] = got[i];
            canonical = j;
        }
        CHECK((double)canonical == want_labels[2 + i], "HDBSCAN oracle label[%d]: %d (canonical), scikit-learn %g", i,
              canonical, want_labels[2 + i]);
        double w = want_probs[2 + i];
        CHECK(fabs((double)probs[i] - w) <= want_probs[1] + want_probs[0] * fabs(w),
              "HDBSCAN oracle probabilities_[%d]: %.9g, scikit-learn %.9g", i, (double)probs[i], w);
    }
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3hdb(void) {
    const float *fx = MOJOLEARN_CONFORMANCE_X;
    int64_t family = -1, state = 0;
    int32_t fitted[P3HDB_ROWS], labels[P3HDB_ROWS];

    /* lane csmoke2-b: fit_predict = labels_, the attributes' dtypes / ranges / counts, approximate_predict's labels and
     * strengths, device='tpu', the membership values in [0, 1], batch_size=0, 2-column and empty points, the snapshot
     * after the membership queries, a short y, the second fit's same bytes, the column's own and other device, no
     * prediction data, the unfitted queries, cluster_selection_method='bogus' and one row are the member cases
     * csmoke_b.p3hdb_*. What stays here: the two groups split with one label each and n_outliers_ the count of noise
     * labels (FORM NEEDED RELATION), each membership row summing to at most 1 (FORM NEEDED ROW-AT-MOST), the handle
     * family, and the stored scikit-learn fixture (FORM NEEDED BITS / CANONICAL) */
    OK(p3hdb_new(1, "leaf", &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_HDBSCAN, "HDBSCAN's family %lld", (long long)family);
    if (state == 0) return;
    OK(p3hdb_fit(family, state, fx, fitted));
    p3hdb_vector(state, "labels_", labels, MOJOLEARN_DTYPE_I32);
    int64_t k = p3hdb_scalar(state, "n_clusters_");
    int64_t outliers = p3hdb_scalar(state, "n_outliers_");
    int64_t noise = 0;
    for (int i = 0; i < P3HDB_ROWS; i++)
        if (labels[i] < 0) noise++;
    CHECK(outliers == noise, "n_outliers_ %lld, labels_ holds %lld noise points", (long long)outliers,
          (long long)noise);
    CHECK(labels[0] >= 0 && labels[6] >= 0 && labels[0] != labels[6], "the two groups split (%d, %d)", labels[0],
          labels[6]);
    for (int i = 1; i < 6; i++) {
        CHECK(labels[i] == labels[0] && labels[6 + i] == labels[6], "group label of rows %d / %d", i, 6 + i);
    }
    /* membership_vector of the training rows and all_points_membership_vectors: unit rows */
    if (k == 2) {
        float soft[P3HDB_ROWS * 2], all[P3HDB_ROWS * 2];
        OK(p3hdb_membership(state, fx, P3HDB_ROWS, 2, soft, 4096));
        OK(p3hdb_membership(state, NULL, P3HDB_ROWS, 2, all, 5));
        p3hdb_rows_unit("membership_vector", soft, P3HDB_ROWS, 2);
        p3hdb_rows_unit("all_points_membership_vectors", all, P3HDB_ROWS, 2);
    }
    OK(mojolearn_member_free(family, state));
    /* the stored scikit-learn fixture (audit lane AUDIT-P3-M-HDB) */
    p3hdb_oracle();
}

#endif /* MOJOLEARN_SMOKE_P3HDB_H */

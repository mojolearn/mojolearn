/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3save.h: MODEL FILES THROUGH C (lane P3-S1 SAVE-LOAD, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md section
 * 6, the row's deciding test). Included by capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, REFUSED, last_error)
 * and called as `smoke_p3save();` from main (part "save").
 *
 * For every estimator of the fixture table: the file the EXISTING PYTHON PACKAGE saved (capi/tests/fixtures/archives/
 * <Estimator>.npz, written once by tools/ops/gen_archive_fixtures.py, committed) is
 *   1. named by mojolearn_model_format (its tag, the table's),
 *   2. loaded by mojolearn_model_load and run on the fixture's X with the fixture's method: its output equals the
 *      saved model's own output in Python, element for element (<Estimator>.expect: the X and the expected values,
 *      written by the same script; exact: the same column's bits, `identical`),
 *   3. saved again by mojolearn_model_save: the bytes equal the Python file's bytes (one writer), and
 *   4. loaded from those bytes again: the fitted digest is the loaded state's (save -> load keeps the digest; an
 *      estimator whose digest the schema does not describe yet is refused in its words on both states alike).
 * A format the library does not serve yet is refused by mojolearn_model_load in its words ("... not read or written
 * through the C library yet" / "... has no C state yet"), checked on a file of that format when the script wrote one.
 *
 * The fixture directory: $MOJOLEARN_ARCHIVE_FIXTURES, else capi/tests/fixtures/archives (the smoke runs from the
 * repository root, tools/ops/capi_smoke.sh). A missing .npz fixture SKIPS its case with a printed reason (lane
 * SFIX-CORE: the archives are not in the tree until the orchestrator writes them); a present .npz without its .expect
 * still fails.
 */
#ifndef MOJOLEARN_SMOKE_P3SAVE_H
#define MOJOLEARN_SMOKE_P3SAVE_H

typedef struct {
    const char *estimator;
    const char *tag;
    int same_bytes; /* 1: save(load(file)) is the file's bytes */
} p3save_case;

/* The estimators whose files the C library reads and writes (core/archive_member_entry.mojo). */
static const p3save_case P3SAVE_CASES[] = {
    {"KMeans", "mojolearn-kmeans-1", 1},
    {"StandardScaler", "mojolearn-scaler-1", 1},
    {"MinMaxScaler", "mojolearn-scaler-1", 1},
    {"LinearRegression", "mojolearn-linear-2", 1},
    {"Ridge", "mojolearn-linear-2", 1},
    {"ElasticNet", "mojolearn-cd-1", 1},
    {"Lasso", "mojolearn-cd-1", 1},
    {"LogisticRegression", "mojolearn-logistic-1", 1},
    {"Cholesky", "mojolearn-cholesky-1", 1},
    {"PCA", "mojolearn-pca-1", 1},
    {"TruncatedSVD", "mojolearn-tsvd-1", 1},
    {"KernelRidge", "mojolearn-kernel-ridge-1", 1},
    {"Nystroem", "mojolearn-nystroem-1", 1},
    {"RBFSampler", "mojolearn-rbf-sampler-1", 1},
    {"RandomForestClassifier", "mojolearn-randomforest-1", 1},
    {"RandomForestRegressor", "mojolearn-randomforest-1", 1},
    {"DecisionTreeClassifier", "mojolearn-randomforest-1", 1},
    {"DecisionTreeRegressor", "mojolearn-randomforest-1", 1},
    {"ExtraTreesClassifier", "mojolearn-extratrees-1", 1},
    {"ExtraTreesRegressor", "mojolearn-extratrees-1", 1},
    {"IsolationForest", "mojolearn-iforest-2", 1},
    {"DBSCAN", "mojolearn-dbscan-1", 1},
    {"KernelDensity", "mojolearn-kde-1", 1},
    {"GaussianMixture", "mojolearn-gmm-1", 1},
    {"AgglomerativeClustering", "mojolearn-agglomerative-1", 1},
    {"SpectralClustering", "mojolearn-spectral-1", 1},
    {"NearestNeighbors", "mojolearn-knn-1", 1},
    {"KNeighborsClassifier", "mojolearn-knn-1", 1},
    {"KNeighborsRegressor", "mojolearn-knn-1", 1},
    /* lane AUDIT-P3-S1: core/archive_member_svm.mojo, core/archive_member_manifold.mojo (SVC_ovo: the fixture file of
     * a three-class one-vs-one SVC) */
    {"SVC", "mojolearn-svc-1", 1},
    {"SVC_ovo", "mojolearn-svc-1", 1},
    {"SVR", "mojolearn-svr-1", 1},
    {"UMAP", "mojolearn-umap-1", 1},
};

/* Files of formats the library refuses in words (their estimator's file is the owed work named in the refusal). */
static const p3save_case P3SAVE_REFUSED[] = {
    {"GaussianProcessRegressor", "mojolearn-gp-1", 0},
    {"GaussianProcessClassifier", "mojolearn.gpc.v1", 0},
};

/* An attribute the file does not hold: the loaded state refuses it in Python's words (the loaded Python model has no
 * such attribute: bindings/host_archive_native_door.mojo, the class's load). The estimator is the fixture's class. */
typedef struct {
    const char *fixture;
    const char *estimator;
    const char *attribute;
} p3save_absent;

static const p3save_absent P3SAVE_ABSENT[] = {
    {"LogisticRegression", "LogisticRegression", "n_iter_"},
    {"LogisticRegression", "LogisticRegression", "objective_"},
    {"TruncatedSVD", "TruncatedSVD", "explained_variance_"},
    {"AgglomerativeClustering", "AgglomerativeClustering", "n_boruvka_rounds_"},
    {"SpectralClustering", "SpectralClustering", "embedding_"},
    {"RandomForestClassifier", "RandomForestClassifier", "feature_importances_"},
    {"UMAP", "UMAP", "a_"},
};

static const char *p3save_dir(void) {
    const char *dir = getenv("MOJOLEARN_ARCHIVE_FIXTURES");
    return dir && *dir ? dir : "src/capi/tests/fixtures/archives";
}

/* Lane SFIX-CORE: a fixture file that is not there SKIPS its case with the reason printed (never a FAIL, never a
 * silent pass): the archives are written by the orchestrator once, with the existing Python package installed
 * (RUN OWED: python3 tools/ops/gen_archive_fixtures.py --out capi/tests/fixtures/archives --workers 4), and are not in
 * the tree yet. The count of skips is printed at the part's end, so a run with no fixtures is visible as such. */
static int p3save_skipped = 0;

static void p3save_skip(const char *name, const char *suffix) {
    p3save_skipped++;
    printf("capi_smoke: SKIP save %s: fixture %s/%s%s is absent (written by tools/ops/gen_archive_fixtures.py with "
           "the existing Python package installed)\n", name, p3save_dir(), name, suffix);
}

/* The whole file `<dir>/<name><suffix>` in a malloc'ed buffer (*length its bytes), NULL when it cannot be read. */
static unsigned char *p3save_read(const char *name, const char *suffix, int64_t *length) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s%s", p3save_dir(), name, suffix);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *bytes = (unsigned char *)malloc(size > 0 ? (size_t)size : 1);
    if (bytes && size > 0 && fread(bytes, 1, (size_t)size, f) != (size_t)size) {
        free(bytes);
        bytes = NULL;
    }
    fclose(f);
    *length = size;
    return bytes;
}

/* <Estimator>.expect: "MLEXPCT1", then int64 op (MOJOLEARN_OP_*; -1 none: the class has no C query method),
 * int64 rows, int64 x_cols, int64 out_cols, then X float64 rows x x_cols, then the expected output float64
 * rows x out_cols (row-major, little-endian). */
typedef struct {
    int64_t op, rows, x_cols, out_cols;
    const double *x;
    const double *expect;
} p3save_expect;

static int p3save_parse(const unsigned char *bytes, int64_t length, p3save_expect *e) {
    if (length < 40 || memcmp(bytes, "MLEXPCT1", 8) != 0) return 0;
    memcpy(&e->op, bytes + 8, 8);
    memcpy(&e->rows, bytes + 16, 8);
    memcpy(&e->x_cols, bytes + 24, 8);
    memcpy(&e->out_cols, bytes + 32, 8);
    int64_t need = 40 + 8 * e->rows * (e->x_cols + e->out_cols);
    if (e->rows < 0 || e->x_cols < 0 || e->out_cols < 0 || length != need) return 0;
    e->x = (const double *)(bytes + 40);
    e->expect = e->x + e->rows * e->x_cols;
    return 1;
}

static void p3save_one(const p3save_case *c) {
    int64_t length = 0;
    unsigned char *file = p3save_read(c->estimator, ".npz", &length);
    if (!file) {
        p3save_skip(c->estimator, ".npz");
        return;
    }
    /* 1. the tag, without loading */
    char tag[64];
    int64_t tag_len = 0;
    OK(mojolearn_model_format(file, length, tag, sizeof tag, &tag_len));
    CHECK(strcmp(tag, c->tag) == 0, "%s: format %s, want %s", c->estimator, tag, c->tag);
    /* 2. load the Python file and run its method on the fixture's X */
    int64_t family = -1, state = 0;
    OK(mojolearn_model_load(file, length, MOJOLEARN_DEVICE_DEFAULT, &family, &state));
    if (!state) {
        free(file);
        return;
    }
    int64_t expect_len = 0;
    unsigned char *expect_bytes = p3save_read(c->estimator, ".expect", &expect_len);
    p3save_expect e;
    CHECK(expect_bytes && p3save_parse(expect_bytes, expect_len, &e), "%s: fixture %s.expect is missing or malformed",
          c->estimator, c->estimator);
    if (expect_bytes && p3save_parse(expect_bytes, expect_len, &e) && e.op >= 0) {
        double *out = (double *)calloc((size_t)(e.rows * (e.out_cols > 0 ? e.out_cols : 1)), sizeof(double));
        double value = 0.0;
        OK(mojolearn_member_call(family, state, e.op, e.x, e.rows, e.x_cols, MOJOLEARN_DTYPE_F64, NULL, 0, 0,
                                 MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F64, out, e.rows, e.out_cols,
                                 MOJOLEARN_DTYPE_F64, 0, &value));
        int64_t wrong = 0;
        double worst = 0.0;
        for (int64_t i = 0; i < e.rows * e.out_cols; i++) {
            if (!(out[i] == e.expect[i])) {
                wrong++;
                double d = fabs(out[i] - e.expect[i]);
                if (!(d <= worst)) worst = d;
            }
        }
        CHECK(wrong == 0, "%s: %lld of %lld outputs of op %lld differ from the saved model's (largest |diff| %g)",
              c->estimator, (long long)wrong, (long long)(e.rows * e.out_cols), (long long)e.op, worst);
        free(out);
    }
    /* 3. save: the same bytes (one writer) */
    int64_t saved_len = 0;
    OK(mojolearn_model_save(family, state, NULL, 0, &saved_len));
    unsigned char *saved = (unsigned char *)malloc(saved_len > 0 ? (size_t)saved_len : 1);
    OK(mojolearn_model_save(family, state, saved, saved_len, &saved_len));
    if (c->same_bytes) {
        CHECK(saved_len == length && memcmp(saved, file, (size_t)length) == 0,
              "%s: save(load(file)) is %lld bytes, the Python file %lld; the bytes differ", c->estimator,
              (long long)saved_len, (long long)length);
    }
    /* 4. load the C bytes: the same digest (or the same refusal) */
    int64_t family2 = -1, state2 = 0;
    OK(mojolearn_model_load(saved, saved_len, MOJOLEARN_DEVICE_DEFAULT, &family2, &state2));
    char d1[80], d2[80];
    int64_t l1 = 0, l2 = 0;
    int64_t r1 = mojolearn_member_digest(family, state, d1, sizeof d1, &l1);
    char why1[512];
    snprintf(why1, sizeof why1, "%s", r1 ? last_error() : "");
    int64_t r2 = state2 ? mojolearn_member_digest(family2, state2, d2, sizeof d2, &l2) : -1;
    if (r1 == 0) {
        CHECK(r2 == 0 && strcmp(d1, d2) == 0, "%s: the digest after save -> load differs (%s / %s)", c->estimator, d1,
              r2 == 0 ? d2 : last_error());
        printf("capi_smoke: save digest %s %s\n", c->estimator, d1);
    } else {
        CHECK(r2 != 0 && strcmp(why1, last_error()) == 0, "%s: the digest refusal after save -> load differs",
              c->estimator);
    }
    if (state2) OK(mojolearn_member_free(family2, state2));
    OK(mojolearn_member_free(family, state));
    free(saved);
    free(expect_bytes);
    free(file);
}

static void p3save_refused(const p3save_case *c) {
    int64_t length = 0;
    unsigned char *file = p3save_read(c->estimator, ".npz", &length);
    if (!file) return; /* the script writes these files only where the Python class saves on the fixture */
    int64_t family = -1, state = 0;
    int64_t rc = mojolearn_model_load(file, length, MOJOLEARN_DEVICE_DEFAULT, &family, &state);
    CHECK(rc != 0 && strstr(last_error(), "through the C library yet") != NULL,
          "%s: a %s file must be refused in words, got rc %lld: %s", c->estimator, c->tag, (long long)rc,
          last_error());
    if (rc == 0 && state) mojolearn_member_free(family, state);
    free(file);
}

/* lane AUDIT-P3-S1: an attribute the file does not hold is refused after the load with Python's AttributeError
 * text, never answered with the placeholder word the import needed (the test fails if the state answers 0). */
static void p3save_absent_one(const p3save_absent *a) {
    int64_t length = 0;
    unsigned char *file = p3save_read(a->fixture, ".npz", &length);
    if (!file) {
        p3save_skip(a->fixture, ".npz");
        return;
    }
    int64_t family = -1, state = 0;
    OK(mojolearn_model_load(file, length, MOJOLEARN_DEVICE_DEFAULT, &family, &state));
    if (state) {
        int64_t r = 0, c = 0, t = 0;
        int64_t rc = mojolearn_estimator_attribute(a->estimator, state, a->attribute, NULL, 0, -1, &r, &c, &t);
        char want[256];
        snprintf(want, sizeof want, "AttributeError: '%s' object has no attribute '%s'", a->estimator, a->attribute);
        CHECK(rc != 0 && strstr(last_error(), want) != NULL, "%s.%s after a load: want \"%s\", got rc %lld: %s",
              a->estimator, a->attribute, want, (long long)rc, rc ? last_error() : "(answered)");
        OK(mojolearn_member_free(family, state));
    }
    free(file);
}

/* lane AUDIT-P3-S1: the two-call save (sizing, then a short buffer refused with nothing written, then the copy)
 * gives the bytes a one-call save into a large buffer gives; and untrusted bytes are refused in words: the file cut
 * short, a file that is no ZIP, and an empty file. */
static void p3save_protocol(void) {
    int64_t length = 0;
    unsigned char *file = p3save_read("KMeans", ".npz", &length);
    if (!file) {
        p3save_skip("KMeans", ".npz");
        return;
    }
    int64_t family = -1, state = 0;
    OK(mojolearn_model_load(file, length, MOJOLEARN_DEVICE_DEFAULT, &family, &state));
    if (state) {
        int64_t sized = 0;
        OK(mojolearn_model_save(family, state, NULL, 0, &sized));
        CHECK(sized > 22, "the sized model file is %lld bytes", (long long)sized);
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
        free(one);
        free(two);
        OK(mojolearn_member_free(family, state));
    }
    int64_t f2 = -1, s2 = 0;
    REFUSED(mojolearn_model_load(file, length / 2, MOJOLEARN_DEVICE_DEFAULT, &f2, &s2), "a model file cut short");
    unsigned char junk[64];
    for (int i = 0; i < 64; i++) junk[i] = (unsigned char)(i * 37 + 11);
    REFUSED(mojolearn_model_load(junk, 64, MOJOLEARN_DEVICE_DEFAULT, &f2, &s2), "bytes that are no ZIP");
    REFUSED(mojolearn_model_load(junk, 0, MOJOLEARN_DEVICE_DEFAULT, &f2, &s2), "an empty model file");
    char tag[64];
    int64_t tag_len = 0;
    REFUSED(mojolearn_model_format(file, length / 2, tag, sizeof tag, &tag_len), "a model file cut short (format)");
    free(file);
}

static void smoke_p3save(void) {
    for (size_t i = 0; i < sizeof P3SAVE_CASES / sizeof P3SAVE_CASES[0]; i++) p3save_one(&P3SAVE_CASES[i]);
    for (size_t i = 0; i < sizeof P3SAVE_REFUSED / sizeof P3SAVE_REFUSED[0]; i++) p3save_refused(&P3SAVE_REFUSED[i]);
    for (size_t i = 0; i < sizeof P3SAVE_ABSENT / sizeof P3SAVE_ABSENT[0]; i++) p3save_absent_one(&P3SAVE_ABSENT[i]);
    p3save_protocol();
    /* NULL model bytes: refused in words */
    int64_t length = 0;
    REFUSED(mojolearn_model_load(NULL, 4, MOJOLEARN_DEVICE_DEFAULT, &length, &length), "NULL model bytes");
    if (p3save_skipped)
        printf("capi_smoke: save part SKIPPED %d fixture cases (their archives are absent)\n", p3save_skipped);
}

#endif

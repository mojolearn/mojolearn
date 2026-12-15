/* SPDX-License-Identifier: Apache-2.0 */
/* The paper's cross-language experiment, the C program (experiments/paper/cross_language/README.md). It only calls the
 * exported C functions: one estimator made by name with the experiment's settings (mojolearn_estimator_new_named),
 * fitted on the input files (mojolearn_member_fit; X the file's float32 words, row-major, read in place; the int32
 * labels handed AS GIVEN, MOJOLEARN_CLASSES_GIVEN, the word every generated adapter's fit hands y with: the core
 * routes it by the fit's schema and encodes the labels, so classes_ is int64 [0, 1] as in every language), one
 * prediction sized by the library and written in the dtype the library answers (mojolearn_member_outputs,
 * mojolearn_member_call), and the fitted-state digest (mojolearn_member_digest). No numerics, no defaults, no verdict:
 * the compare is the entry script's. ISO C99 (built with -std=c11 -Wall -Wextra, as tools/ops/capi_smoke.sh builds
 * the conformance replay over the same header).
 *
 *     xlang_paper <kmeans|random_forest|gradient_boosting|mlp> <inputs_dir> <out_dir> <n_train> <n_test> <features>
 *
 * Writes <out_dir>/<algo>.state (64 hex digits), .pred (the prediction's bytes, row-major), .meta (dtype and shape),
 * .settings (the settings text); exit 1 with an "XLANG_PAPER error:" line on any refusal. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mojolearn_core.h"

typedef struct {
    const char *key;
    int64_t kind;
    double number;
    int64_t integer;
    const char *text;
} param;

#define P_INT(k, v) {k, MOJOLEARN_VALUE_INT, (double)(v), (v), NULL}
#define P_FLOAT(k, v) {k, MOJOLEARN_VALUE_FLOAT, (v), 0, NULL}
#define P_BOOL(k, v) {k, MOJOLEARN_VALUE_BOOL, (v) ? 1.0 : 0.0, (v) ? 1 : 0, NULL}
#define P_TEXT(k, v) {k, MOJOLEARN_VALUE_TEXT, 0.0, 0, v}

static const param KMEANS[] = {
    P_INT("n_clusters", 3), P_TEXT("init", "k-means++"), P_INT("n_init", 1), P_INT("max_iter", 50),
    P_FLOAT("tol", 0.0001), P_INT("random_state", 7), P_TEXT("metric", "euclidean"),
    P_FLOAT("oversampling_factor", 2.0), P_TEXT("numeric_mode", "identical"), P_TEXT("device", "cpu")};
static const param FOREST[] = {
    P_INT("n_estimators", 8), P_TEXT("criterion", "gini"), P_INT("max_depth", 6), P_INT("min_samples_split", 2),
    P_INT("min_samples_leaf", 1), P_FLOAT("min_weight_fraction_leaf", 0.0), P_TEXT("max_features", "sqrt"),
    P_FLOAT("min_impurity_decrease", 0.0), P_BOOL("bootstrap", 1), P_INT("random_state", 11),
    P_FLOAT("ccp_alpha", 0.0), P_INT("n_bins", 128), P_TEXT("numeric_mode", "identical"), P_TEXT("device", "cpu")};
static const param BOOSTING[] = {
    P_INT("n_estimators", 16), P_INT("max_depth", 4), P_FLOAT("learning_rate", 0.1), P_FLOAT("l2_leaf_reg", 3.0),
    P_INT("border_count", 32), P_INT("random_state", 5), P_TEXT("bootstrap_type", "Bernoulli"),
    P_FLOAT("subsample", 0.8), P_TEXT("leaf_estimation_method", "Newton"), P_INT("leaf_estimation_iterations", 1),
    P_TEXT("grow_policy", "SymmetricTree"), P_TEXT("boosting_type", "Plain"), P_TEXT("score_function", "Cosine"),
    P_FLOAT("random_strength", 1.0), P_INT("min_data_in_leaf", 1), P_TEXT("feature_border_type", "GreedyLogSum"),
    P_TEXT("nan_mode", "Min"), P_FLOAT("feature_fraction", 1.0), P_BOOL("boost_from_average", 0),
    P_TEXT("numeric_mode", "identical"), P_TEXT("device", "cpu")};
static const param MLP[] = {
    P_INT("hidden_layer_sizes", 16), P_TEXT("activation", "relu"), P_TEXT("solver", "adam"), P_FLOAT("alpha", 0.0001),
    P_INT("batch_size", 32), P_TEXT("learning_rate", "constant"), P_FLOAT("learning_rate_init", 0.001),
    P_INT("max_iter", 20), P_BOOL("shuffle", 1), P_INT("random_state", 3), P_FLOAT("tol", 0.0001),
    P_FLOAT("beta_1", 0.9), P_FLOAT("beta_2", 0.999), P_FLOAT("epsilon", 1e-08), P_INT("n_iter_no_change", 10),
    P_TEXT("numeric_mode", "identical"), P_TEXT("device", "cpu")};

typedef struct {
    const char *algo;
    const char *estimator;
    const char *method; /* the prediction's method */
    const param *params;
    int n_params;
    int classifier;
    const char *settings;
} experiment;

#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))

static const experiment EXPERIMENTS[] = {
    {"kmeans", "KMeans", "predict", KMEANS, COUNT(KMEANS), 0,
     "KMeans n_clusters=3 init=k-means++ n_init=1 max_iter=50 tol=0.0001 random_state=7 metric=euclidean "
     "oversampling_factor=2.0 numeric_mode=identical device=cpu | fit(X_train) | predict(X_test)"},
    {"random_forest", "RandomForestClassifier", "predict_proba", FOREST, COUNT(FOREST), 1,
     "RandomForestClassifier n_estimators=8 criterion=gini max_depth=6 min_samples_split=2 min_samples_leaf=1 "
     "min_weight_fraction_leaf=0.0 max_features=sqrt min_impurity_decrease=0.0 bootstrap=True random_state=11 "
     "ccp_alpha=0.0 n_bins=128 numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)"},
    {"gradient_boosting", "GradientBoostingClassifier", "predict_proba", BOOSTING, COUNT(BOOSTING), 1,
     "GradientBoostingClassifier n_estimators=16 max_depth=4 learning_rate=0.1 l2_leaf_reg=3.0 border_count=32 "
     "random_state=5 bootstrap_type=Bernoulli subsample=0.8 leaf_estimation_method=Newton leaf_estimation_iterations=1 "
     "grow_policy=SymmetricTree boosting_type=Plain score_function=Cosine random_strength=1.0 min_data_in_leaf=1 "
     "feature_border_type=GreedyLogSum nan_mode=Min feature_fraction=1.0 boost_from_average=False "
     "numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)"},
    {"mlp", "MLPClassifier", "predict_proba", MLP, COUNT(MLP), 1,
     "MLPClassifier hidden_layer_sizes=16 activation=relu solver=adam alpha=0.0001 batch_size=32 "
     "learning_rate=constant learning_rate_init=0.001 max_iter=20 shuffle=True random_state=3 tol=0.0001 beta_1=0.9 "
     "beta_2=0.999 epsilon=1e-08 n_iter_no_change=10 numeric_mode=identical device=cpu | fit(X_train, y_train) | "
     "predict_proba(X_test)"},
};

static void fail(const char *what) {
    char text[8192];
    text[0] = '\0';
    mojolearn_core_last_error(text, (int64_t)sizeof text);
    printf("XLANG_PAPER error: %s: %s\n", what, text);
    exit(1);
}

static void *read_file(const char *dir, const char *name, size_t bytes) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        printf("XLANG_PAPER error: cannot open %s\n", path);
        exit(1);
    }
    void *data = malloc(bytes ? bytes : 1);
    size_t got = fread(data, 1, bytes, f);
    int extra = fgetc(f) != EOF;
    fclose(f);
    if (got != bytes || extra) {
        printf("XLANG_PAPER error: %s is not %zu bytes\n", path, bytes);
        exit(1);
    }
    return data; /* the host is little-endian (the entry script checks): the file's bytes are the values */
}

static void write_file(const char *dir, const char *algo, const char *ext, const void *data, size_t bytes) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s.%s", dir, algo, ext);
    FILE *f = fopen(path, "wb");
    if (f == NULL || (bytes && fwrite(data, 1, bytes, f) != bytes)) {
        printf("XLANG_PAPER error: cannot write %s\n", path);
        exit(1);
    }
    fclose(f);
}

static const char *dtype_name(int64_t dtype, size_t *item) {
    switch (dtype) {
        case MOJOLEARN_DTYPE_F32: *item = 4; return "F32";
        case MOJOLEARN_DTYPE_F64: *item = 8; return "F64";
        case MOJOLEARN_DTYPE_I32: *item = 4; return "I32";
        case MOJOLEARN_DTYPE_I64: *item = 8; return "I64";
        default: *item = 0; return NULL;
    }
}

int main(int argc, char **argv) {
    if (argc != 7) {
        printf("XLANG_PAPER error: usage: xlang_paper <algo> <inputs_dir> <out_dir> <n_train> <n_test> <features>\n");
        return 1;
    }
    const experiment *e = NULL;
    for (int i = 0; i < COUNT(EXPERIMENTS); ++i)
        if (strcmp(EXPERIMENTS[i].algo, argv[1]) == 0) e = &EXPERIMENTS[i];
    if (e == NULL) {
        printf("XLANG_PAPER error: unknown algorithm %s\n", argv[1]);
        return 1;
    }
    const char *in = argv[2], *out = argv[3];
    const int64_t n_train = atoll(argv[4]), n_test = atoll(argv[5]), d = atoll(argv[6]);
    float *x_train = (float *)read_file(in, "X_train.f32", (size_t)(n_train * d) * 4);
    int32_t *y_train = (int32_t *)read_file(in, "y_train.i32", (size_t)n_train * 4);
    float *x_test = (float *)read_file(in, "X_test.f32", (size_t)(n_test * d) * 4);

    const char *keys[32];
    int64_t kinds[32], integers[32];
    double numbers[32];
    const char *texts[32];
    for (int i = 0; i < e->n_params; ++i) {
        keys[i] = e->params[i].key;
        kinds[i] = e->params[i].kind;
        numbers[i] = e->params[i].number;
        integers[i] = e->params[i].integer;
        texts[i] = e->params[i].text;
    }
    int64_t family = 0, state = 0;
    if (mojolearn_estimator_new_named(e->estimator, e->n_params, keys, kinds, numbers, integers, texts, NULL, &family,
                                      &state) != 0)
        fail("mojolearn_estimator_new_named");
    if (mojolearn_member_fit(family, state, x_train, n_train, d, MOJOLEARN_DTYPE_F32, e->classifier ? y_train : NULL,
                             e->classifier ? n_train : 0, e->classifier ? 1 : 0,
                             e->classifier ? MOJOLEARN_DTYPE_I32 : 0, NULL, 0, 0,
                             e->classifier ? MOJOLEARN_CLASSES_GIVEN : 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                             NULL, NULL, NULL) != 0)
        fail("mojolearn_member_fit");

    /* the prediction: its operation and query word from the method's description, its size and dtype from the
     * library (the dtype it answers; -1: the method's documented dtype), then one call into a buffer of that dtype */
    int64_t op = 0, query = -1, said_dtype = -1;
    if (mojolearn_estimator_method(e->estimator, e->method, 0, NULL, 0, NULL, &op, NULL, NULL, NULL, &said_dtype, NULL,
                                   &query) != 0)
        fail("mojolearn_estimator_method");
    const int64_t flags = query >= 0 ? query + 1 : 0;
    int64_t rows = 0, cols = 0, dtype = -1;
    if (mojolearn_member_outputs(family, state, op, flags, n_test, d, e->classifier ? 1 : 0, &rows, &cols, &dtype) != 0)
        fail("mojolearn_member_outputs");
    if (dtype < 0) dtype = said_dtype;
    size_t item = 0;
    const char *name = dtype_name(dtype, &item);
    if (name == NULL || rows < 0 || cols < 1) {
        printf("XLANG_PAPER error: the library answered dtype %lld, %lld x %lld for %s\n", (long long)dtype,
               (long long)rows, (long long)cols, e->method);
        return 1;
    }
    void *pred = calloc((size_t)(rows * cols > 0 ? rows * cols : 1), item);
    if (mojolearn_member_call(family, state, op, x_test, n_test, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0,
                              pred, rows, cols, dtype, flags, NULL) != 0)
        fail("mojolearn_member_call");

    char digest[96];
    int64_t length = 0;
    memset(digest, 0, sizeof digest);
    if (mojolearn_member_digest(family, state, digest, (int64_t)sizeof digest, &length) != 0)
        fail("mojolearn_member_digest");

    char meta[128];
    int m = snprintf(meta, sizeof meta, "dtype=%s\nshape=%lldx%lld\n", name, (long long)rows, (long long)cols);
    write_file(out, e->algo, "pred", pred, (size_t)(rows * cols) * item);
    write_file(out, e->algo, "meta", meta, (size_t)m);
    write_file(out, e->algo, "state", digest, (size_t)length);
    write_file(out, e->algo, "settings", e->settings, strlen(e->settings));
    printf("XLANG_PAPER c %s: state %s, %s %lldx%lld\n", e->algo, digest, name, (long long)rows, (long long)cols);
    mojolearn_member_free(family, state);
    free(pred);
    free(x_train);
    free(y_train);
    free(x_test);
    return 0;
}

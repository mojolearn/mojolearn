/* SPDX-License-Identifier: Apache-2.0
 *
 * triton/tests/make_model.c: the test plan's fixture (triton/tests/run_in_container.sh). Fits a small KMeans through the
 * core's C library, saves it as a model file (mojolearn_model_save: the file the backend loads), and writes the labels
 * the core itself predicts for the four test rows the requests send, one per line: the answers the server must give.
 *
 *   make_model <model file> <expected labels file>
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "mojolearn_core.h"

static int fail(const char *what) {
    char text[2048];
    mojolearn_core_last_error(text, sizeof text);
    fprintf(stderr, "make_model: %s refused: %s\n", what, text);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: make_model <model file> <expected labels file>\n");
        return 2;
    }
    if (mojolearn_core_abi_version() != MOJOLEARN_CORE_ABI_VERSION) {
        fprintf(stderr, "make_model: the core library is not ABI %d\n", MOJOLEARN_CORE_ABI_VERSION);
        return 1;
    }
    /* two groups of six rows, three features */
    static const float train[12 * 3] = {
        0.0f, 0.1f, 0.2f,  0.2f, 0.0f, 0.1f,  0.1f, 0.2f, 0.0f,  0.3f, 0.1f, 0.2f,  0.1f, 0.3f, 0.1f,  0.2f, 0.2f, 0.3f,
        5.0f, 5.1f, 5.2f,  5.2f, 5.0f, 5.1f,  5.1f, 5.2f, 5.0f,  5.3f, 5.1f, 5.2f,  5.1f, 5.3f, 5.1f,  5.2f, 5.2f, 5.3f};
    /* the rows the requests send (run_in_container.sh holds the same numbers) */
    static const float test[4 * 3] = {0.1f, 0.1f, 0.1f, 5.0f, 5.0f, 5.0f, 0.4f, 0.2f, 0.3f, 4.9f, 5.4f, 5.1f};

    const char *keys[2] = {"n_clusters", "random_state"};
    const int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    const double numbers[2] = {2.0, 7.0};
    const int64_t integers[2] = {2, 7};
    int64_t family = 0, state = 0;
    if (mojolearn_estimator_new_named("KMeans", 2, keys, kinds, numbers, integers, NULL, NULL, &family, &state) != 0)
        return fail("mojolearn_estimator_new_named");
    if (mojolearn_member_fit(family, state, train, 12, 3, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 0, 0, 0, NULL,
                             0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL) != 0)
        return fail("mojolearn_member_fit");
    int32_t labels[4] = {0, 0, 0, 0};
    if (mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, test, 4, 3, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                              0, 0, labels, 4, 1, MOJOLEARN_DTYPE_I32, 0, NULL) != 0)
        return fail("mojolearn_member_call");

    int64_t length = 0;
    if (mojolearn_model_save(family, state, NULL, 0, &length) != 0) return fail("mojolearn_model_save (size)");
    char *bytes = (char *)malloc((size_t)length);
    if (bytes == NULL) return 1;
    if (mojolearn_model_save(family, state, bytes, length, &length) != 0) return fail("mojolearn_model_save");
    FILE *f = fopen(argv[1], "wb");
    if (f == NULL || fwrite(bytes, 1, (size_t)length, f) != (size_t)length || fclose(f) != 0) {
        fprintf(stderr, "make_model: cannot write %s\n", argv[1]);
        return 1;
    }
    free(bytes);
    FILE *e = fopen(argv[2], "w");
    if (e == NULL) return 1;
    for (int i = 0; i < 4; ++i) fprintf(e, "%d\n", labels[i]);
    fclose(e);
    mojolearn_member_free(family, state);
    printf("make_model: KMeans saved (%lld bytes), labels %d %d %d %d\n", (long long)length, labels[0], labels[1],
           labels[2], labels[3]);
    return 0;
}

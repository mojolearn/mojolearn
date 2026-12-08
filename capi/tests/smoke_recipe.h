/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_recipe.h: lane recipe-core (2026-12-07), included by capi_smoke.c. Part "recipe".
 *
 *   verify_recipe (core/recipe_run_entry.mojo) of the light recipes of tests/custom_models (recipe_tiny.json: Ridge on
 *     24 + 6 rows of the regression generator, digest, parameters, predict on the test rows and the score;
 *     recipe_tiny_seq.json: a four-layer Sequential trained two epochs on the sequence generator), given as JSON text so
 *     nothing is written: the report's exit is 0 (IDENTICAL: one fit on the CPU column, or the CPU column's library and
 *     this GPU's when MOJOLEARN_LIB_DIR names it); with tamper_test every control passes (TAMPER-TEST PASS). A fast
 *     library refuses it (exit 3), as the old command refuses the fast binaries.
 *   An unknown shipped recipe (example:no-such) is REFUSED in the old words, exit 3.
 */
#ifndef MOJOLEARN_SMOKE_RECIPE_H
#define MOJOLEARN_SMOKE_RECIPE_H

#include <string.h>

static const char RECIPE_TINY[] =
    "{\"format\": \"mojolearn.recipe.v1\", \"model\": {\"estimator\": \"Ridge\", \"params\": {\"alpha\": 1.0}}, "
    "\"seed\": null, \"fit\": {}, \"data\": {\"generator\": \"regression\", \"args\": {\"rows\": 24, \"features\": 3, "
    "\"test_rows\": 6, \"seed\": 0}}, \"outputs\": {\"digest\": true, \"parameters\": true, \"predict\": {\"method\": "
    "\"predict\", \"on\": \"test\"}, \"score\": true}}";

static const char RECIPE_TINY_SEQ[] =
    "{\"format\": \"mojolearn.recipe.v1\", \"model\": {\"sequential\": {\"numeric_mode\": \"identical\", "
    "\"input_shape\": [4, 3], \"layers\": [[\"linear\", 6], [\"tanh\"], [\"flatten\"], [\"linear\", 1]], "
    "\"compile\": {\"loss\": \"mse\", \"optimizer\": \"sgd\", \"lr\": 0.01}}}, \"seed\": 0, \"fit\": {\"epochs\": 2, "
    "\"batch_size\": 8, \"shuffle\": false}, \"data\": {\"generator\": \"sequence\", \"args\": {\"rows\": 16, "
    "\"test_rows\": 4, \"shape\": [4, 3], \"seed\": 7}}, \"outputs\": {\"digest\": true, \"parameters\": true, "
    "\"predict\": {\"method\": \"predict\", \"on\": \"test\"}, \"score\": false}}";

/* verify_recipe(recipe, tamper_test=...) into out (the report's JSON text) */
static int64_t recipe_verify(const char *recipe, int tamper, char *out, int64_t cap) {
    int64_t id = -1;
    OK(mojolearn_function_find("verify_recipe", &id));
    const char *keys[2] = {"recipe", "tamper_test"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_BOOL};
    double numbers[2] = {0.0, tamper ? 1.0 : 0.0};
    int64_t integers[2] = {0, tamper ? 1 : 0};
    const char *texts[2] = {recipe, NULL};
    void *dsts[1] = {out};
    int64_t dranks[1] = {1};
    int64_t dshape[1] = {cap - 1};
    const int64_t *dshapes[1] = {dshape};
    int64_t ddtypes[1] = {MOJOLEARN_DTYPE_U8};
    int64_t length = 0;
    memset(out, 0, (size_t)cap);
    int64_t rc = mojolearn_function_call(id, 2, keys, kinds, numbers, integers, texts, NULL, NULL, 0, NULL, NULL, NULL,
                                         NULL, NULL, 1, dsts, dranks, dshapes, ddtypes, NULL, 0, &length);
    if (rc == 0 && length >= 0 && length < cap) out[length] = '\0';
    return rc;
}

static void smoke_recipe(void) {
    static char out[1 << 20];
    const char *recipes[2] = {RECIPE_TINY, RECIPE_TINY_SEQ};
    const char *names[2] = {"recipe_tiny (Ridge)", "recipe_tiny_seq (Sequential)"};
    for (int k = 0; k < 2; k++) {
        int64_t rc = recipe_verify(recipes[k], 1, out, (int64_t)sizeof out);
        CHECK(rc == 0, "verify_recipe %s refused: %s", names[k], last_error());
        if (rc != 0) continue;
        if (column_mode == MOJOLEARN_MODE_FAST) {
            CHECK(strstr(out, "\"exit\": 3") != NULL, "a fast library's verify_recipe: %.300s", out);
            continue;
        }
        CHECK(strstr(out, "\"exit\": 0") != NULL, "verify_recipe %s: %.1200s", names[k], out);
        CHECK(strstr(out, "\"verdict\": \"IDENTICAL\"") != NULL, "verify_recipe %s verdict: %.1200s", names[k], out);
        CHECK(strstr(out, "TAMPER-TEST PASS: 4 of 4 controls") != NULL, "verify_recipe %s tamper test: %.1600s",
              names[k], out);
        CHECK(strstr(out, "\"name\": \"digest\"") != NULL, "verify_recipe %s digests: %.600s", names[k], out);
        CHECK(strstr(out, "\"name\": \"param:") != NULL, "verify_recipe %s parameters: %.600s", names[k], out);
        printf("capi_smoke: recipe %s %.160s\n", names[k], strstr(out, "this installation") ? strstr(out,
               "this installation") : "(one device)");
    }
    /* an unknown shipped recipe: the old words, exit 3 */
    int64_t rc = recipe_verify("example:no-such", 0, out, (int64_t)sizeof out);
    CHECK(rc == 0, "verify_recipe(example:no-such) refused as a call: %s", last_error());
    if (rc == 0) {
        CHECK(strstr(out, "\"exit\": 3") != NULL, "verify_recipe(example:no-such): %.300s", out);
        CHECK(strstr(out, "no shipped recipe 'no-such'; they are ridge, logistic") != NULL,
              "verify_recipe(example:no-such) words: %.400s", out);
    }
}

#endif /* MOJOLEARN_SMOKE_RECIPE_H */

/* SPDX-License-Identifier: Apache-2.0
 * Smoke part `dist_train` (lane dist-train, 2026-12-07): Sequential.fit(devices=, logical_shards=, checkpoint_every=,
 * checkpoint_path=) through the C library (autograd/model.mojo THE FIT PLAN). Expectations are properties, never
 * numbers this lane computed:
 *
 *   devices      the conformance MLP (Sequential().linear(8).relu().linear(1), mse, adam lr 0.01; fit epochs 5,
 *                batch 12, seed 0) fitted with devices=(0,) and logical_shards=2, and again on the devices of
 *                MOJOLEARN_SMOKE_DEVICES ("0" by default; "0,1" on the two-L40S pod) with logical_shards=2: the two
 *                digests are equal (THE DEVICE-COUNT RULE: the fit depends on logical_shards, never on the device
 *                count). On the CPU library only devices=(0,) runs (any other list is refused in the host door's
 *                words "CPU replay uses devices=(0,)"); the part reads the column from the refusal and skips the
 *                second device list there.
 *   period       the same fit with checkpoint_every=1 and a checkpoint_path: the same digest (a period changes nothing
 *                the fit computes), and the file exists afterwards.
 *   refusals     logical_shards without devices; checkpoint_every without checkpoint_path; devices=(0, 0).
 *
 * Reuses smoke_p3nn2a.h's nn2a_mlp / nn2a_digest (include this part after it). sequence/sequential_member.mojo
 * `_fit_plan_words`.
 */
#ifndef MOJOLEARN_SMOKE_DIST_TRAIN_H
#define MOJOLEARN_SMOKE_DIST_TRAIN_H

#include <stdio.h>
#include <stdlib.h>

/* fit(X, y, epochs=5, batch_size=12, seed=0, devices=<list>, logical_shards=<l>, checkpoint_every=<k>,
 * checkpoint_path=<path>): a keyword is left out when its value is "none" (n_dev 0, shards 0, every 0, path NULL) */
static int64_t dtrain_fit(int64_t family, int64_t state, const double *devices, int64_t n_dev, int64_t shards,
                          int64_t every, const char *path) {
    const char *k[7];
    int64_t kk[7], ii[7];
    double nn[7];
    const char *tx[7];
    const double *tu[7];
    int64_t n = 0;
    k[n] = "epochs"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = 5; ii[n] = 5; tx[n] = NULL; tu[n] = NULL; n++;
    k[n] = "batch_size"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = NN2A_N; ii[n] = NN2A_N; tx[n] = NULL; tu[n] = NULL; n++;
    k[n] = "seed"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = 0; ii[n] = 0; tx[n] = NULL; tu[n] = NULL; n++;
    if (n_dev > 0) {
        k[n] = "devices"; kk[n] = MOJOLEARN_VALUE_NUMBERS; nn[n] = 0; ii[n] = n_dev; tx[n] = NULL; tu[n] = devices; n++;
    }
    if (shards > 0) {
        k[n] = "logical_shards"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = (double)shards; ii[n] = shards; tx[n] = NULL;
        tu[n] = NULL; n++;
    }
    if (every > 0) {
        k[n] = "checkpoint_every"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = (double)every; ii[n] = every; tx[n] = NULL;
        tu[n] = NULL; n++;
    }
    if (path != NULL) {
        k[n] = "checkpoint_path"; kk[n] = MOJOLEARN_VALUE_TEXT; nn[n] = 0; ii[n] = 0; tx[n] = path; tu[n] = NULL; n++;
    }
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, NN2A_N, NN2A_D, MOJOLEARN_DTYPE_F32,
                                MOJOLEARN_CONFORMANCE_Y, NN2A_N, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                                0, 0, NULL, 0, 0, 0, n, k, kk, nn, ii, tx, tu);
}

/* the device list of MOJOLEARN_SMOKE_DEVICES (comma-separated ids), default "0"; at most 8 */
static int64_t dtrain_devices(double *out) {
    const char *text = getenv("MOJOLEARN_SMOKE_DEVICES");
    if (text == NULL || text[0] == '\0') text = "0";
    int64_t n = 0;
    const char *p = text;
    while (*p != '\0' && n < 8) {
        out[n++] = (double)strtol(p, (char **)&p, 10);
        if (*p == ',') p++;
        else break;
    }
    return n;
}

static void smoke_dist_train(void) {
    double zero[1] = {0.0};
    double listed[8];
    int64_t n_listed = dtrain_devices(listed);
    char da[128], db[128], dc[128];
    /* devices=(0,), logical_shards=2 */
    int64_t fa = -1;
    int64_t a = nn2a_mlp(1, "mse", &fa);
    OK(dtrain_fit(fa, a, zero, 1, 2, 0, NULL));
    nn2a_digest(fa, a, da, sizeof da);
    /* the listed devices, logical_shards=2 (the CPU library refuses any list but (0,)) */
    int64_t fb = -1;
    int64_t b = nn2a_mlp(1, "mse", &fb);
    int64_t rc = dtrain_fit(fb, b, listed, n_listed, n_listed > 2 ? n_listed : 2, 0, NULL);
    if (rc != 0 && strstr(last_error(), "CPU replay uses devices=(0,)") != NULL) {
        OK(dtrain_fit(fb, b, zero, 1, 2, 0, NULL));
    } else {
        OK(rc);
    }
    nn2a_digest(fb, b, db, sizeof db);
    CHECK(da[0] != '\0' && strcmp(da, db) == 0,
          "Sequential.fit(logical_shards=2): devices (0,) and the listed devices give digests %s and %s", da, db);
    /* a checkpoint after every batch changes nothing the fit computes */
    char path[512];
    const char *tmp = getenv("TMPDIR");
    snprintf(path, sizeof path, "%s/mojolearn-smoke-dist-train.ckpt", (tmp != NULL && tmp[0] != '\0') ? tmp : "/tmp");
    int64_t fc = -1;
    int64_t c = nn2a_mlp(1, "mse", &fc);
    OK(dtrain_fit(fc, c, zero, 1, 2, 1, path));
    nn2a_digest(fc, c, dc, sizeof dc);
    CHECK(strcmp(da, dc) == 0, "Sequential.fit(checkpoint_every=1): digest %s, without the period %s", dc, da);
    FILE *f = fopen(path, "rb");
    CHECK(f != NULL, "Sequential.fit(checkpoint_every=1) wrote no checkpoint at %s", path);
    if (f != NULL) {
        fclose(f);
        remove(path);
    }
    /* refusals in the member's words */
    REFUSED(dtrain_fit(fc, c, NULL, 0, 2, 0, NULL), "logical_shards without devices");
    EXPECT_TEXT("ValueError: Sequential.fit: logical_shards applies with devices");
    REFUSED(dtrain_fit(fc, c, zero, 1, 0, 2, NULL), "checkpoint_every without checkpoint_path");
    EXPECT_TEXT("ValueError: Sequential.fit: checkpoint_every needs checkpoint_path, the file each period replaces");
    double twice[2] = {0.0, 0.0};
    REFUSED(dtrain_fit(fc, c, twice, 2, 2, 0, NULL), "devices=(0, 0)");
    EXPECT_TEXT("ValueError: distributed program: duplicate physical device ID");
    OK(mojolearn_member_free(fa, a));
    OK(mojolearn_member_free(fb, b));
    OK(mojolearn_member_free(fc, c));
}

#endif

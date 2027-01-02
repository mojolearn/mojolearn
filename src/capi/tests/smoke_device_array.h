/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_device_array.h: lane forms-c's DEVICE ARRAY REFUSALS THROUGH C (sub-lane F3, 2026-12-08; ABI 15,
 * capi/mojolearn_core.h MOJOLEARN_LAYOUT_DEVICE and mojolearn_device_array). Included by capi/tests/capi_smoke.c AFTER
 * smoke_p3nn1.h and smoke_p3nn1b.h (it reuses nn1_call, nn1_session, nn1_tensor, nn1b_unary, nn1b_capture) and called
 * as `smoke_device_array();` from main (part `device_array`).
 *
 * The gate is the C entry's: capi/mojolearn_core_capi.mojo `_array_check` admits a device array (its dtype word with
 * MOJOLEARN_LAYOUT_DEVICE or-ed in) for a Program's run only (query 2000 of family NN_SESSION, `_device_method`), and
 * autograd/session_op_admit.mojo `SessionArrays.device_input` refuses one this library cannot read. The expectations are
 * the header's contract ("a device array is read only by a GPU library of its vendor, on device 0; any other is refused
 * in words"), never this library's output:
 *
 *   cpu column   a captured relu Program's run with one input, a DLPack tensor (kDLCUDA, device 0) given as itself
 *                (MOJOLEARN_LAYOUT_DLPACK; lane w687a: was a caller-filled device record): refused "a device array cannot be
 *                read by this library, the CPU library (it reads host arrays only)"
 *   gpu column   the same run with arrays of ANOTHER VENDOR (HIP on a CUDA library, CUDA on a HIP or Metal one), and on a
 *                CUDA / HIP library arrays of its own vendor on device 1: each refused "cannot be read by this library,
 *                which runs on"
 *   every column a tensor of another device given to a method that reads host arrays (Session.tensor) is refused at the C
 *                entry in the same words (lane w1452: one of this library's device is brought home once by the core)
 * Lane w687 (ABI 17): every device array here is a DLPack tensor given as itself (MOJOLEARN_LAYOUT_DLPACK), described
 * by the core; the run is given its one input only (the n_in form).
 *
 * No device memory is touched: every refusal comes before an address is read (the descriptors' data point at a host
 * buffer that is never dereferenced as device memory). The run that does read a device array is checked natively,
 * checks/native_tests/program_device_input_check.mojo (`# native-check: gpu`), with its fault arm
 * autograd/sabotage/device_input_count.patch (tools/identity_lanes/native_faults.checks).
 * Lane w703b: the optimizers' and the GradScaler's device gradients too (da_optimizer_arrays_case, _model_case; after
 * smoke_p3nn2a.h, smoke_p3nn2b.h and smoke_p3nn2b2.h, whose n2b_new, n2b_call, nn2a_method and n2b2_call they use).
 * One part, serial by nature (a few refusals and steps of one library load).
 */
#ifndef MOJOLEARN_SMOKE_DEVICE_ARRAY_H
#define MOJOLEARN_SMOKE_DEVICE_ARRAY_H

/* Lane w687 (ABI 17): a device array is given AS ITS DLPACK TENSOR (MOJOLEARN_LAYOUT_DLPACK, the DLManagedTensor's
 * address where the array goes; the core describes it): the caller-filled mojolearn_device_array is no longer public.
 * The DLPack 0.x structs, under the standard's layout (dlpack.h), declared here: the C program has no dlpack.h. */
typedef struct {
    void *data;
    int32_t device_type, device_id;  /* kDLCUDA 2, kDLROCM 10 */
    int32_t ndim;
    uint8_t code, bits;
    uint16_t lanes;
    int64_t *shape, *strides;
    uint64_t byte_offset;
} da_dltensor;
typedef struct da_managed {
    da_dltensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(struct da_managed *self);
} da_managed;
static int64_t da_shape[2] = {1, 4};

/* a (1, 4) float32 C-order tensor on `vendor` device `ordinal` (data: an address never read as device memory; no
 * deleter: the tensor is this program's own static words) */
static void da_tensor(da_managed *m, void *data, int64_t vendor, int64_t ordinal) {
    memset(m, 0, sizeof *m);
    m->dl_tensor.data = data;
    m->dl_tensor.device_type = vendor == MOJOLEARN_VENDOR_HIP ? 10 : 2;
    m->dl_tensor.device_id = (int32_t)ordinal;
    m->dl_tensor.ndim = 2;
    m->dl_tensor.code = 2;  /* kDLFloat */
    m->dl_tensor.bits = 32;
    m->dl_tensor.lanes = 1;
    m->dl_tensor.shape = da_shape;
}

/* Program.run on one device input (the n_in form: the core would allocate the output) */
static int64_t da_run(int64_t pf, int64_t ph, da_managed *in) {
    const void *arrays[1] = {in};
    int64_t ranks[1] = {0};          /* unread: the tensor states its rank */
    const int64_t *shapes[1] = {NULL};
    int64_t dtypes[1] = {MOJOLEARN_LAYOUT_DLPACK};
    int64_t result = 0;
    int64_t rc = nn1_call(pf, ph, NN1_Q_PROGRAM_RUN, 0, NULL, NULL, NULL, NULL, NULL, 1, arrays, ranks, shapes, dtypes, 0,
                          NULL, NULL, NULL, NULL, NULL, &result);
    if (rc == 0 && result != 0) (void)mojolearn_result_free(result);
    return rc;
}

/* the run refused with `words` in its text */
static void da_refused(int64_t pf, int64_t ph, int64_t vendor, int64_t ordinal, float *host, const char *words,
                       const char *what) {
    da_managed in;
    da_tensor(&in, host, vendor, ordinal);
    int64_t rc = da_run(pf, ph, &in);
    CHECK(rc != 0, "device_array %s: a Program run on device arrays was not refused", what);
    if (rc != 0) {
        CHECK(strstr(last_error(), words) != NULL, "device_array %s: refused in other words: %s", what, last_error());
        printf("capi_smoke: refused as expected (device_array %s): %s\n", what, last_error());
    }
}

static const char *da_foreign(int k, int32_t *device_type, int32_t *ordinal);

static void device_array_case(void) {
    int64_t family = 0, state = 0;
    OK(nn1_session(0, &family, &state));
    if (state == 0) return;
    static const float x[4] = {0.5f, -1.5f, 2.0f, -0.25f};
    int64_t xid = nn1_tensor(family, state, x, 1, 4, 0);
    int64_t pf = 0;
    int64_t ph = nn1b_capture(family, state, xid, nn1b_unary(family, state, NN1B_Q_RELU, xid), &pf);
    if (ph == 0) {
        OK(mojolearn_member_free(family, state));
        return;
    }
    /* never read as device memory: every case below is refused before an address is used */
    static float host[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (column_device == MOJOLEARN_DEVICE_CPU) {
        da_refused(pf, ph, MOJOLEARN_VENDOR_CUDA, 0, host,
                   "a device array cannot be read by this library, the CPU library (it reads host arrays only)",
                   "cpu library");
    } else {
        int64_t other = column_vendor == MOJOLEARN_VENDOR_CUDA ? MOJOLEARN_VENDOR_HIP : MOJOLEARN_VENDOR_CUDA;
        da_refused(pf, ph, other, 0, host, "cannot be read by this library, which runs on", "another vendor");
        if (column_vendor == MOJOLEARN_VENDOR_CUDA || column_vendor == MOJOLEARN_VENDOR_HIP)
            da_refused(pf, ph, column_vendor, 1, host, "device 1 cannot be read by this library, which runs on",
                       "another ordinal");
    }
    /* a device array where the method reads host arrays (Session.tensor): one of this library's own device is brought home
     * once by the core (lane w1452; it needs device memory, so the verify runs it), any other refused at the C entry before
     * its address is read, every column */
    for (int k = 0; k < 2; k++) {
        int32_t device_type = 0, ordinal = 0;
        const char *words = da_foreign(k, &device_type, &ordinal);
        da_managed d;
        da_tensor(&d, host, MOJOLEARN_VENDOR_CUDA, ordinal);
        d.dl_tensor.device_type = device_type;
        int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL};
        double numbers[1] = {0.0};
        int64_t integers[1] = {0};
        const void *arrays[1] = {&d};
        int64_t ranks[1] = {0};
        const int64_t *shapes[1] = {NULL};
        int64_t dtypes[1] = {MOJOLEARN_LAYOUT_DLPACK};
        int64_t id = 0;
        void *dsts[1] = {&id};
        int64_t dst_ranks[1] = {0};
        int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_I64};
        int64_t rc = nn1_call(family, state, NN1_Q_TENSOR, 1, kinds, numbers, integers, NULL, NULL, 1, arrays, ranks,
                              shapes, dtypes, 1, dsts, dst_ranks, NULL, dst_dtypes, NULL, NULL);
        CHECK(rc != 0, "device_array host method: Session.tensor of another device's array was not refused");
        if (rc != 0)
            CHECK(strstr(last_error(), words) != NULL, "device_array host method: refused in other words: %s", last_error());
    }
    /* lane w687a: the C entry's two refusals of the direct form, every column (before any library reads an address):
     * a caller's own device record (MOJOLEARN_LAYOUT_DEVICE without MOJOLEARN_LAYOUT_DLPACK: the record is the core's),
     * and the direct form's word with a NULL tensor (an owner freed or handed on before the call) */
    {
        static int64_t record[22] = {0};
        const void *arrays[1] = {record};
        int64_t ranks[1] = {2};
        const int64_t *shapes[1] = {da_shape};
        int64_t dtypes[1] = {MOJOLEARN_LAYOUT_DEVICE | MOJOLEARN_DTYPE_F32};
        int64_t result = 0;
        int64_t rc = nn1_call(pf, ph, NN1_Q_PROGRAM_RUN, 0, NULL, NULL, NULL, NULL, NULL, 1, arrays, ranks, shapes,
                              dtypes, 0, NULL, NULL, NULL, NULL, NULL, &result);
        CHECK(rc != 0, "device_array caller record: a caller's MOJOLEARN_LAYOUT_DEVICE word was not refused");
        if (rc != 0)
            CHECK(strstr(last_error(), "the device record is the core's own") != NULL,
                  "device_array caller record: refused in other words: %s", last_error());
        else if (result != 0)
            (void)mojolearn_result_free(result);
        arrays[0] = NULL;
        ranks[0] = 0;
        shapes[0] = NULL;
        dtypes[0] = MOJOLEARN_LAYOUT_DLPACK;
        result = 0;
        rc = nn1_call(pf, ph, NN1_Q_PROGRAM_RUN, 0, NULL, NULL, NULL, NULL, NULL, 1, arrays, ranks, shapes, dtypes, 0,
                      NULL, NULL, NULL, NULL, NULL, &result);
        CHECK(rc != 0, "device_array NULL tensor: the direct form with a NULL tensor was not refused");
        if (rc != 0)
            CHECK(strstr(last_error(), "a DLPack tensor given as NULL") != NULL,
                  "device_array NULL tensor: refused in other words: %s", last_error());
        else if (result != 0)
            (void)mojolearn_result_free(result);
    }
    OK(mojolearn_member_free(pf, ph));
    OK(mojolearn_member_free(family, state));
}

/* ---- lane w703b: an optimizer's gradients (and parameters) as DLPack tensors in the array block: SGD.step and the
 * GradScaler's unscale_ / step over arrays, SGD.step over a Sequential's own parameters (the C form module=).
 *
 *   every column  a HOST tensor (kDLCPU) is unscaled and stepped in place: p = [2, -1], the scale 4, the scaled gradient
 *                 [4, -8], so g = [1, -2] and SGD(lr=0.5) gives p - 0.5 g = [1.5, 0], exact in binary (PyTorch's
 *                 GradScaler.step: unscale_, then the optimizer's step); a device gradient beside a host parameter is
 *                 refused: one step reads and writes one memory
 *   cpu column    a CUDA tensor refused: "a device array cannot be read by this library, the CPU library ..."
 *   gpu column    a tensor of another vendor, and of this one on device 1, refused: "cannot be read by this library,
 *                 which runs on"
 * No refusal writes a value or marks the optimizer unscaled (the served step after them divides by the scale once). The
 * step that reads a device tensor on its own GPU needs device memory no C function hands out: the verify lends it, through
 * the same C functions (identity.grad-scaler-arrays.*.lent, identity.sequential-parameters-live.*.lent). */

enum { DA_Q_STEP = 1, DA_Q_GS_UNSCALE = 41, DA_Q_GS_STEP = 42, DA_Q_SEQ_LOAD = 115, DA_Q_SEQ_STATE = 114 };

/* one array of a block: dense host words, or a DLPack tensor (rank 0, no shape, MOJOLEARN_LAYOUT_DLPACK) */
typedef struct {
    const void *array;
    int64_t rank;
    const int64_t *shape;
    int64_t dtype;
} da_entry;

static int64_t da_two[1] = {2}, da_six[1] = {6};

/* `m` a float32 vector tensor of `extent` over `data`: `device_type` 1 kDLCPU, 2 kDLCUDA, 10 kDLROCM */
static da_entry da_vector(da_managed *m, void *data, int64_t *extent, int32_t device_type, int32_t ordinal) {
    da_tensor(m, data, MOJOLEARN_VENDOR_CUDA, ordinal);
    m->dl_tensor.device_type = device_type;
    m->dl_tensor.ndim = 1;
    m->dl_tensor.shape = extent;
    da_entry e = {m, 0, NULL, MOJOLEARN_LAYOUT_DLPACK};
    return e;
}

/* method `query` of an optimizer or a GradScaler over `n` arrays; `optimizer` not 0: the scaler's optimizer value */
static int64_t da_optim(int64_t family, int64_t state, int64_t query, int64_t optimizer, int64_t n, const da_entry *e) {
    const void *arrays[2];
    int64_t ranks[2], dtypes[2];
    const int64_t *shapes[2];
    for (int64_t i = 0; i < n; i++) {
        arrays[i] = e[i].array;
        ranks[i] = e[i].rank;
        shapes[i] = e[i].shape;
        dtypes[i] = e[i].dtype;
    }
    const char *keys[1] = {"optimizer"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    double numbers[1] = {0.0};
    int64_t integers[1] = {optimizer};
    int64_t nk = optimizer != 0 ? 1 : 0, result = 0;
    int64_t rc = mojolearn_member_call_named(
        family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
        MOJOLEARN_DTYPE_F32, nk, nk ? keys : NULL, nk ? kinds : NULL, nk ? numbers : NULL, nk ? integers : NULL, NULL,
        NULL, NULL, n, NULL, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL, query + 1, NULL, &result);
    if (rc == 0 && result != 0) (void)mojolearn_result_free(result);
    return rc;
}

/* the call refused with `words` in its text */
static void da_optim_refused(int64_t family, int64_t state, int64_t query, int64_t optimizer, int64_t n,
                             const da_entry *e, const char *words, const char *what) {
    int64_t rc = da_optim(family, state, query, optimizer, n, e);
    CHECK(rc != 0, "device_array %s: not refused", what);
    if (rc != 0) {
        CHECK(strstr(last_error(), words) != NULL, "device_array %s: refused in other words: %s", what, last_error());
        printf("capi_smoke: refused as expected (device_array %s): %s\n", what, last_error());
    }
}

/* a device this library cannot read: its DLPack type and ordinal, and the words of the refusal */
static const char *da_foreign(int k, int32_t *device_type, int32_t *ordinal) {
    int hip = column_vendor == MOJOLEARN_VENDOR_HIP;
    int cuda = column_vendor == MOJOLEARN_VENDOR_CUDA;
    if (column_device == MOJOLEARN_DEVICE_CPU) {
        *device_type = k == 0 ? 2 : 10;
        *ordinal = 0;
        return "a device array cannot be read by this library, the CPU library (it reads host arrays only)";
    }
    *device_type = k == 0 ? (cuda ? 10 : 2) : (hip ? 10 : 2);
    *ordinal = k == 0 ? 0 : 1;
    return "cannot be read by this library, which runs on";
}

static void da_optimizer_arrays_case(void) {
    int64_t of = -1, opt = 0, gf = -1, scaler = 0, result = 0;
    const char *lr[1] = {"lr"};
    const char *init[1] = {"init_scale"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
    double half[1] = {0.5}, four[1] = {4.0};
    int64_t ints[1] = {0};
    OK(n2b_new("SGD", 1, lr, kinds, half, ints, &of, &opt));
    OK(n2b_new("GradScaler", 1, init, kinds, four, ints, &gf, &scaler));
    if (opt == 0 || scaler == 0) return;
    float p[2] = {2.0f, -1.0f}, g[2] = {4.0f, -8.0f};
    float *bind[1] = {p};
    OK(n2b2_call(of, opt, N2B2_BIND, 0, NULL, NULL, NULL, NULL, NULL, 1, bind, da_two, &result));
    if (result) mojolearn_result_free(result);
    da_managed pt, gt;
    for (int k = 0; k < 2; k++) {
        int32_t device_type = 0, ordinal = 0;
        const char *words = da_foreign(k, &device_type, &ordinal);
        da_entry both[2] = {da_vector(&pt, p, da_two, device_type, ordinal), da_vector(&gt, g, da_two, device_type, ordinal)};
        da_optim_refused(of, opt, DA_Q_STEP, 0, 2, both, words, "SGD.step over device tensors");
        da_optim_refused(gf, scaler, DA_Q_GS_UNSCALE, opt, 1, &both[1], words, "GradScaler.unscale_ of a device gradient");
        da_optim_refused(gf, scaler, DA_Q_GS_STEP, opt, 2, both, words, "GradScaler.step over device tensors");
        da_entry mixed[2] = {{p, 1, da_two, MOJOLEARN_DTYPE_F32}, both[1]};
        words = "give the parameters and the gradients all on the device or all on the host";
        da_optim_refused(of, opt, DA_Q_STEP, 0, 2, mixed, words, "SGD.step, a host parameter with a device gradient");
        da_optim_refused(gf, scaler, DA_Q_GS_STEP, opt, 2, mixed, words,
                         "GradScaler.step, a host parameter with a device gradient");
    }
    CHECK(p[0] == 2.0f && p[1] == -1.0f && g[0] == 4.0f && g[1] == -8.0f,
          "device_array: a refused step wrote p [%g, %g], g [%g, %g]", p[0], p[1], g[0], g[1]);
    da_entry host[2] = {da_vector(&pt, p, da_two, 1, 0), da_vector(&gt, g, da_two, 1, 0)};
    OK(da_optim(gf, scaler, DA_Q_GS_STEP, opt, 2, host));
    CHECK(g[0] == 1.0f && g[1] == -2.0f, "GradScaler.step: g = [%g, %g] (expected [1, -2], unscaled in place)", g[0], g[1]);
    CHECK(p[0] == 1.5f && p[1] == 0.0f, "GradScaler.step: p = [%g, %g] (expected [1.5, 0], in place)", p[0], p[1]);
    OK(mojolearn_member_free(gf, scaler));
    OK(mojolearn_member_free(of, opt));
}

/* one linear layer of 2 outputs over 3 inputs, W = [[0.5, -1, 0.25], [1.5, 0, -0.5]] in PyTorch's (out, in) layout, and
 * SGD(lr=0.5, module=model): the gradient is one vector in the model's parameter order, the weight's (in, out) */
static void da_optimizer_model_case(void) {
    int64_t mf = -1, model = 0, of = -1, opt = 0, result = 0;
    OK(n2b_new("Sequential", 0, NULL, NULL, NULL, NULL, &mf, &model));
    if (model == 0) return;
    const char *lk[2] = {"out_features", "bias"};
    int64_t lkk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL};
    double lnn[2] = {2.0, 0.0};
    int64_t lii[2] = {2, 0};
    OK(nn2a_method(mf, model, NN2A_Q_LINEAR, 2, lk, lkk, lnn, lii, NULL));
    static const float w[6] = {0.5f, -1.0f, 0.25f, 1.5f, 0.0f, -0.5f};
    const char *names[1] = {"0.weight"};
    const void *arrays[1] = {w};
    int64_t ranks[1] = {2}, extents[2] = {2, 3}, dtypes[1] = {MOJOLEARN_DTYPE_F32};
    const int64_t *shapes[1] = {extents};
    OK(mojolearn_member_call_named(mf, model, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 1, names, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL,
                                   DA_Q_SEQ_LOAD + 1, NULL, &result));
    if (result) mojolearn_result_free(result);
    const char *ok[2] = {"lr", "module"};
    int64_t okk[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_ESTIMATOR};
    double onn[2] = {0.5, 0.0};
    int64_t oii[2] = {0, model};
    OK(n2b_new("SGD", 2, ok, okk, onn, oii, &of, &opt));
    if (opt == 0) return;
    float g[6] = {0.25f, 1.0f, 0.5f, -0.25f, -0.5f, 0.125f}; /* G = [[0.25, 0.5, -0.5], [1, -0.25, 0.125]], (in, out) */
    da_managed gt;
    for (int k = 0; k < 2; k++) {
        int32_t device_type = 0, ordinal = 0;
        const char *words = da_foreign(k, &device_type, &ordinal);
        da_entry e = da_vector(&gt, g, da_six, device_type, ordinal);
        da_optim_refused(of, opt, DA_Q_STEP, 0, 1, &e, words, "SGD.step over a model, a device gradient");
    }
    da_entry e = da_vector(&gt, g, da_six, 1, 0);
    OK(da_optim(of, opt, DA_Q_STEP, 0, 1, &e));
    /* the model's own weight, W - 0.5 G once (a refused gradient stepped nothing) */
    static const float want[6] = {0.375f, -1.25f, 0.5f, 1.0f, 0.125f, -0.5625f};
    float got[64] = {0};
    OK(n2b_call(mf, model, DA_Q_SEQ_STATE, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, &result));
    CHECK(n2b_field(result, "0.weight", got, 4, MOJOLEARN_DTYPE_F32) == 6, "state_dict: 0.weight does not hold 6 values");
    for (int i = 0; i < 6; i++)
        CHECK(got[i] == want[i], "SGD.step over a model: 0.weight[%d] = %g (expected %g)", i, got[i], want[i]);
    if (result) mojolearn_result_free(result);
    OK(mojolearn_member_free(of, opt));
    OK(mojolearn_member_free(mf, model));
}

static void smoke_device_array(void) {
    device_array_case();
    da_optimizer_arrays_case();
    da_optimizer_model_case();
}

#endif

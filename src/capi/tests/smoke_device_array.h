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
 *   every column the same device input given to a method that reads host arrays only (Session.tensor) is refused at the
 *                C entry: "is a device array (a CUDA / ROCm DLPack tensor); this method reads host arrays only"
 * Lane w687 (ABI 17): every device array here is a DLPack tensor given as itself (MOJOLEARN_LAYOUT_DLPACK), described
 * by the core; the run is given its one input only (the n_in form).
 *
 * No device memory is touched: every refusal comes before an address is read (the descriptors' data point at a host
 * buffer that is never dereferenced as device memory). The run that does read a device array is checked natively,
 * checks/native_tests/program_device_input_check.mojo (`# native-check: gpu`), with its fault arm
 * autograd/sabotage/device_input_count.patch (tools/identity_lanes/native_faults.checks).
 * One part, serial by nature (three refusals of one library load).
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
    /* a device array where the method reads host arrays only (Session.tensor): the C entry's refusal, every column */
    {
        da_managed d;
        da_tensor(&d, host, column_vendor == MOJOLEARN_VENDOR_HIP ? MOJOLEARN_VENDOR_HIP : MOJOLEARN_VENDOR_CUDA, 0);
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
        CHECK(rc != 0, "device_array host-only method: Session.tensor of a device array was not refused");
        if (rc != 0)
            CHECK(strstr(last_error(), "is a device array (a CUDA / ROCm DLPack tensor); this method reads host arrays "
                                       "only") != NULL,
                  "device_array host-only method: refused in other words: %s", last_error());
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

static void smoke_device_array(void) { device_array_case(); }

#endif

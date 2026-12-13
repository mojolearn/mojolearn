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
 *   cpu column   a captured relu Program's run with one input and one output, each a mojolearn_device_array (vendor
 *                CUDA, device 0) whose dtype word is float32 | MOJOLEARN_LAYOUT_DEVICE: refused "a device array cannot be
 *                read by this library, the CPU library (it reads host arrays only)"
 *   gpu column   the same run with arrays of ANOTHER VENDOR (HIP on a CUDA library, CUDA on a HIP or Metal one), and on a
 *                CUDA / HIP library arrays of its own vendor on device 1: each refused "cannot be read by this library,
 *                which runs on"
 *   every column the same device input given to a method that reads host arrays only (Session.tensor) is refused at the
 *                C entry: "is a device array (MOJOLEARN_LAYOUT_DEVICE); this method reads host arrays only"
 *
 * No device memory is touched: every refusal comes before an address is read (the descriptors' data point at a host
 * buffer that is never dereferenced as device memory). The run that does read a device array is checked natively,
 * checks/native_tests/program_device_input_check.mojo (`# native-check: gpu`), with its fault arm
 * autograd/sabotage/device_input_count.patch (tools/identity_lanes/native_faults.checks).
 * One part, serial by nature (three refusals of one library load).
 */
#ifndef MOJOLEARN_SMOKE_DEVICE_ARRAY_H
#define MOJOLEARN_SMOKE_DEVICE_ARRAY_H

/* a (1, 4) float32 C-order descriptor on `vendor` device `ordinal` (data: an address never read as device memory) */
static void da_descriptor(mojolearn_device_array *d, void *data, int64_t vendor, int64_t ordinal) {
    memset(d, 0, sizeof *d);
    d->data = data;
    d->dtype = MOJOLEARN_DTYPE_F32;
    d->rank = 2;
    d->vendor = vendor;
    d->ordinal = ordinal;
    d->stream = 0;
    d->extent0 = 1;
    d->extent1 = 4;
    d->stride0 = 4 * (int64_t)sizeof(float);
    d->stride1 = (int64_t)sizeof(float);
}

/* Program.run on device arrays: the input, then one device array for the program's one output (the header's block form) */
static int64_t da_run(int64_t pf, int64_t ph, mojolearn_device_array *in, mojolearn_device_array *out) {
    const void *arrays[2] = {in, out};
    int64_t ranks[2] = {2, 2};
    int64_t extents[2] = {1, 4};
    const int64_t *shapes[2] = {extents, extents};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32 | MOJOLEARN_LAYOUT_DEVICE, MOJOLEARN_DTYPE_F32 | MOJOLEARN_LAYOUT_DEVICE};
    return nn1_call(pf, ph, NN1_Q_PROGRAM_RUN, 0, NULL, NULL, NULL, NULL, NULL, 2, arrays, ranks, shapes, dtypes, 0, NULL,
                    NULL, NULL, NULL, NULL, NULL);
}

/* the run refused with `words` in its text */
static void da_refused(int64_t pf, int64_t ph, int64_t vendor, int64_t ordinal, float *host, const char *words,
                       const char *what) {
    mojolearn_device_array in, out;
    da_descriptor(&in, host, vendor, ordinal);
    da_descriptor(&out, host + 4, vendor, ordinal);
    int64_t rc = da_run(pf, ph, &in, &out);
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
        mojolearn_device_array d;
        da_descriptor(&d, host, column_vendor, 0);
        int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL};
        double numbers[1] = {0.0};
        int64_t integers[1] = {0};
        const void *arrays[1] = {&d};
        int64_t ranks[1] = {2};
        int64_t extents[2] = {1, 4};
        const int64_t *shapes[1] = {extents};
        int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32 | MOJOLEARN_LAYOUT_DEVICE};
        int64_t id = 0;
        void *dsts[1] = {&id};
        int64_t dst_ranks[1] = {0};
        int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_I64};
        int64_t rc = nn1_call(family, state, NN1_Q_TENSOR, 1, kinds, numbers, integers, NULL, NULL, 1, arrays, ranks,
                              shapes, dtypes, 1, dsts, dst_ranks, NULL, dst_dtypes, NULL, NULL);
        CHECK(rc != 0, "device_array host-only method: Session.tensor of a device array was not refused");
        if (rc != 0)
            CHECK(strstr(last_error(), "is a device array (MOJOLEARN_LAYOUT_DEVICE); this method reads host arrays only")
                      != NULL,
                  "device_array host-only method: refused in other words: %s", last_error());
    }
    OK(mojolearn_member_free(pf, ph));
    OK(mojolearn_member_free(family, state));
}

static void smoke_device_array(void) { device_array_case(); }

#endif

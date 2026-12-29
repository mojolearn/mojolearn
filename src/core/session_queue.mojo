# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FAMILIES THAT RUN ON THE SESSION'S QUEUE (lane w891, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2),
a leaf: the slot names of the process contexts (core/neural_context.mojo `process_ctx`) that ARE the session's one context
(core/session_context.mojo `sequence_ctx`), not a context of their own.

WHY. A function reads a session's tensor where it lies (its schema's "device_read") only on the queue that wrote the
tensor, and a Metal kernel reads only a buffer of its own context (autograd/function_lend.mojo ONE QUEUE). A family whose
slot is listed here meets both for every call, lent or not, with no choice of a context anywhere in its runs: the slot's
root context is made ONCE per process, and for these names it is made as a copy of the session's.

THE ONE WAY (lane w898, 2026-12-25: the integration of lanes w889, w890 and w891, which had each written one). Every family
that reads a lent array is listed here. What this replaced, each deleted with its call sites moved:
  lane w880's and w889's choice at each run   `sequence_ctx() if lent else process_ctx[slot]()` (x_fft `fft_program_ctx`,
                                              core/lent_operand.mojo `lent_ctx`): one branch a call, lent or not
  lane w890's lend of a slot for one call     core/neural_context.mojo `ctx_lend` / `ctx_lend_back`: two waits, two
                                              stores and the x_decomp pool's exchange of its idle buffers, twice a lent call
With the slot's context the session's from its first creation, a lent call and an ordinary call pay the same published
read of `process_ctx` they always paid, and nothing else.

WHAT AN ORDINARY CALL PAYS (audited by lane w905, 2026-12-25). In a process with no session, or whose session has nothing
queued: nothing. The published read of `process_ctx` is unchanged; the choice is a compile-time word of the cold first
creation. The kernels, their order and the waits are the same. Two threads never ran two families side by side on device
0, listed or not: every public operation holds the device's one device-work record for its device work
(core/device_work_lock.mojo), so one queue in place of two serializes nothing that ran at once.
WITH A SESSION'S WORK STILL QUEUED (an operation of a session returns before its kernels end: sequence/exec_device.mojo
`launch` enqueues, `sync` alone waits; a function node ends with its entry's wait and leaves nothing) a call of a listed
family on device 0 waits for that work too, at its first `ctx.synchronize()`: at most once a call, since nobody can queue
more while it holds the record. On a queue of its own it shared the device with that work and waited for its own alone. So a
slot is listed only for a family that READS A LENT ARRAY, and a name that estimators which read none also use is not a
family's name: it is split. Two cannot be: the estimators on x_decomp's pool and the fits on x_prep's store (whose context is
the session's too, x_prep/store_slot.mojo) share those buffers, which are of one context, with the functions; they pay it.
WHY NO CHOICE A CALL (lane w905a). Keeping a second context for the calls that lend nothing needs the choice at every
`process_ctx` of an entry, below its admission, and everything a family keeps between calls is of ONE context: scipy.fft's
device tables (x_fft/device/fft_device.mojo `_device_table`, one entry a table, replaced when the context differs) and
x_decomp's pool of idle buffers (x_decomp/pool_slot.mojo) would be uploaded again, or searched by context, by ordinary
calls. What the wait costs beside a busy session is a measurement (docs/plans/OPEN_WORK_0.9.2.md section G).

A context of a device plan's root above 0 stays the slot's own (a session runs on device 0).

ONE NAME A MODE. A fast library serves numeric_mode='identical' from the identical library in the same process
(core/column_forward.mojo), and each mode has a session context of its own. A listed name both modes spell would be the
context of whichever library asked first, and the other's lent calls would run on a queue that does not follow its session.

TO ADD A FAMILY: its slot's name here (or in core/science_ctx_slots.mojo, the names of mcrisk, portfolio, neuralops and the
cluster functions), one a mode, taken from here by the family, and one line of `on_session_queue`
(checks/native_tests/session_queue_check.mojo gains the same line). No state."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.science_ctx_slots import on_science_queue
from core.structured_context import STRUCTURED_CTX_SLOT

#: the pairwise distances and the points of scipy.spatial (spatial/)
comptime DISTANCE_CTX_SLOT: StaticString = ("MojolearnDistanceContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnDistanceContextFastV1")
#: scipy.ndimage and the image functions (image/)
comptime IMAGE_CTX_SLOT: StaticString = ("MojolearnImageContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnImageContextFastV1")
#: the cumulative functions of an array (autograd/array_cum_entry.mojo)
comptime ARRAY_CUM_CTX_SLOT: StaticString = ("MojolearnArrayCumContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnArrayCumContextFastV1")
#: the astronomy functions (astro/device.mojo)
comptime ASTRO_CTX_SLOT: StaticString = ("MojolearnAstroContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnAstroContextFastV1")
#: the tail tables, the elementwise groups, the distributions and a ufunc's `where`: a name of these functions' own. The
#: core's slot (core/core_devctx_slot.mojo CORE_DEVCTX_SLOT) is not listed: auto-ARIMA, the dummy estimators, the parallel
#: base entry and the fold store use it and read no lent array, and a fast library's fold reader spells it in the identical
#: mode's name (model_selection/msel_device_x.mojo MSEL_FOLD_CONTEXT_SLOT)
comptime SPECIAL_TABLES_CTX_SLOT: StaticString = ("MojolearnSpecialTablesContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnSpecialTablesContextFastV1")
#: the special functions of one array and of two (core/special_fn_entry.mojo)
comptime SPECIAL_FN_CTX_SLOT: StaticString = ("MojolearnSpecialFnContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnSpecialFnContextFastV1")
#: logsumexp, softmax and log_softmax (core/lse_fn_run.mojo)
comptime SPECIAL_LSE_CTX_SLOT: StaticString = ("MojolearnSpecialLseContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnSpecialLseContextFastV1")
#: scipy.fft (x_fft/device/fft_device.mojo), whose programs signal's runs call too
comptime FFT_CTX_SLOT: StaticString = ("MojolearnXFftContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXFftContextFastV1")
#: scipy.signal (signal/device/sig_device.mojo)
comptime SIGNAL_CTX_SLOT: StaticString = ("MojolearnXSignalContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXSignalContextFastV1")
#: the decompositions and the linear algebra's kit (x_decomp/device.mojo `xd_ctx`; lane w905: one name a mode, it was one
#: name for both. The kit's idle buffers and stages belong to this context, so their slots, x_decomp/pool_slot.mojo
#: X_DECOMP_POOL, device.mojo X_DECOMP_STAGE and resident.mojo GRP_STAGE, must be one a mode with it)
comptime XDECOMP_CTX_SLOT: StaticString = ("MojolearnXDecompContextIdenticalV4"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXDecompContextFastV4")
#: linalg.expm and expm_multiply below order 64 (pkpd/pkpd_device_run.mojo): a name of those two runs' own. The simulation
#: reads no lent array and keeps the context of the pharmacometrics (`pkpd_ctx`)
comptime PKPD_EXPM_CTX_SLOT: StaticString = ("MojolearnPkpdExpmContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnPkpdExpmContextFastV1")
#: scipy.optimize and scipy.integrate (optimize/device.mojo `_opt_ctx`), and qmc_quad's draws (randstreams/device.mojo). Their
#: least squares run on the linear algebra's context (x_decomp/linalg_public_device.mojo, XDECOMP_CTX_SLOT)
comptime OPTIMIZE_CTX_SLOT: StaticString = ("MojolearnOptimizeContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnOptimizeContextFastV1")
#: StandardScaler and MinMaxScaler (preprocessing/estimator.mojo, x_prep/prep_member_store.mojo), whose fits, batches and
#: transforms read a session's X: the same two names as before (lane w999). Their NaN programs and the hand-off slots were on
#: the session's context already (x_prep/store_slot.mojo), so a call's whole work follows one queue
comptime PREPROCESSING_CTX_SLOT: StaticString = ("MojolearnPreprocessingContextIdenticalV3"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnPreprocessingContextFastV3")
#: the kernel SVMs (svm/estimator.mojo) and the Gaussian processes (gaussian_process/estimator.mojo, classifier.mojo), which
#: read a hand-off X and a search's fold where the slot lies (model_selection/device_query_x.mojo). The SVMs' name is their
#: own: isolation_forest/estimator.mojo keeps the one it shared with them, and its own queue
comptime SVM_CTX_SLOT: StaticString = ("MojolearnKernelSvmContextIdenticalV3"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnKernelSvmContextOtherV3")
comptime GP_CTX_SLOT: StaticString = ("MojolearnGpContextIdenticalV3"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnGpContextOtherV3")


def on_session_queue(name: StaticString) -> Bool:
    """Whether the process context `name` is the session's own (module note). Evaluated at compile time."""
    return (name == STRUCTURED_CTX_SLOT or name == DISTANCE_CTX_SLOT or name == IMAGE_CTX_SLOT
            or name == SVM_CTX_SLOT or name == GP_CTX_SLOT
            or name == ARRAY_CUM_CTX_SLOT or name == ASTRO_CTX_SLOT or name == SPECIAL_TABLES_CTX_SLOT
            or name == SPECIAL_FN_CTX_SLOT or name == SPECIAL_LSE_CTX_SLOT or name == FFT_CTX_SLOT
            or name == SIGNAL_CTX_SLOT or name == XDECOMP_CTX_SLOT or name == PKPD_EXPM_CTX_SLOT
            or name == OPTIMIZE_CTX_SLOT or name == PREPROCESSING_CTX_SLOT or on_science_queue(name))

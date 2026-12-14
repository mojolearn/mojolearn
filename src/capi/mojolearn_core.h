/* SPDX-License-Identifier: Apache-2.0
 *
 * mojolearn_core.h: THE FLAT C API OF THE MOJOLEARN CORE (lane CAPI, 2026-12-05).
 *
 * A second language (R first) uses the core through this header and the shared library
 * libmojolearn_core (capi/mojolearn_core_capi.mojo), with nothing of the Python adapter (bindings/)
 * and no Python in the process. Plain C types only: int64_t, double, pointers. No struct is shared
 * with Mojo; the core builds its own call record (core/member_abi.mojo `MemberCall`) inside the library
 * from the flat arguments below. capi/README.md is the narrative; every rule that binds a caller is here.
 *
 * ONE GENERIC MEMBER SURFACE. Every estimator family of the core is a MEMBER (core/member_abi.mojo):
 * one entry per family, selected by MOJOLEARN_FAMILY_*, driven by MOJOLEARN_OP_* operations. There is
 * no function per estimator: the family's hyperparameters travel as an array of doubles in the order
 * the family documents beside its entry (capi/README.md lists the four first-slice families). A family
 * this library cannot route is refused at mojolearn_member_new (and by mojolearn_member_route_check)
 * with a text, never by a missing symbol.
 *
 * RETURN AND ERRORS. Every function except the two info functions returns 0 on success and nonzero on
 * a refusal (1: the core refused, its text is kept; 2: this library refused the arguments before the
 * core, its text is kept too). After a nonzero return, mojolearn_core_last_error gives the UTF-8 text,
 * the same words the core reports through its descriptor error sink today (the Python adapter raises
 * them as exceptions). The text is kept PER CALLING THREAD (keyed by pthread_self): a refusal on one
 * thread never overwrites another thread's, and a refusal at mojolearn_member_new has no handle yet, so
 * a per-handle text could not carry it. A successful call does NOT clear it (as errno): read it only
 * after a nonzero return. ABI 11 (decision (n)): a refusal of the core (return 1) ALWAYS begins with the Python
 * exception class of the existing Python package's refusal and a colon ("ValueError: Input X contains NaN or infinity
 * (...)", "TypeError: ...", "NotImplementedError: ..."), so an adapter raises that class from the text's first word.
 *
 * OWNERSHIP AND LIFETIME.
 *   - Every array is CALLER-OWNED, dense, C (row-major) order, `rows` x `cols` elements of the dtype
 *     given beside it. An input (x, y, weights, params) is BORROWED FOR THE CALL ONLY: the library keeps
 *     no pointer into it after the call returns (a fit of a kind that would keep one, MEMBER_BORROWS_FIT,
 *     is made to copy its rows before mojolearn_member_fit returns). An output (dst) is written during
 *     the call only. THE ONE EXCEPTION (ABI 11, decision (q)): a construction ARRAY of at least
 *     MOJOLEARN_LENT_MIN_ELEMENTS float64 elements or-ed with MOJOLEARN_VALUE_LENT is borrowed for the STATE'S LIFE (the
 *     LENT rule beside MOJOLEARN_VALUE_LENT: the adapter keeps it alive and unmodified until the state, and every state
 *     cloned from it, is freed or that parameter is set again).
 *   - The STATE is an OPAQUE integer handle (never 0) minted by mojolearn_member_new or
 *     mojolearn_estimator_new_named and OWNED BY THE CORE (its state table, which keeps the state's route,
 *     resolved once when the state is made) until mojolearn_member_free. A handle that was freed, or that
 *     another family minted, is refused in words by the table's generation check; it is never a dangling
 *     pointer. Free each state exactly once (an R finalizer). A state may be used from one thread at a time.
 *   - mojolearn_member_export COPIES a fitted block into the caller's buffer: the copy is the caller's.
 *
 * DTYPES (MOJOLEARN_DTYPE_*). The members take: X float32; y float32 (a regressor's targets) or int32 class
 * codes 0 .. classes-1 (a classifier); sample weights float32; outputs float32 (transform, regression predict,
 * predict_proba) or int32 (cluster labels, class codes). Ask mojolearn_member_outputs for an output's width and
 * dtype before allocating it.
 * WHAT THE CORE CONVERTS (ABI 6, lane CORE-ADMIT): sample weights of MOJOLEARN_DTYPE_F64 (weights_dtype), cast once
 * like X; a classifier's y as the caller's NUMERIC labels (classes = MOJOLEARN_CLASSES_LABELS: float32 / float64 /
 * int32 / int64 labels, encoded by the core, which keeps the sorted classes as the attribute "classes_", writes
 * PREDICT as labels and takes SCORE's y as labels); and every OUTPUT in the dtype and layout the caller names in
 * dst_dtype: float64 for a float output, int64 for an integer one (or the labels' dtype), or-ed with
 * MOJOLEARN_LAYOUT_COLUMN_MAJOR for a column-major dst (an R matrix), written once by the core over the host's cores.
 * A float32 / int32 row-major dst is written by the member itself, as before.
 * FLOAT64, INTEGER AND COLUMN-MAJOR X (ABI 5): an X of MOJOLEARN_DTYPE_F64 / _I32 / _I64, or any X whose dtype
 * word carries MOJOLEARN_LAYOUT_COLUMN_MAJOR (an R or Julia matrix as it is), and a float64 or column-major float
 * y, are cast by the core ONCE per call into dense row-major float32 (core/member_host_door.mojo `member_host_cast`
 * over core/admitted_input.mojo `admitted_cast_f32`: the Python door's cast and its float64 overflow refusal, split
 * over the host's cores, no zero-fill pass), so no adapter copies them. A float32 row-major X (and a column-major
 * one of one row or one column: the same layout) is read as it is (no copy). An int32 y is class codes, never cast.
 *
 * ADMISSION. Before each fit and call the library makes the input checks the Python doors make and the
 * members leave to their caller (core/member_host_surface.mojo `member_host_admit`), with the same words:
 * an empty X; a NaN or infinity in X (LinearRegression, Ridge, the forests; KMeans' kernel tests X itself;
 * the scalers take NaN as data); a non-finite float y; a forest classifier's codes outside 0 .. classes-1;
 * non-finite (and, for the forests, negative) sample weights. Dtype and shape refusals are the members'
 * own.
 *
 * DEVICE AND NUMERIC MODE (ABI 7). ONE LIBRARY PER COLUMN AND MODE, as the GPU wheels ship one binary set per
 * tier (tools/ops/capi_build.sh --target T --mode M; core/member_route_rule.mojo):
 *     libmojolearn_core                      the CPU column, identical
 *     libmojolearn_core_<T>_identical        a GPU column, T = metal | sm_80 | sm_89 | gfx942
 *     libmojolearn_core_<T>_fast             the same GPU column, fast
 * A library serves its OWN column: every call runs on its device, with its kernels (the host tables, or one GPU
 * vendor's: core/member_route_resolve.mojo, the same rows the Python adapter's member doors fill), so a state is
 * used with the library that made it. mojolearn_core_column says which column a loaded library is. `device` of
 * mojolearn_member_new (and a schema estimator's or function's `device` parameter) is MOJOLEARN_DEVICE_DEFAULT
 * (None: the library's column), or a device. MOJOLEARN_DEVICE_GPU asked of the CPU library is refused in words
 * (there is no GPU there). MOJOLEARN_DEVICE_CPU asked of a GPU library is SERVED, as the Python package served it
 * (2026-12-09, same ABI 15, amended meaning): the GPU library opens the CPU column's library libmojolearn_core
 * (.so / .dylib) from ITS OWN directory, once per process, and forwards the call whole to that library's entry of
 * the same name; the state it makes is a CPU state, and every later call of it through the GPU library is forwarded
 * the same way (one compare per call; core/column_forward.mojo). So is a load of a model saved from a CPU state, and
 * a construction whose nested estimators are all CPU states; nested estimators of both columns are refused naming
 * both. When libmojolearn_core is not beside the GPU library the refusal names the file and the directory it was
 * looked for in. Install the two libraries (and the Mojo runtime) in one directory: they share the core's named
 * process slots (the state table, the RESULT store, the last error). No CPU route is ever substituted for a missing
 * GPU kernel: device None and device GPU run on the GPU library's own column. The numeric mode is the library's: `numeric_mode`
 * None or the library's own runs; `fast` asked of an identical library is answered by its identical kernels, on
 * every platform (the Python selector's answer where the loaded set has no fast binaries: a column's fast kernels are
 * its other library); `identical` asked of a FAST GPU library is SERVED the same way as device='cpu' (2026-12-09):
 * the fast library opens its column's identical library (its own file name with `_fast` changed to `_identical`)
 * from its own directory and forwards the call, and every later call of the state it made (a construction, a load of
 * a model saved in `identical`, a function with no fast kernel); when that library is not beside it the refusal
 * names the file and the directory. mojolearn_member_capabilities' *modes then names both modes. An adapter never
 * loads a second library itself, for device='cpu' or for `identical` (the library it loaded forwards).
 * On a GPU column the member's device kernels upload the caller's host buffers ONCE per call (inside the call,
 * as under the Python door) on the library's process-lifetime device context (created at the first GPU member,
 * never per call); no host step runs inside the GPU fit, transform or predict (the input cast and the admission
 * scans below run before the member call, as the Python door's UNPACK does; on a GPU column X's finite test is made
 * where the Python GPU door makes it: by the member or its device entry, core/member_host_surface.mojo
 * `member_host_x_deferred`).
 *
 * THREADS (ABI 9 amended, lane P3-W1B: the rules an adapter implements, entry by entry). The library holds no Python
 * lock and never calls back into a language. MOJOLEARN_GIL_FREE (a capability bit of mojolearn_member_capabilities,
 * kind-exact; *flags of mojolearn_function_describe) is the core's word for "traced: its host state has its own
 * locks", so calls of it may run on several threads at once; without it, "one at a time per process".
 *   - ANY TIME, ANY THREAD: mojolearn_core_abi_version, _schema_hash, _version, _column, _last_error,
 *     mojolearn_member_route_check, mojolearn_model_format (it reads the caller's bytes only),
 *     mojolearn_estimator_model_format (ABI 11: a table built into the library),
 *     and every READ OF THE SCHEMA or the function descriptions (mojolearn_estimator_count / _name / _describe /
 *     _param / _method / _attribute_info / _method_output, mojolearn_function_count / _name / _find / _describe /
 *     _param / _array / _output): they read tables built into the library and keep nothing.
 *   - CONSTRUCTION and FREE (mojolearn_member_new, mojolearn_estimator_new_named / _new_with_handles,
 *     mojolearn_member_free) may run on any thread at once: the state table takes its own lock to mint and release a
 *     handle (core/member_state_table.mojo). A nested handle given to a construction is read (its settings cloned)
 *     during the call: do not free or fit that nested state on another thread during it. mojolearn_model_load and
 *     mojolearn_estimator_clone are constructions too, except that the core takes the process-wide lock below for a
 *     load (it runs the member's NEW and IMPORT), and a clone follows the rule of a call that names its state.
 *     A meta-estimator (family MOJOLEARN_FAMILY_ENSEMBLE) CLONES its nested estimators when it is made (a nested
 *     state's construction words; a nested meta-estimator's plan deep-copied: core/meta_admit.mojo
 *     `meta_nested_of_state`): once the construction returns it shares no state with the handles it was given, which
 *     the caller may free, refit or use on any thread. (audit-p3-e1a Q3 / SHARED NEED 5)
 *   - ONE STATE IS USED FROM ONE THREAD AT A TIME: every call that names a state (fit, call, call_named, outputs,
 *     export, import, labels_restore, shape, digest, training_digest, used, attribute*, result, set_params,
 *     get_param*, grid, folds, notice, clone, class, model_save) reads and writes the state's record without a lock; two
 *     threads on one state at once are the caller's to prevent (a mutex per state handle in the adapter). Freeing a
 *     state while another thread uses it is the caller's error. mojolearn_model_save's sizing call KEEPS the built
 *     file on the state's record until its copy call (or the state's next fit, import, labels restore, set_params or
 *     free): the two calls are one operation of that state, so make them from one thread under the state's mutex
 *     (audit-p3-s1 4).
 *   - DIFFERENT STATES on different threads at once: allowed. THE CORE takes ONE PROCESS-WIDE LOCK itself
 *     (core/process_lock.mojo, re-entrant, one per process for every adapter and every core library loaded in it;
 *     wave 6 decision 5) for every call that names a state of a kind without MOJOLEARN_GIL_FREE (the state's live
 *     mask), every function call (unless its describe answers MOJOLEARN_GIL_FREE), every load
 *     (mojolearn_model_load / _model_load_as / _state_load), every construction or set_params of a meta-estimator,
 *     and the verify (run, coverage). An adapter takes no process-wide lock and decides nothing about it (the core's
 *     registries and arena state such a kind touches are process-wide, not per family: decision (b), audit-a2-rust
 *     SHARED NEED 1). mojolearn_function_outputs reads no data and calls nothing: it takes nothing. A call that a GPU
 *     library forwards to the CPU column's library (device='cpu') takes it in that library only (the one that runs
 *     it). A call that names a meta-estimator state
 *     runs its nested KINDS' member code (on clones it owns) inside that call; its kind answers MOJOLEARN_GIL_FREE only
 *     when every nested kind does (core/ensemble_member.mojo `_kind_mask`), else the core's one lock covers it. On a GPU
 *     column the core ALSO serializes the device work of every operation on one device itself
 *     (core/device_work_lock.mojo: one re-entrant lock per GPU device, taken inside the core's member and function
 *     entries; CPU columns take none): that lock protects the device's context, queues and resident caches only; it
 *     does not make a kind without MOJOLEARN_GIL_FREE safe to call concurrently (its host registries are not traced),
 *     so the core's process-wide lock stays for such a kind. A kind earns MOJOLEARN_GIL_FREE when every process-wide
 *     registry its calls reach has its own lock (core/registry_lock.mojo or a store's lock word, held for one registry
 *     step); the core's lock order is process lock -> a state's own lock -> device-work lock -> registry lock, never
 *     upward. A kind whose calls read or write ANOTHER state it keeps (an optimizer stepping a Session's tensors, a
 *     layer reading its session, a wrapper running clones of an arbitrary estimator) keeps the process lock: the
 *     one-state-one-thread rule covers one state only. A kind whose calls read another state only when the call NAMES
 *     it (Sequential: its container methods, fit(source=); Generator) runs off the process lock under its state's own
 *     core lock: a call naming no other state takes that state's lock only; a call, construction, set_params or
 *     function call whose values name such a state (ESTIMATOR, ESTIMATOR_LIST, a TREE's estimator nodes), and every
 *     set_params of one, take the process lock first, then the own lock of each such state in ascending handle order,
 *     before any value is read. A meta-estimator's operation is ONE device-work holder on a GPU column:
 *     its nested calls re-enter the lock it holds (core/meta_admit.mojo `meta_admit_plan` sets the address). A
 *     meta-estimator's CONSTRUCTION runs NEW / CAPABILITIES / FREE of its nested and default estimators' kinds (a
 *     Stacking's LogisticRegression) on the calling thread: the core holds the process lock for it. A LENT array (MOJOLEARN_VALUE_LENT) is read by the state's
 *     calls on whatever thread makes them (and by the calls of every state cloned from it, which borrows the same
 *     memory): the caller does not write it while any such call runs. The core never writes a lent array.
 *   - FUNCTIONS (mojolearn_function_call): one call at a time per process (the core's process-wide lock, taken in
 *     its call) unless mojolearn_function_describe answers MOJOLEARN_GIL_FREE in *flags (no function answers it yet);
 *     mojolearn_function_outputs takes nothing. Several threads may call different functions'
 *     describe reads at once (above).
 *   - RESULT HANDLES: minting (inside a call) and mojolearn_result_free take the result table's lock; a result may be
 *     READ (mojolearn_result_get / _shape / _count / _name / _notice) from any thread, also from several at once; freeing a
 *     result while another thread reads it is the caller's error.
 *   - THE ERROR TEXT is per calling thread (keyed by pthread_self): read mojolearn_core_last_error on the thread whose
 *     call returned nonzero, before that thread's next call that may refuse.
 *   - Host parallelism inside one call (the core's own worker threads over the host's cores) needs nothing from the
 *     caller.
 *
 * NULL RULES (ABI 9 amended, lane P3-W1B; one line per entry, and the entry refuses in words what it says may not be
 * NULL: return 2, or 1 for a NULL estimator name, which the core's name lookup refuses). "out" = an output pointer; "may be NULL" = not written then. Arrays are NULL exactly when their count
 * (rows / n / n_keywords / n_arrays / n_dst / n_values) is 0 ("not given"); a NULL array with a count > 0 is refused.
 * Exception (ABI 11, decision (o)): y of mojolearn_member_fit / _call / _call_named with a non-NULL pointer and y_rows 0
 * is GIVEN and EMPTY (Python's y=[]: refused as an empty y in the Python words), not a missing y. The same for
 * weights (lane doors-meta D6): a non-NULL weights with weights_len 0 is a GIVEN EMPTY sample_weight, refused as
 * scikit-learn's check_sample_weight refuses it ("sample_weight.shape == (0,), expected (n,)!"); a strided
 * sample_weight of rank 0 is one weight for every row. A strided sample_weight of rank 2 keeps its shape: a sequence
 * estimator takes it as one weight a step (n_records, max_length); every other estimator refuses it in words naming
 * the shape. weights_len counts a plain vector's elements, so a matrix is given strided (its shape), never as a vector.
 * COUNTS (ABI 11, lane AUDIT-W2-CAPI): a matrix whose rows x cols exceeds 2^59 elements (so its byte count would not fit
 * an int64), a labels count above it, and more than 16777216 named values in one call are refused in words (return 2)
 * before anything is read: no buffer of that size can exist, and the product would wrap.
 *   mojolearn_core_last_error           buf may be NULL (asks the length)
 *   mojolearn_core_column               device, vendor, mode: each may be NULL
 *   mojolearn_member_new                params NULL only with n_params 0; state may NOT be NULL
 *   mojolearn_member_capabilities       mask, devices, modes: each may be NULL, not all three
 *   mojolearn_core_version              buf may be NULL (asks the length); length may be NULL
 *   mojolearn_core_citation             buf may be NULL (asks the length); length may be NULL
 *   mojolearn_member_digest             buf may be NULL (asks the length); length may be NULL
 *   mojolearn_member_training_digest    buf may be NULL (asks the length); length may be NULL
 *   mojolearn_member_used               device, vendor, mode: each may be NULL, not all three
 *   mojolearn_model_save                buf NULL asks the length (and keeps the file for the copy call); length may be
 *                                       NULL with a buf; not both NULL
 *   mojolearn_model_load                bytes NULL only with length 0; family, state may NOT be NULL
 *   mojolearn_model_format              bytes NULL only with length 0; buf may be NULL (asks the length); len may be NULL
 *   mojolearn_member_fit                x, y, weights, dst by their counts; dst may NOT be NULL with fit_output != 0;
 *                                       keywords, kinds, numbers NULL only with n_keywords 0; integers, texts, tuples
 *                                       NULL when no keyword value reads them
 *   mojolearn_member_call               x, y, weights, dst by their counts; value may NOT be NULL for SCORE, else may be
 *                                       (call_named: NULL also for a SCORE answered in a RESULT, result not NULL)
 *   mojolearn_member_call_named         as mojolearn_member_call; keywords NULL = positional (kinds and numbers may NOT
 *                                       be NULL with n_keywords > 0); handles NULL when no value is a list; array block
 *                                       NULL with n_arrays 0; dsts, dst_ranks, dst_dtypes may NOT be NULL with n_dst > 0
 *                                       (dsts[k] NULL: output k not written); dst_shapes NULL only when every output
 *                                       has rank 0; result may be NULL (nothing kept)
 *   mojolearn_member_outputs            out_cols may NOT be NULL; out_rows, out_dtype may be NULL
 *   mojolearn_member_list_counts        t may NOT be NULL; counts NULL only with cap 0 (asks *t)
 *   mojolearn_member_export             rows, cols, dtype may NOT be NULL; dst NULL sizes; name, count may be NULL
 *   mojolearn_member_import             src NULL only with rows 0
 *   mojolearn_member_labels_restore     labels may NOT be NULL
 *   mojolearn_member_defaults           n may NOT be NULL; dst NULL asks the count
 *   mojolearn_member_shape              features, outputs, classes may NOT be NULL
 *   mojolearn_estimator_name            buf may be NULL (asks the length); length may be NULL (a short buf is
 *                                       truncated, not refused: compare *length with cap - 1)
 *   mojolearn_estimator_describe        name, family, kind, n_params may NOT be NULL
 *   mojolearn_estimator_param           name may NOT be NULL; name_buf, text_buf (not written) and every out may be NULL
 *   mojolearn_estimator_new_named       name, family, state may NOT be NULL; keys, kinds, numbers by n; integers,
 *   mojolearn_estimator_new_with_handles  texts, tuples (and handles) NULL when no value reads them
 *   mojolearn_estimator_method          estimator may NOT be NULL; method NULL = by index; name_buf NULL = the name
 *   mojolearn_estimator_attribute_info    is not written (not a refusal); every out may be NULL
 *   mojolearn_estimator_attribute       estimator, attribute, rows, cols, dtype may NOT be NULL; dst NULL sizes
 *   mojolearn_estimator_method_output   estimator, method may NOT be NULL; name_buf and every out may be NULL
 *   mojolearn_estimator_attribute_items estimator, attribute, items may NOT be NULL
 *   mojolearn_estimator_attribute_item  estimator, attribute, rows, cols, dtype may NOT be NULL; dst NULL sizes
 *   mojolearn_estimator_set_params      keys, kinds, numbers by n; integers, texts, tuples, handles as new_with_handles
 *                                       (new_named / _with_handles / set_params: a LENT ARRAY's tuples[i] is the
 *                                       borrowed address: NULL only with integers[i] 0, as every ARRAY)
 *   mojolearn_estimator_get_param       key may NOT be NULL; text_buf (asks the length) and every out may be NULL
 *   mojolearn_estimator_get_param_items key may NOT be NULL; numbers, integers, texts_buf (each not written) and every
 *                                       out may be NULL
 *   mojolearn_estimator_attribute_shape estimator, attribute, rank, extents may NOT be NULL
 *   mojolearn_estimator_result          name, result may NOT be NULL
 *   mojolearn_estimator_clone           family, clone may NOT be NULL
 *   mojolearn_estimator_class           buf may be NULL (asks the length); length may be NULL with a buf
 *   mojolearn_estimator_model_format    estimator may NOT be NULL; buf may be NULL (asks the length); length may be NULL
 *                                       with a buf
 *   mojolearn_estimator_closed_text     as mojolearn_estimator_model_format (lane core12); buf NULL with cap -1: the
 *                                       words as the thread's refusal (B8b)
 *   mojolearn_estimator_grid            key may NOT be NULL; kinds, numbers by n; the rest as new_with_handles
 *   mojolearn_estimator_folds           train, test by n_train, n_test
 *   mojolearn_estimator_notice          buf (asks the length) and every out may be NULL
 *   mojolearn_function_name             buf may be NULL (asks the length); length may be NULL (truncates as _name)
 *   mojolearn_function_find             name, function may NOT be NULL
 *   mojolearn_function_describe         every out may be NULL
 *   mojolearn_function_param            as mojolearn_estimator_param (name is the function id)
 *   mojolearn_function_array            name_buf and every out may be NULL
 *   mojolearn_function_output           name_buf (asks the length) and every out may be NULL
 *   mojolearn_function_outputs          dst_ranks, dst_shapes, dst_dtypes may NOT be NULL; array_keys by n_arrays; the
 *                                       named values as new_with_handles (keys NULL = positional)
 *   mojolearn_function_output_dtypes    array_keys, array_dtypes by n_arrays; dst_dtypes by n_dst
 *   mojolearn_function_call             arrays[i] NULL = an absent optional array; array_keys, arrays by n_arrays;
 *                                       dsts by n_dst (dsts[k] NULL: kept in the RESULT); values by n_values; result
 *                                       may be NULL (nothing kept)
 *   mojolearn_result_get                name may NOT be NULL; dst NULL sizes; rows, cols, dtype may be NULL (a TEXT
 *                                       field: *cols its byte count)
 *   mojolearn_result_shape              name, rank, shape may NOT be NULL
 *   mojolearn_result_count              count may NOT be NULL
 *   mojolearn_result_name               buf may be NULL (asks the length); length may be NULL
 *   mojolearn_result_notice             buf may be NULL (asks the length); category, length may be NULL
 *   mojolearn_result_digest             name may NOT be NULL; buf may be NULL (asks the length); length may be NULL
 *   mojolearn_verify_name               buf may be NULL (asks the length); length, kind may be NULL
 *   mojolearn_verify_find               name, lane may NOT be NULL
 *   mojolearn_verify_run                result may NOT be NULL
 *   mojolearn_verify_coverage           result may NOT be NULL
 *   mojolearn_dlpack_describe           managed, descriptor, info may NOT be NULL
 *   mojolearn_dlpack_free               managed NULL (or its deleter NULL): nothing is called
 *   mojolearn_arrow_release             array, schema may each be NULL (that one is skipped)
 *   mojolearn_result_dlpack             name, managed may NOT be NULL
 *   mojolearn_result_arrow              name, array, schema may NOT be NULL
 *   mojolearn_dlpack_lend               descriptor, managed may NOT be NULL; release NULL: nothing to call at the end
 *   mojolearn_arrow_lend                descriptor, array, schema may NOT be NULL; release NULL as _dlpack_lend
 * A NULL `const char *` name (estimator, attribute, method, key) where it may not be NULL is refused in words.
 *
 * The #define values MIRROR the Mojo constants (core/member_families.mojo MEMBER_FAMILY_*,
 * core/member_abi.mojo MEMBER_OP_* / MEMBER_F32 ... / MEMBER_BLOCK_* / MEMBER_CAN_*,
 * core/device_route.mojo DEVICE_*, capi/capi_abi.mojo CAPI_ABI_VERSION). tools/ops/check_capi_header.py
 * (in tools/ops/merge_checks.sh as `capi`) fails when one differs or a Mojo family or operation is missing.
 */
#ifndef MOJOLEARN_CORE_H
#define MOJOLEARN_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- version ---------------------------------------------------------------------------------- */

/* The layout of THIS header's functions; bumped on any change of a signature or a meaning. */
#define MOJOLEARN_CORE_ABI_VERSION 15
/* 15 (2026-12-08, wave 3, ONE BUMP for the wave's additions; lane parity-wiring): every ABI 14 signature is unchanged.
 * New entry: mojolearn_estimator_get_param_times (a DATETIMES parameter's elements in the caller's tick and epoch:
 * the core converts, Julia's get_params no longer turns nanoseconds back into DateTime ticks itself);
 * mojolearn_estimator_attribute_shape_n (up to MOJOLEARN_SHAPE_MAX 8 extents). Meaning widens:
 * an array block's MOJOLEARN_DTYPE_BOOL (16) array is taken where the method declares BOOL / U8 (it was refused).
 * Lane old-python-core r2 (same bump, signatures unchanged): MOJOLEARN_INPUT_Y_VECTOR 32768 (a method whose y is a
 * vector); a fit given a DENSE y of one column marked MOJOLEARN_LAYOUT_Y_MATRIX (an (n, 1) matrix) for such a method
 * ravels it and raises MOJOLEARN_NOTICE_CATEGORY_DATA_CONVERSION 4 (scikit-learn's DataConversionWarning) through the
 * per-call notice channel: MOJOLEARN_CALL_NOTICES is now taken by a WHOLE fit too (it was a partial step's), which
 * answers MOJOLEARN_NOTICED when the fit left a warning; a y without MOJOLEARN_LAYOUT_Y_MATRIX is a vector as before
 * (no warning). A state made by mojolearn_model_load / _load_as keeps the load's warnings (a .npy header's invalid
 * escape sequence: MOJOLEARN_NOTICE_CATEGORY_DEPRECATION 5, DeprecationWarning) for mojolearn_estimator_notice until
 * its first call or fit; an adapter reads them once after the load. MOJOLEARN_SPARSE_COUNTED 8 (a sparse descriptor
 * may carry its arrays' counts in three words after the twelve; the core refuses a short array in words).
 * Lane old-python-core r2 F8 (same bump, signatures unchanged): A TABLE X (MOJOLEARN_X_TABLE 8192 in x_dtype, the
 * mojolearn_table / mojolearn_column descriptors, MOJOLEARN_COLUMN_*, MOJOLEARN_CELL_*, MOJOLEARN_FIXED_*): text,
 * cells, fixed-width text, Arrow string and categorical columns, read by GradientBoosting's cat_features.
 * Lane forms-c (same bump, signatures unchanged): MOJOLEARN_COLUMN_ONE_BASED (a CODES piece's codes count from 1; unsigned
 * codes taken); A DEVICE ARRAY THE CALLER OWNS (MOJOLEARN_LAYOUT_DEVICE 16384 in an array block's dtype word, the
 * mojolearn_device_array descriptor, MOJOLEARN_DEVICE_ARRAY_WORDS 22): a Program's run on CUDA / ROCm arrays on the
 * library's device, read and written device to device.
 * Lane parity-api (2026-12-09; same bump, signatures unchanged: ABI 15 has not shipped): ZERO-WIDTH OUTPUTS
 * (MOJOLEARN_COLS_ZERO_WIDTH -2, the two-call protocol below): an output of rows x 0 (scikit-learn's (n, 0)) is sized
 * as such, presented as a rank-2 RESULT field, and read with *cols MOJOLEARN_COLS_ZERO_WIDTH and nothing to copy.
 * Lane adapters-thin (2026-12-09; same bump, signatures unchanged; Andrew: "things that can be in core to reduce the thin
 * adapters should be in core"): THE ADAPTERS' DECISIONS MOVED INTO THE CORE. New entry: mojolearn_result_form (a
 * RESULT's form in one call). Meanings widen: mojolearn_result_count / _name enumerate the PUBLIC fields only (no
 * '@' form field, no "notices" / "notice_categories": both stay readable by name); every RESULT has a form
 * (MOJOLEARN_RESULT_FORM_VALUE for one public field); MOJOLEARN_RESULT_FORM_CSR 5; THE LIST FORM of a method answer
 * (MOJOLEARN_CALL_FORM_LIST 2: a fit of several outputs answers one array per output, "<output>.<j>" fields listed in
 * "@nesting"; the core cuts, the adapters cut nothing) and of a function output cut by its sizes output (schema
 * "split_by"); A CONTAINER ATTRIBUTE (schema "container" tuple / list / csr) presented as MOJOLEARN_PRESENT_RESULT 9 and
 * read through mojolearn_estimator_result as a nested RESULT (the core writes each item in its stated type); a
 * function output with a container is answered nested in the RESULT the same way; a method's "nested_result" RESULT
 * answered by dotted names (the "a__b" keys are the core's "a.b"); TREE leaf kinds MOJOLEARN_TREE_BYTES 24,
 * MOJOLEARN_TREE_BIGINT 25, MOJOLEARN_TREE_RECORD 26, MOJOLEARN_TREE_OTHER 27, so digest(value) takes the value as ONE
 * TREE (the core writes the structure text itself: no adapter encoder); EXPLICIT FOLDS given as a TREE (a list of
 * (train, test) lists of INT nodes) are recognised by the core (no adapter detects or lays out folds words);
 * MOJOLEARN_VALUE_UNTYPED 1024 (a whole double of a language with no int literal: R, MATLAB; the core applies their
 * int-or-float rule by the parameter's value type; also or-ed into a TREE's FLOAT node kind word, read by the nested
 * parameter that node becomes: a grid candidate, a param group's option); a construction's ARRAY may always carry MOJOLEARN_VALUE_LENT (the
 * core alone decides view or copy). Contract text: docs of each word below; the adapters' side in
 * tools/ops/adapter_templates/plan.py (THE CORE FORMS).
 * Lane fix-py (2026-12-10; same bump, signatures unchanged: ABI 15 has not shipped): MOJOLEARN_STATE_NO_SET_PARAMS
 * (bit 59 of a STATE's mojolearn_member_capabilities mask: its class has no set_params); MOJOLEARN_VALUE_OBJECT 18 (an
 * object that is no value the core reads, described by its type's name only, refused by the core at the parameter's
 * stage); a TREE container node's child count is never read as MOJOLEARN_VALUE_UNTYPED (the node word's one layout,
 * "A NESTED VALUE" below).
 * Lane interchange (2026-12-10; same bump, signatures unchanged: ABI 15 has not shipped): DLPACK AND THE ARROW C DATA
 * INTERFACE (the section after mojolearn_array_contiguous). New entries: mojolearn_dlpack_describe, _dlpack_free,
 * _arrow_release, _result_dlpack, _result_arrow, _dlpack_lend, _arrow_lend; words MOJOLEARN_DLPACK_*. Meanings widen: a
 * table given as an array reads one null-free Arrow chunk by pointer where its dtype is taken (it was always written:
 * an int32 Arrow y now answers in int32, as a strided int32 y does); an Arrow fixed-size list "+w:N" is taken as the
 * matrix it is (it was refused); an Arrow uint64 X column is rounded once to float32, as a strided uint64 X is (twice
 * before: bits change above 2^53 only; a signed column keeps the strided int64 X's rounding, through float64).
 * Lane fields-form (2026-12-11; same bump, signatures unchanged: ABI 15 has not shipped): new entry
 * mojolearn_result_read (a whole RESULT in one call: its form words, then the directory of its public and '@' form
 * fields when the caller's capacity holds them; MOJOLEARN_RESULT_READ_WORDS 8), mojolearn_estimator_present_read and
 * mojolearn_estimator_get_params_read (the answer and its read in one call). */
/* 14 (2026-12-07, lane wire5-core: THE MOVE LANES' LOGIC BEHIND THE C INTERFACE, ONE BUMP for every addition;
 * docs/plans/WIRE_MOVE_CONTRACT.md). Every ABI 13 signature is unchanged. New entries: mojolearn_estimator_new_with_block
 * (construction, array block and construct fit in one call), mojolearn_state_save / mojolearn_state_load (THE STATE
 * BLOB, every language's saved state), mojolearn_model_load_as, mojolearn_device_word, mojolearn_member_output_form,
 * mojolearn_estimator_attribute_form, mojolearn_estimator_param_names, mojolearn_estimator_new_framework,
 * mojolearn_estimator_method_for. New words: the TREE value kind 16 and its node kinds 20-23, the STRIDED value flag
 * 64, the `mojolearn_strided` descriptor with MOJOLEARN_LAYOUT_STRIDED 2048 and dtypes BOOL 16 .. DATETIME 20,
 * MOJOLEARN_LAYOUT_Y_MATRIX 4096, MOJOLEARN_CLASSES_GIVEN -2, MOJOLEARN_SPARSE_DENSIFY 4, the presented-form words
 * (MOJOLEARN_CALL_FORM_*, MOJOLEARN_PRESENT_*, MOJOLEARN_RESULT_FORM_*, MOJOLEARN_NESTING_*), MOJOLEARN_NONE_NAN_BITS.
 * Meanings widen: clone of a META state or one with a grid or folds; CausalLM's "blocks" through
 * mojolearn_estimator_result; every mojolearn_estimator_result RESULT carries "@form" (and "@handles" / "@names");
 * state_dict-like RESULTs carry "@nesting" / "@nesting_forms" / "@nesting_counts"; set_params takes `a__b` keys, list
 * members by name and a whole grid as a TREE (a fit it cannot carry WAITS for the next fit); get_param takes `a__b`;
 * mojolearn_member_call_named applies a method's settings param first, fills block keywords' flag / count params,
 * lifts param groups, reads an input alias, runs a `<name>_tensor` sibling the keywords name, keeps / matches the
 * reserved "feature_names_in" names, answers a fit output of TEXT labels as a RESULT of the labels; a function's
 * "json_text" param takes structured values; a function whose schema modes lack "fast" is refused in a fast library
 * as having no fast kernel. */
/* 13 (2026-12-07, lane wire-core: WAVE 1 OF "EVERYTHING BEHIND THE C INTERFACE", ONE BUMP for the sixteen wave-1 lanes;
 * docs/plans/WIRE_WAVE1_CONTRACT.md). Every signature is unchanged; meanings widen:
 * - FAMILIES: NN_SESSION 62, NN_SEQUENTIAL 63, NN_LAYER 64 (routed by its kind, NEW word 0), NN_BLOCK 65, NN_OPTIM
 *   66 (routed since the second wave), NN_SCHEDULE 67, NN_GENERATOR 68, NN_SCVI 69, LM_TOKENIZER 70, LM_BYTE 71, LM_CAUSAL 72, PARALLEL 76,
 *   CROSS_VENDOR 77; MOJOLEARN_FAMILY_COUNT 78. A reserved family is refused in the route's words until its lane lands.
 * - WAVE 2 (lane wire-core2, same version: 13 was never released): a DICT value may carry TEXT values (its encoding
 *   below MOJOLEARN_VALUE_DICT); a method output marked absent_when_empty is LEFT OUT of the RESULT when empty
 *   (state_dict's absent tensors); an empty class-label attribute block reads as None (rows 0, cols 0); a FIT of a
 *   fit_output through mojolearn_member_call_named writes its outputs into the dsts (flags = the fit_output, n_dst 1
 *   or 2: PLS fit_transform's x_scores and y_scores, float32 row-major); a named constructor (UNet, LanguageModel,
 *   Sequential.from_checkpoint, NonlinearMixedEffects.from_nmtran, SCVI.load) answers the CONSTRUCTED class's family,
 *   name, methods and attributes; a CAUSAL state keeps its own copies of its nested models (the caller may free its
 *   handles at once, also before a clone). BORROWED INPUTS: GCNConv / SAGEConv / LayerNorm forward (and SAGEConv
 *   normalize's output dst) borrow x until the next backward of the same state: keep it alive until then.
 * - mojolearn_member_call_named's ARRAY BLOCK (n_arrays .. array_dtypes) is read: (a) by a method whose manifest entry
 *   lists "arrays" (array_keys NULL: the declared order, a variadic list last; else the names, matched into that order,
 *   an unknown one refused in words; ABI 15, lane core-forms: with array_keys given, an entry whose key is NULL or ""
 *   is POSITIONAL, in the declared order, so the generated method's positional arrays go first and the caller's own
 *   keyword arrays after them, named, in one block); an array the method declares float32 only (a model's weights or
 *   state) given in another dtype is refused by its name, never rounded to float32, and given column-major float32 is
 *   copied once by the core into C order; an INOUT array (MOJOLEARN_ARRAY_INOUT) must be float32 row-major; an array
 *   whose dtypes include sparse takes a mojolearn_sparse descriptor (MOJOLEARN_LAYOUT_SPARSE); (b) by op FIT: the
 *   fit's keyword arrays by name (GradientBoosting's eval_set, one entry per tuple item, its key repeated; group_id,
 *   pairs, pairs_weight), refused as Python refuses an unexpected keyword for any other class. Any other array block is
 *   refused in words.
 * - an ADMIT method (manifest "admit") takes up to its declared outputs in the dst block, each of rank 0 .. 8 (rank and
 *   shape as given); every other method's output 0 may be rank 3 ([n, t, f]: n rows of t * f, row-major).
 * - MOJOLEARN_VALUE_TENSORS 10 is read (a session's tensor ids); MOJOLEARN_VALUE_BYTES 15 is new.
 * - A "state" output (manifest output kind "state"): the method or function made a new state of THIS library; its dst
 *   (two int64: the family and the new handle) or, without a dst, the RESULT field of its name (int64 [2]). The caller
 *   frees it (mojolearn_member_free). A state that holds another (a Program its session, a decode session its block and
 *   state) keeps it alive: the held state's free waits for its last holder.
 * - THE SECOND WAVE (lane integ2, same version: 13 is still unreleased; no signature changes): NN_OPTIM 66 is routed
 *   (the ten optimizers and nn.ParamGroup) and CONFORMAL 55 is routed (the explainers of EXPLAIN 56 by kind); one call
 *   may make SEVERAL new states (Session.load_control: body, condition, otherwise: each its own state output, in
 *   order); a state output may be of ANOTHER family than the calling state (CausalLM.blocks answers NN_BLOCK states:
 *   its dst / RESULT words name that family); a sparse X's fit of a new structure (HighlyVariableGenes.fit_transform
 *   through mojolearn_member_call_named with n_dst 0 and a result) answers the CSR RESULT fields data / indices / indptr
 *   / shape; a TEXT value given as '' is lent as an empty text (never as None). DEVICE TENSORS: a device tensor
 *   through C is a tensor id of an ops.Session; a layer call that takes or answers one names the session (session=); a
 *   layer keeps a device-tensor input (borrowed) until its next backward. */
/* 12 (2026-12-06, lane CORE-VERIFY: THE VERIFY INSIDE THE CORE, docs/plans/C_LIBRARY_PASS3_SPEC.md section 7 M-DIGEST /
 * V1): NEW mojolearn_verify_count / _name / _find / _run / _coverage ("THE CORE VERIFY" below: one lane per served
 * estimator and per public function with a conformance case, the core's digest compared with the lane's one recorded
 * reference; the report and the coverage listing are RESULT handles read with mojolearn_result_*), mojolearn_result_digest
 * (the digest of a RESULT's fields), the words MOJOLEARN_VERIFY_*. Every ABI 11 function keeps its signature and
 * meaning. The manifest gains its "verify" table (the schema hash moves with it). */
/* 11 (2026-12-06, lane W2-CAPI, ONE BUMP for the second wiring pass of pass 3; docs/plans/C_LIBRARY_PASS3_SPEC.md 9.9):
 * NEW: mojolearn_estimator_class (the Python class name of a state made by name, loaded, cloned or handed out);
 * mojolearn_estimator_model_format (the model file format a class saves, "" none); mojolearn_result_notice (the warnings a
 * function's or a method's RESULT carries); dtype codes MOJOLEARN_DTYPE_U32 9, _I8 10, _C64 11, _C128 12, _ESTIMATOR 13,
 * _NONE 14, _DATETIME_NS 15 (THE ONE dtype table; 8 is never used); value kinds MOJOLEARN_VALUE_DATETIMES 13 and
 * _CALLABLE 14 and the flag MOJOLEARN_VALUE_LENT (an array a state BORROWS for its life: the LENT rule below);
 * MOJOLEARN_X_AS_GIVEN / _Y_AS_GIVEN; MOJOLEARN_STAGE_UNFITTED_CALL 6 (lane AUDIT-W2-CAPI, before ABI 11 shipped: the
 * stage the core and the manifest already carried); MOJOLEARN_FUNCTION_RANK_ANY 13 / _RANK_2_OR_3 14 and the function dtype mask bits
 * U8 .. C128; the families of the second batch's lanes BIOMED 73, SIGNAL_SPATIAL 74, COVARIANCE 75
 * (MOJOLEARN_FAMILY_COUNT 76; 62 .. 72 are the neural surface's). AMENDED (signatures unchanged): mojolearn_member_call_named
 * with n_dst 0 and result != NULL keeps EVERY output of the method in the RESULT (several outputs, outputs a keyword
 * sizes, methods without X); a SCORE whose method answers in a RESULT may pass value NULL; a y given with a non-NULL
 * pointer and y_rows 0 is GIVEN and empty; mojolearn_estimator_get_param's *number is an ARRAY's (or a matrix INTEGERS
 * value's) column count; mojolearn_estimator_result serves a meta-estimator's RESULT attributes; an attribute whose
 * value is Python's None answers MOJOLEARN_DTYPE_NONE; a refusal of the core names its Python exception class first;
 * the second batch's families and functions are routed. Every ABI 10 function keeps its signature. */
/* 10 (2026-12-06, lane W1C-CAPI, ONE BUMP for the wave-1 wiring of pass 3; docs/plans/C_LIBRARY_PASS3_SPEC.md 9.8):
 * NEW: mojolearn_core_version; mojolearn_member_training_digest (the digests are the core's rule, lane M-DIGEST: no
 * longer Python's digest_ value, served for every estimator made by name); mojolearn_member_used (numeric_mode_used /
 * vendor_used, lane F9); MODEL FILES mojolearn_model_save / _load / _format (lane S1); mojolearn_estimator_clone;
 * mojolearn_estimator_attribute_shape (mojolearn_estimator_attribute_info answers *rank -2 for an attribute a setting
 * shapes); mojolearn_estimator_result (a HANDLE-VALUED attribute as a RESULT of new state handles);
 * mojolearn_estimator_get_param_items (a list / array / dict value's elements); MOJOLEARN_VALUE_INTEGERS 11 and
 * _TEXTS 12; MOJOLEARN_SIZE_FIT_OUTPUT; the sparse descriptor mojolearn_sparse with MOJOLEARN_LAYOUT_SPARSE,
 * MOJOLEARN_SPARSE_* and MOJOLEARN_INPUT_SPARSE 4096. AMENDED (signatures unchanged): mojolearn_estimator_set_params
 * on a FITTED state keeps its fit (carried into the new state where the member takes it, else refused in words);
 * mojolearn_member_call_named takes op MOJOLEARN_OP_FIT for a fit method whose outputs are a RESULT (the flags' query
 * field is its *fit_output); mojolearn_member_call / _call_named take a TEXT y for TRANSFORM; a partial fit takes
 * labels (its `classes` keyword); mojolearn_result_get answers a TEXT field (its byte count in *cols); THREADS: kinds
 * without MOJOLEARN_GIL_FREE are called under ONE PROCESS-WIDE adapter lock (was one per family). Every ABI 9
 * function keeps its signature. */
/* 9 (2026-12-06, lane P3-W1, ONE BUMP for pass 3): nested estimators as STATE HANDLES (MOJOLEARN_VALUE_ESTIMATOR 8,
 * _ESTIMATOR_LIST 9, MOJOLEARN_HANDLE_DROP / _PASSTHROUGH, the `handles` argument: mojolearn_estimator_new_with_handles,
 * mojolearn_estimator_set_params / _get_param / _grid / _folds); mojolearn_member_call_named (a method's keywords, by
 * name or in its order; several outputs; methods without X; data-sized outputs in a RESULT handle);
 * mojolearn_estimator_method_output; list and text attributes (mojolearn_estimator_attribute_items / _item,
 * MOJOLEARN_DTYPE_TEXT 5; mojolearn_estimator_attribute answers 5 for a text attribute); a fitted state's warnings as
 * text (mojolearn_estimator_notice; MOJOLEARN_NOTICE_* in mojolearn_estimators.h); THE FUNCTIONS (mojolearn_function_*:
 * every array and output of rank 0 .. 8 with its shape) and RESULT handles (mojolearn_result_*); the pass-3 family
 * numbers 44 .. 61 (MOJOLEARN_FAMILY_COUNT 62; 44 and 45 were spares); MOJOLEARN_CAN_NOTICES; the neural surface's
 * words, read from wave 2 on and refused in words before (MOJOLEARN_VALUE_TENSORS 10, MOJOLEARN_DTYPE_F16 6 / _BF16 7,
 * MOJOLEARN_ARRAY_INOUT, a member method's array block); a state another state holds (a decode session's block) is
 * freed when its last holder goes. Every ABI 8 function keeps its signature and meaning, except as amended below.
 * AMENDED BEFORE ABI 9 WAS RELEASED (lane P3-W1B, 2026-12-06; no new number: ABI 9 has not shipped): TEXT labels
 * (MOJOLEARN_CLASSES_LABELS with a TEXT y; classes_ a TEXT list attribute; predict answers the class index;
 * mojolearn_member_labels_restore takes TEXT); mojolearn_estimator_get_param gains *text_length (before *handle) and
 * mojolearn_function_output *length (after cap); mojolearn_function_describe gains *flags (its thread word);
 * mojolearn_member_outputs gains flags, rows (after op) and *out_rows (before *out_cols): the two-call protocol;
 * MOJOLEARN_OUTPUT_RESULT, MOJOLEARN_STAGE_*, MOJOLEARN_SCORE_*; the THREADS and NULL RULES paragraphs; a core
 * refusal of a missing required y in Python's words; the manifest's methods carry Python's positional order. */
/* 8 (2026-12-06, lane SCHEMA-READER, ONE BUMP for all of it; docs/plans/SCHEMA_READER_SPEC.md 2.4): value kinds
 * MOJOLEARN_VALUE_ARRAY 6 and MOJOLEARN_VALUE_DICT 7 (their encoding below); MOJOLEARN_INPUT_CLASSES / _EXOG /
 * _LENGTHS / _NO_X / _X3 / _SCALARS; mojolearn_estimator_method answers `*query` (after *role); mojolearn_member_call's
 * `flags` IS the query field (the method's query + 1, 0 none; any other value is refused in words);
 * mojolearn_member_fit's `flags` must be 0 (the core sets a fit's flags itself; a caller bit is refused in words, never
 * cleared); mojolearn_estimator_param's *reads gains 10 number list, 11 int list, 12 array, 13 dict, 14 union,
 * 15 hook; the stages gain fit_x (after X's shape) and call (checked once after a fit, raised by the state's next
 * call); mojolearn_estimator_new_named refuses FIRST an estimator the C path does not serve yet (its manifest
 * "c_pending" words) and an estimator whose family this library has no route for ("routed": false), before any
 * argument or parameter; a SCORE method whose member has no score is answered by the core (predict, then accuracy
 * or R^2); a numeric string is read as Python's int() / float() read it where the Python parameter is.
 * ADDED TO 8 before it was built or shipped (lane PASS2-WIRE, 2026-12-06; no further bump): the state handle is the
 * core's state-table word, still opaque, with the state's route resolved ONCE when it is made (the estimator's kind
 * included) and kept with it; the caller's FIELDS of `flags` on mojolearn_member_fit and mojolearn_member_call: bits
 * 0-15 the operation field (fit: 0 FIT or MOJOLEARN_OP_PARTIAL_FIT; call: the query + 1), bits 16-47 X's STEP COUNT
 * (MOJOLEARN_X_STEPS(t): X of rank 3, n x t x f, passed as n rows of t * f columns, MOJOLEARN_INPUT_X3; 0 a matrix);
 * mojolearn_member_call takes `weights, weights_len, weights_dtype` after y_dtype (SCORE's sample_weight: the weighted
 * accuracy or R^2 the class's score computes). */
/* The caller's fields of a `flags` word (ABI 8, above). */
#define MOJOLEARN_QUERY_MASK 65535
#define MOJOLEARN_X_STEPS_SHIFT 16
#define MOJOLEARN_X_STEPS(t) ((int64_t)(t) << MOJOLEARN_X_STEPS_SHIFT)
/* ABI 10 (decision (e)): or-ed into mojolearn_member_outputs' flags (bit 48, above the step field): the ask is a FIT
 * OUTPUT's (fit_transform / fit_predict), answered from the constructor settings and the given rows / features
 * whether the state is fitted or not (a refit on new X is never sized by the last fit). */
#define MOJOLEARN_SIZE_FIT_OUTPUT 281474976710656
/* interface version 14 (lane wire6): THE PER-CALL NOTICE CHANNEL. Or-ed into the flags of mojolearn_member_call,
 * mojolearn_member_call_named or mojolearn_member_fit (a partial step) by a caller that reads a CALL's warnings (bit
 * 61; the sizing entries ignore it): a call that raised a warning then answers MOJOLEARN_NOTICED (success; its outputs
 * are written) in place of 0, and mojolearn_estimator_notice answers that call's warnings (before any fit's) until the
 * state's next call or fit. A call that raises none answers 0 and costs nothing more. The warnings today: the old
 * Python package's two feature-name UserWarnings ("X has feature names, but <Class> was fitted without feature
 * names"; "X does not have valid feature names, but <Class> was fitted with feature names"), raised only under the
 * names convention of "feature_names_in" (never under "feature_names_by_name", R's: R never warned). ABI 15 (lane
 * old-python-core r2): a WHOLE fit takes the bit too: a fit given a column-vector y for a method whose y is a vector
 * (MOJOLEARN_INPUT_Y_VECTOR) raises a DataConversionWarning (MOJOLEARN_NOTICE_CATEGORY_DATA_CONVERSION), answered by
 * mojolearn_estimator_notice before the family's own fit warnings, which follow it. */
#define MOJOLEARN_CALL_NOTICES 2305843009213693952
/* Lane fix-py: answered in mojolearn_member_capabilities' *mask for a STATE (state != 0; never a capability, never a
 * call flag) whose class has no set_params (a specification class: a GP kernel, a copula, a random stream, a session,
 * ...; core/member_host_door.mojo `member_host_set_params_refusal`, the one rule): mojolearn_estimator_set_params
 * refuses it in Python's words ("'<Class>' object has no attribute 'set_params'"). A language whose objects answer
 * whether a method exists (Python's hasattr) reads the bit from the mask it asks once after a construction. Bit 59. */
#define MOJOLEARN_STATE_NO_SET_PARAMS 576460752303423488
/* Lane core12: or-ed into mojolearn_member_call's flags by a caller that hands a dst it did NOT size with
 * mojolearn_member_output_form: the core sizes the answer inside the call (the form entry's own sizing; one C call
 * fewer) and refuses a dst whose rows x cols are not the answer's ("ValueError: mojolearn core C API:
 * mojolearn_member_call: dst is r x c, the call answers R x C"), before anything is written (rows compared only when X
 * is given: a forecast without X writes dst's rows). Without the bit the call sizes nothing more. */
#define MOJOLEARN_CALL_CHECK_DST 1152921504606846976
/* Ask member_call_form whether a plain, single-destination call may reuse its form.
 * If form[16] is negative, pass -form[16] in the call's flags on a cache hit. This
 * word is opaque. For these outputs form[16] is outside the presented shape.
 * All other forms must be asked each time. A rejected kept form can be re-asked.
 * With member_outputs, a plain raw sizing ask may also pass this flag and give two
 * int64 words at out_dtype. The second receives the checked-call flags or zero.
 * Calls without this flag retain their original layout and destination conversions. */
#define MOJOLEARN_CALL_KEEP_FORM 576460752303423488
#define MOJOLEARN_NOTICED 3
/* The checked form changed before execution. Only this status calls for a fresh sizing ask and retry. */
#define MOJOLEARN_FORM_STALE 4
/* 7 (2026-12-06, lane CAPI-DEVICES, ONE BUMP for all of it): one library per column and mode ("DEVICE AND NUMERIC
 * MODE" above: GPU columns and `fast`); MOJOLEARN_DEVICE_DEFAULT; MOJOLEARN_MODE_*; MOJOLEARN_VENDOR_*;
 * mojolearn_core_column; mojolearn_member_route_check takes `mode`; mojolearn_member_capabilities answers `devices`
 * and `modes`; mojolearn_member_digest (the fitted digest); a schema estimator's device=None is the library's column
 * and its numeric_mode follows the library's mode rule; the manifest says per estimator the devices and modes its
 * family has kernels for. */
/* 6 (2026-12-05, lane CORE-ADMIT, ONE BUMP for all of it): mojolearn_member_fit takes `weights_dtype` (float64
 * weights cast once by the core: no adapter converts them) and the fit method's KEYWORDS by name (n_keywords,
 * keywords, kinds, numbers, integers, texts, tuples: the same named values as mojolearn_estimator_new_named, checked
 * by the schema at their stages; RandomForest's feature_importances=True, so feature_importances_ is served);
 * `classes` may be MOJOLEARN_CLASSES_LABELS (numeric labels the core encodes: "classes_", labels predicted and
 * scored); every output is written in the dtype and layout the caller names (dst_dtype: float64 / int64, or-ed with
 * MOJOLEARN_LAYOUT_COLUMN_MAJOR); mojolearn_member_outputs answers the labels' dtype for such a classifier;
 * MOJOLEARN_INPUT_Y_LABELS; an attribute's dtype -1 is the labels' own (classes_); mojolearn_estimator_attribute
 * takes `dst_dtype` (an attribute in the caller's dtype and layout); mojolearn_member_labels_restore (a saved
 * labelled classifier's classes given back after its import; an import forgets them). R glue: weights, outputs, attributes and
 * numeric labels go between R and the core as R holds them, with no copy loop of its own. */
/* 5 (2026-12-05, ONE BUMP TO STOP THE CHURN): methods and attributes BY NAME (mojolearn_estimator_method,
 * _attribute_info, _attribute: no adapter knows where an attribute is stored), EXACT INTEGERS
 * (mojolearn_estimator_new_named takes `integers`) and number TUPLES (`tuples`, MOJOLEARN_VALUE_NUMBERS: lane
 * AUDIT-GEN, before ABI 5 was first built), mojolearn_core_schema_hash (an adapter generated from other
 * schema data refuses at load). An adapter generated from capi/mojolearn_api.json calls only the generic
 * functions (new_named, member_fit, member_call, member_outputs, estimator_attribute, export / import, free), so
 * adding an estimator changes no signature. */
/* 4 (2026-12-05, ONE TIMING FOR EVERY ADAPTER): mojolearn_estimator_new_named refuses only what the Python
 * constructor refuses (an unknown or repeated name, the construct-stage checks); every other invalid value is
 * refused by mojolearn_member_fit at the point the Python fit raises it, with the same text. No signature
 * changed. */
/* 3 (2026-12-05): estimators BY NAME from named parameters (the core schema, the JSON files of core/schema/):
 * mojolearn_estimator_count / _name / _describe / _param / _new_named, MOJOLEARN_VALUE_*, and the generated
 * capi/mojolearn_estimators.h. */
/* 2 (2026-12-05, the R lane's first-slice findings): fit takes a fit-output buffer (fit_predict /
 * fit_transform); export answers the block's name and the block count; mojolearn_member_import,
 * mojolearn_member_defaults, mojolearn_member_shape; the input admission of the Python doors on every
 * fit and call (capi/README.md "Admission"). */

/* ---- devices (core/device_route.mojo) --------------------------------------------------------- */

#define MOJOLEARN_DEVICE_GPU 0
#define MOJOLEARN_DEVICE_CPU 1
/* None: the loaded library's column (ABI 7) */
#define MOJOLEARN_DEVICE_DEFAULT 2

/* ---- numeric modes (checks/numerics.mojo NUMERIC_*; ABI 7) ------------------------------------ */

#define MOJOLEARN_MODE_FAST 0
#define MOJOLEARN_MODE_IDENTICAL 1
/* None: the loaded library's mode */
#define MOJOLEARN_MODE_DEFAULT -1

/* ---- vendor words of a column (core/device_route.mojo VENDOR_*; ABI 7) ------------------------- */

#define MOJOLEARN_VENDOR_CPU 0
#define MOJOLEARN_VENDOR_METAL 1
#define MOJOLEARN_VENDOR_CUDA 2
#define MOJOLEARN_VENDOR_HIP 3

/* ---- element types (core/member_abi.mojo MEMBER_F32 ...) -------------------------------------- */

#define MOJOLEARN_DTYPE_F32 0
#define MOJOLEARN_DTYPE_F64 1
#define MOJOLEARN_DTYPE_I32 2
#define MOJOLEARN_DTYPE_I64 3
#define MOJOLEARN_DTYPE_U8 4
/* ABI 9: UTF-8 TEXT values, each followed by a NUL byte, one after the other in one buffer (core/member_schema_types.mojo
 * SCHEMA_DTYPE_TEXT, core/member_labels.mojo MEMBER_LABELS_TEXT). A TEXT ATTRIBUTE (or list item) is read as rows 1 x
 * cols = its BYTE COUNT, every NUL included (core/member_schema_run.mojo `_text_read`): size the buffer with cols bytes
 * (dst_bytes >= cols), then split it at the NULs; dst_dtype -1 (as stored) is the only form it is copied in. A TEXT y
 * is a classifier's labels (MOJOLEARN_CLASSES_LABELS). */
#define MOJOLEARN_DTYPE_TEXT 5
/* ABI 9: half-precision words of the neural surface (float16, bfloat16: a session's tensors, a model's
 * safetensors; wave 2). Refused in words by every call that does not read them. */
#define MOJOLEARN_DTYPE_F16 6
#define MOJOLEARN_DTYPE_BF16 7
/* ABI 11: THE ONE DTYPE TABLE (audit-p3-n-prophet; 8 is reserved and never used: older smoke files named it CSR, which
 * became MOJOLEARN_LAYOUT_SPARSE). Each is taken only where a call reads it (a function array whose
 * mojolearn_function_array *dtypes has its bit, a member that takes X as given); everywhere else it is refused in words.
 *   U32          uint32 (Python's counts: a function's output; read into any numeric dst)
 *   I8           int8 codes (the low-bit tensors of linalg_fast)
 *   C64 / C128   COMPLEX: interleaved (re, im) pairs of float32 (C99 float complex, std::complex<float>, numpy complex64)
 *                / float64. rows / cols / rank / extents count ELEMENTS (the logical shape), not parts. A function array
 *                that takes complex64 takes C64 as given and casts C128 once to it (as the Python door converts
 *                complex128). A RESULT field of dtype C64 is read into a C64 dst as is, a C128 dst widened, and an F32 /
 *                F64 dst as its 2 x count parts, (re, im) interleaved.
 *   ESTIMATOR    an attribute or output whose value is a state handle (read it with mojolearn_estimator_result)
 *   NONE         Python's None as an attribute value (Mojolearn's always-None attributes): rows 0, cols 0, nothing
 *                copied (dst may be NULL); mojolearn_estimator_attribute_info answers *rank 0 and this dtype
 *   DATETIME_NS  a TIME column of int64 NANOSECONDS since 1970-01-01 (numpy datetime64[ns]; NaT is INT64_MIN): the
 *                x_dtype of a member that takes X as given (ProphetForecaster's t). Nanoseconds only: an int64 array of
 *                MOJOLEARN_DTYPE_I64 is numbers of days, never ticks; a datetime of another unit is handed as
 *                nanoseconds (numpy astype('datetime64[ns]')). */
#define MOJOLEARN_DTYPE_U32 9
#define MOJOLEARN_DTYPE_I8 10
#define MOJOLEARN_DTYPE_C64 11
#define MOJOLEARN_DTYPE_C128 12
#define MOJOLEARN_DTYPE_ESTIMATOR 13
#define MOJOLEARN_DTYPE_NONE 14
#define MOJOLEARN_DTYPE_DATETIME_NS 15
/* ABI 9: or-ed into an array's dtype word of an array block (the neural surface, wave 2): the core may write the
 * array in place during the call (an optimizer step's parameters); it must then be float32, row-major. Or-ed into
 * the x_dtype of mojolearn_member_call / _call_named (lane doors-data P9): X is writable, for a scaler's copy=False
 * (mojolearn_member_call's note); every other X is const. */
#define MOJOLEARN_ARRAY_INOUT 512
/* ABI 10 (decision (g); docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.1): A SPARSE MATRIX is one borrowed descriptor, passed
 * where the dense pointer goes (x of mojolearn_member_fit / _call / _call_named with x_dtype MOJOLEARN_LAYOUT_SPARSE and
 * rows / cols the descriptor's; arrays[i] of an array block or a function call with array_dtypes[i]
 * MOJOLEARN_LAYOUT_SPARSE, ranks[i] 2). Every field is 8 bytes, so it is also MOJOLEARN_SPARSE_WORDS int64 words for a
 * language whose FFI prefers words. The LOGICAL matrix is rows x cols, samples x features. Taken today by UMAP's fit
 * with metric='precomputed' (the k-NN distances) and, since ABI 13, by every method whose sparse rule the manifest
 * gives (CSR, CSC and COO: the core's one sparse admission converts); refused in words elsewhere. The core passes the descriptor through its input cast untouched (core/member_host_door.mojo
 * `member_host_cast`): the header's words and that passthrough land together. */
typedef struct mojolearn_sparse {
    int64_t layout;          /* MOJOLEARN_SPARSE_CSR 1, _CSC 2, _COO 3 */
    int64_t rows, cols;      /* the logical shape */
    int64_t nnz;             /* stored entries (CSR / CSC: must equal the last pointer word; COO: the triplet count) */
    const void *data;        /* nnz values of data_dtype; NULL: every stored value is 1 (a pattern matrix, an
                                unweighted graph: R's ngCMatrix, Python's (indptr, indices, n) tuple) */
    int64_t data_dtype;      /* MOJOLEARN_DTYPE_F32 / _F64 / _I32 / _I64 */
    const void *indices;     /* nnz minor indices: CSR column, CSC row, COO column */
    int64_t index_dtype;     /* MOJOLEARN_DTYPE_I32 / _I64 (unsigned 64-bit indices are passed as I64) */
    const void *pointers;    /* CSR: rows + 1 offsets; CSC: cols + 1 offsets; COO: the nnz row indices */
    int64_t pointer_dtype;   /* MOJOLEARN_DTYPE_I32 / _I64 */
    int64_t flags;           /* MOJOLEARN_SPARSE_ONE_BASED 1 (Julia, Fortran: indices and pointers count from 1);
                                MOJOLEARN_SPARSE_CANONICAL 2 (the caller promises strictly ascending minor indices
                                within each major line, no duplicates: R's dgCMatrix / dgRMatrix validity, SciPy's
                                has_canonical_format; the core then skips its ascending scan, never its bounds check) */
    int64_t reserved;        /* 0 */
} mojolearn_sparse;
/* or-ed into x_dtype / an array dtype word: the pointer is a mojolearn_sparse (core/member_csr_input.mojo
 * MEMBER_LAYOUT_SPARSE) */
#define MOJOLEARN_LAYOUT_SPARSE 1024
#define MOJOLEARN_SPARSE_CSR 1
#define MOJOLEARN_SPARSE_CSC 2
#define MOJOLEARN_SPARSE_COO 3
#define MOJOLEARN_SPARSE_ONE_BASED 1
#define MOJOLEARN_SPARSE_CANONICAL 2
/* ABI 15 (lane old-python-core r2, same bump): or-ed into a mojolearn_sparse's flags by a caller that knows the lengths
 * of the arrays it lends (an adapter whose arrays carry their length). The descriptor is then FIFTEEN int64 words: the
 * twelve above, then the element counts of `pointers`, `indices` and `data` (0 for a NULL array). The core refuses a
 * part shorter than the shape and nnz say before reading it: CSR / CSC "ValueError: sparse pointer count differs from
 * its shape" (pointers must hold major + 1 words) and "ValueError: <Estimator>: the CSR indices and data must hold
 * indptr[-1] entries"; COO "ValueError: <Estimator>: the COO row, col and data must hold nnz entries"
 * (core/sparse_counts.mojo). Without the flag the descriptor is twelve words and the lengths are the caller's
 * contract, as before. */
#define MOJOLEARN_SPARSE_COUNTED 8
#define MOJOLEARN_SPARSE_WORDS 12
/* Lane core12: or-ed into a mojolearn_sparse's flags (a member call's X, a function's sparse array): `data`, `indices`
 * and `pointers` are each the address of a RANK-1 mojolearn_strided descriptor (their dtype words unread; data NULL
 * stays a pattern matrix). The core admits each once (by pointer when a dense vector of a dtype it reads, else
 * converted: data into the core's reals, indices and pointers into int64) and counts them from their extents (as
 * MOJOLEARN_SPARSE_COUNTED), so no adapter refuses or copies a part of another dtype or layout. Twelve words. */
#define MOJOLEARN_SPARSE_STRIDED_PARTS 16
/* ABI 14 (lane core-admission, core/admission_array.mojo): A STRIDED ARRAY. Any array an adapter holds (any rank
 * 0 .. 8, any byte strides, either byte order, any element type below) is ONE borrowed descriptor passed where the
 * dense pointer goes, with MOJOLEARN_LAYOUT_STRIDED or-ed into its dtype word (x_dtype, y_dtype, weights_dtype, an
 * array block's array_dtypes[i], a function's array dtype; a named INTEGERS / DATETIMES / ARRAY value with
 * MOJOLEARN_VALUE_STRIDED). The descriptor says the shape: the call's rows / cols (and a function array's rank / shape
 * words) are not read for it. The core refuses a rank the argument does not take (in Python's words), takes an
 * accepted dtype in C (or, a matrix, Fortran) order by pointer, and converts anything else ONCE (bool, float16, int16,
 * uint16, uint64, a byte-swapped or strided array, a datetime of any unit to nanoseconds). X of rank 3 is n x t x f
 * (its steps the second extent); y of rank 2 is a matrix (as MOJOLEARN_LAYOUT_Y_MATRIX). No adapter converts or copies
 * an array. */
#define MOJOLEARN_LAYOUT_STRIDED 2048
#define MOJOLEARN_STRIDED_WORDS 22
#define MOJOLEARN_STRIDED_SWAP 1          /* flags: the elements are in the other byte order */
/* flags (lane adapters-cost round 2): MOJOLEARN_DTYPE_DATETIME ticks counted from 0000-12-31T00:00:00 (Rata Die day 0:
 * Julia's DateTime milliseconds, Python's date ordinals) instead of 1970-01-01; the core shifts them once (a unit from a
 * day to a microsecond; any other unit, or the flag on another dtype, refused in words). No adapter shifts an epoch. */
#define MOJOLEARN_STRIDED_EPOCH_RATA_DIE 2
/* flags (ABI 15, lane old-python-core r3 NA, same bump, signatures unchanged; core/admission_array.mojo
 * ADMIT_STRIDED_INT_NA): MOJOLEARN_DTYPE_I32 elements whose INT32_MIN is the missing value (R's NA_integer_), or
 * MOJOLEARN_DTYPE_BOOL32 ones (R's logical, the same 4-byte storage, NA the same word). Where the argument casts to
 * float (a member X cast to float32, sample weights) the core converts them once, INT32_MIN as NaN (never by pointer).
 * Where it reads integers (a method taking X as given, ids, integer or bool words, a function or block array, a
 * value), an array holding no NA is taken as any caller's int32 array (BOOL32 as any caller's bool array: one-byte
 * bools where bools are taken, else numpy's bool conversion), after one read-only scan; an NA there is NaN where floats are taken, refused in words where
 * only whole numbers are. The flag on another dtype is refused in words. R lends an integer or logical matrix, rank-3
 * array or table column (a NUMBERS piece) as it is with this flag; no adapter converts one to double. */
#define MOJOLEARN_STRIDED_INT_NA 4
/* flags (ABI 15, lane core-forms B7, same bump, signatures unchanged; core/admission_array.mojo
 * ADMIT_STRIDED_IMAG_PLANE): a COMPLEX array (dtype MOJOLEARN_DTYPE_C64: float32 parts, _C128: float64 parts) given as
 * TWO PLANES, MATLAB / Octave's split complex: `data` the real plane, the word `count` the imaginary plane's address
 * (0: every imaginary part 0), the byte strides those of ONE part (4 or 8 bytes an element, in the planes' own order).
 * The core reads the pairs from the two planes once (never by pointer), in the complex width the argument takes; no
 * adapter interleaves. For an OUTPUT: the same descriptor passed as mojolearn_result_get's dst with
 * MOJOLEARN_LAYOUT_STRIDED in dst_dtype (dst_bytes not read): the core writes a complex field's parts into the two
 * planes at the descriptor's strides (its rank and extents must be the field's; dtype C64 / C128 the planes' part
 * precision), refused in words before anything is written otherwise. */
#define MOJOLEARN_STRIDED_IMAG_PLANE 8
#define MOJOLEARN_DTYPE_BOOL 16          /* one byte, 0 false */
#define MOJOLEARN_DTYPE_I16 17
#define MOJOLEARN_DTYPE_U16 18
#define MOJOLEARN_DTYPE_U64 19
#define MOJOLEARN_DTYPE_DATETIME 20       /* int64 ticks of `unit` x `count` (numpy NPY_DATETIMEUNIT numbers); NaT INT64_MIN */
#define MOJOLEARN_DTYPE_DATETIME_F64 21   /* float64 ticks of `unit` x `count` (W .. ns; R POSIXct: s); NaN is NaT */
/* ABI 15 (lane thin4-core, D2; unreleased, so the same bump): a 4-byte LOGICAL, 0 false and 1 true (R's logical
 * storage). Taken as a dense y: a classifier's labels (any word other than 0 / 1, R's NA INT32_MIN included, refused in
 * words), a regressor's targets (cast to float32); after a fit on such labels classes_ and predict answer in this
 * dtype (allocate 4 bytes a value). Core mirror: core/member_abi.mojo MEMBER_BOOL32. */
#define MOJOLEARN_DTYPE_BOOL32 22
/* (lane w8-core) int64 DURATION ticks of `unit` x `count` (numpy timedelta64; NaT INT64_MIN). Taken only as given, in its
 * unit, by an argument whose dtypes take it (resample's arrays, with MOJOLEARN_DTYPE_DATETIME): such an array's rows come
 * back in the same dtype and unit (a RESULT field's unit word, mojolearn_result_fields word 14); refused in words
 * anywhere else. A MOJOLEARN_DTYPE_DATETIME array given there is likewise kept in its unit (never made nanoseconds). */
#define MOJOLEARN_DTYPE_TIMEDELTA 23
/* MOJOLEARN_DTYPE_DATETIME_F64: converted once to int64 nanoseconds where the argument takes DATETIME_NS: the whole
 * ticks and the fraction apart (the whole part exact), the fraction rounded to the nearest nanosecond, a half up; a
 * value outside int64 nanoseconds, or a unit of Y, M or finer than ns, refused in words. */
typedef struct mojolearn_strided {
    const void *data;       /* element (0, 0, ...) */
    int64_t dtype;          /* MOJOLEARN_DTYPE_* (0 .. 4, 6, 7, 9 .. 12, 15 .. 21) */
    int64_t rank;           /* 0 .. 8 */
    int64_t unit;           /* MOJOLEARN_DTYPE_DATETIME: Y 0, M 1, W 2, D 4, h 5, m 6, s 7, ms 8, us 9, ns 10, ps 11, fs 12, as 13 */
    int64_t flags;          /* MOJOLEARN_STRIDED_SWAP, MOJOLEARN_STRIDED_EPOCH_RATA_DIE, MOJOLEARN_STRIDED_INT_NA */
    int64_t count;          /* MOJOLEARN_DTYPE_DATETIME: the unit multiplier (0 or 1: one unit) */
    /* words 6 .. 13: the extents, axis 0 first (rank of them; the rest 0). Eight named words, not an array
     * declarator, so every language's FFI maps the 22 words as written (core/admission_array.mojo reads words). */
    int64_t extent0, extent1, extent2, extent3, extent4, extent5, extent6, extent7;
    /* words 14 .. 21: the BYTE strides, axis 0 first (rank of them; any sign; the rest 0) */
    int64_t stride0, stride1, stride2, stride3, stride4, stride5, stride6, stride7;
} mojolearn_strided;
/* or-ed into a mojolearn_sparse's flags (lane core-admission, row 34): make the matrix dense for a method that takes
 * dense X only; the descriptor's last word is then the largest element count made dense (0: 5e7). */
#define MOJOLEARN_SPARSE_DENSIFY 4
/* ABI 15 (lane old-python-core r2 F8, same bump, signatures unchanged; core/admission_table.mojo, whose TABLE_* words
 * these mirror): A TABLE X. An X whose columns are not all numbers (text, a language's own cells, fixed-width text,
 * Arrow string columns, categoricals: Python's object / U / S arrays, lists of rows with str cells, pandas object,
 * string, category and Arrow-backed columns, pyarrow tables; R's character and factor columns) is ONE borrowed
 * mojolearn_table passed where x goes, with MOJOLEARN_X_TABLE in x_dtype (mojolearn_member_fit / _call /
 * _call_named; rows / cols are the table's and are not read for it). The table lists its column PIECES; the pieces
 * of one column, in row order, hold the table's rows (a chunked column is several pieces). The core admits it once:
 * into the dense float32 X every estimator reads (a number where a column holds one) and, for each column that is
 * not NUMBERS, the CATEGORY KEYS of its values (the key of a value is the same whatever piece kind carried it: the
 * text "red" from a str cell, an Arrow string, a numpy U cell or a Categorical's category is one category; 5 and 5.0
 * are one category; None, pandas.NA, NaN and an Arrow null are the one missing category). Only GradientBoosting
 * (MOJOLEARN_FAMILY_GBDT) reads such columns: its cat_features columns take their keys (the category map is fitted
 * from them, stored with the model, saved and loaded with it; a value a predict meets that the fit did not see takes
 * the unseen code), and a text column outside cat_features is refused in words naming the cell (X[i][j]). Every
 * family reads a column whose values are all numbers as those numbers, whatever piece carried them (a Categorical of
 * numbers, cells of numbers and pandas.NA, fixed-width text that spells numbers, an Arrow number column); any other
 * family is refused in words when the table holds a column with a value that is not a number (text, None, Arrow text,
 * a Categorical of text). No adapter encodes, sorts or hashes: it lays its cells out once (CELLS) or hands its buffers
 * by pointer (NUMBERS, FIXED_TEXT, ARROW, CODES). A table is taken as the call's x and as a fit's eval_set X (the
 * first eval_set entry of the array block, its array_dtypes word MOJOLEARN_X_TABLE, rank 2, shape the table's rows and
 * cols; named "eval_set X" in refusals). A TABLE OF ARROW NUMBER COLUMNS (only ARROW pieces of boolean, integer or
 * floating format, one piece per chunk) is also taken, with MOJOLEARN_X_TABLE in its dtype word, as a y (y_dtype; one
 * column a vector, several a y matrix), as sample_weight (weights_dtype; one column), as a function's array, as a
 * method's declared array and as a fit's keyword array: the core writes it once as one C-order array (float64,
 * float32 or int64 as its columns promote, or the dtype the reader takes), a null in a floating column NaN and in an
 * integer or boolean column refused; rows / cols / weights_len are not read for it. A classifier answers in the
 * columns' own label dtype. Any other piece kind in such a table is refused in words. A meta-estimator's X (a family
 * other than GBDT) with a column that is not numbers is refused in words. Given column names that reorder X (R's
 * by-name convention) reorder the table's columns and their keys together. */
#define MOJOLEARN_X_TABLE 8192
#define MOJOLEARN_TABLE_WORDS 6
#define MOJOLEARN_COLUMN_WORDS 12
/* the piece kinds (mojolearn_column.kind) */
#define MOJOLEARN_COLUMN_NUMBERS 1      /* data: a mojolearn_strided of rank 1 (any dtype it takes) */
#define MOJOLEARN_COLUMN_CELLS 2        /* data: rows uint8 tags; aux: rows int64 words; text + offsets: the text cells */
#define MOJOLEARN_COLUMN_FIXED_TEXT 3   /* data: row 0's cell; itemsize: a cell's bytes; stride: bytes between rows */
#define MOJOLEARN_COLUMN_ARROW 4        /* data: struct ArrowArray *; aux: struct ArrowSchema * (one chunk) */
#define MOJOLEARN_COLUMN_CODES 5        /* data: a mojolearn_strided of int8 .. int64 codes (-1 missing); aux: count pieces */
/* a CODES piece's flags (lane forms-c, ABI 15, same bump): the codes count from 1 (R's factor, NA_integer_ missing;
 * Julia's CategoricalArray refs, 0 missing): code c is category c - 1, a code at or below 0 the missing category. The
 * core reads them so; no adapter shifts a code. Codes may also be unsigned (uint8 .. uint64: Julia's refs), with or
 * without the flag. */
#define MOJOLEARN_COLUMN_ONE_BASED 1
/* a FIXED_TEXT piece's flags: UCS4 cells in native order (numpy U; without it, bytes: numpy S); the cells are
 * byte-swapped (refused in words) */
#define MOJOLEARN_FIXED_UCS4 1
#define MOJOLEARN_FIXED_SWAPPED 2
/* the tag of one CELLS row: the cell's exact kind (no conversion is made by the adapter; the core decides what each
 * kind is as a number and as a category, and refuses in words what it cannot be) */
#define MOJOLEARN_CELL_NONE 0           /* None / NULL / R NA in a character column: the missing category, not a number */
#define MOJOLEARN_CELL_INTEGER 1        /* an integer or boolean: its int64 value in aux[r] */
#define MOJOLEARN_CELL_REAL 2           /* a floating-point value: its float64 bits in aux[r] (NaN: the missing category) */
#define MOJOLEARN_CELL_TEXT 3           /* text (UTF-8) or bytes (as they are): text[offsets[r] .. offsets[r + 1]) */
#define MOJOLEARN_CELL_NA 4             /* a missing value that is NaN as a number (pandas.NA) */
#define MOJOLEARN_CELL_WIDE 5           /* an unsigned integer at or above 2^63: its value as float64 bits in aux[r] */
#define MOJOLEARN_CELL_OVERFLOW 6       /* an integer outside the 64-bit range (refused in words) */
#define MOJOLEARN_CELL_BAD_TEXT 7       /* text the language cannot encode as UTF-8 (refused as a category) */
#define MOJOLEARN_CELL_OTHER 8          /* a cell of any other kind (refused in words) */
typedef struct mojolearn_column {
    int64_t kind;           /* MOJOLEARN_COLUMN_* */
    int64_t feature;        /* the column of X this piece fills, 0 .. cols - 1 */
    int64_t rows;           /* this piece's rows (a CODES piece's categories: the categories' rows) */
    int64_t flags;          /* FIXED_TEXT: MOJOLEARN_FIXED_*; CODES: MOJOLEARN_COLUMN_ONE_BASED or 0; else 0 */
    const void *data;       /* per kind, above */
    const void *aux;        /* CELLS: int64 words; ARROW: struct ArrowSchema *; CODES: count mojolearn_column pieces of
                               its categories (NUMBERS, CELLS or ARROW; their rows are the k categories in code order) */
    const void *text;       /* CELLS: the text cells' bytes, one after the other */
    const int64_t *offsets; /* CELLS: rows + 1 offsets into text (a cell that is not text: an empty span) */
    int64_t itemsize;       /* FIXED_TEXT: a cell's bytes (4 per character for UCS4) */
    int64_t stride;         /* FIXED_TEXT: the byte step from one row's cell to the next */
    int64_t count;          /* CODES: the number of category pieces at aux */
    int64_t reserved;       /* 0 */
} mojolearn_column;
typedef struct mojolearn_table {
    int64_t rows, cols;               /* the logical X: samples x features */
    int64_t n_pieces;
    const mojolearn_column *pieces;   /* n_pieces pieces, any order between columns, row order within one */
    int64_t flags;                    /* 0 */
    int64_t reserved;                 /* 0 */
} mojolearn_table;
/* ABI 15 (lane forms-c, same bump, signatures unchanged; core/member_host_door.mojo MEMBER_LAYOUT_DEVICE,
 * core/device_route.mojo DEVICE_ARRAY_WORDS, autograd/session_op_admit.mojo `SessionArrays.device_input`): A DEVICE
 * ARRAY THE CALLER OWNS. A framework's tensor that lives on a GPU (PyTorch's CUDA / ROCm tensors, a MAX buffer on its
 * accelerator) is ONE borrowed mojolearn_device_array descriptor passed where the array's pointer goes in an array
 * block, with MOJOLEARN_LAYOUT_DEVICE or-ed into its array_dtypes word (the low byte its dtype, ranks[i] / shapes[i]
 * its logical shape, as for any array). Taken today by a Program's run (ImportedProgram.run and run_torch, Program.run:
 * mojolearn_member_call_named of family MOJOLEARN_FAMILY_NN_SESSION, the method's query 2000) and refused in words by
 * every other method. Such a run's block is the program's inputs, then ONE DEVICE ARRAY PER PROGRAM OUTPUT (4-byte
 * elements in C order: float32, or int32 for an integer output, of the output's shape), which the core writes; every
 * array of the call is a device array (a host input among them is refused: "the inputs use different devices"); no
 * optimize, dynamic shapes or profile. The core reads the inputs DEVICE TO DEVICE into the program's input slots (a
 * float32 C-order input is one device copy, any other dtype or a rank-2 strided one a device cast) and copies the
 * outputs device to device into the caller's arrays: nothing crosses the host. WHERE: a device array is read only by a
 * GPU library of its vendor, on device 0 (the library runs on its first visible device: torch's cuda:0 under the same
 * CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES); any other is refused in words naming .to('cuda:0') or .cpu(): another
 * ordinal, another vendor, the CPU library, and every Metal array (PyTorch exposes no supported raw pointer for an MPS
 * tensor and MAX exposes no Metal buffer a C caller can lend: an Apple GPU array is copied to the host by its owner).
 * LIFETIME: borrowed for the one call. The caller finishes its own writes to the inputs before the call (its
 * framework's stream synchronized: the adapter does it) and keeps every array alive until the call returns; the
 * outputs are written when the call returns (the core synchronizes its own queue). No state keeps a device array. */
#define MOJOLEARN_LAYOUT_DEVICE 16384
#define MOJOLEARN_DEVICE_ARRAY_WORDS 22
typedef struct mojolearn_device_array {
    void *data;             /* the device address of element (0, 0, ...) */
    int64_t dtype;          /* MOJOLEARN_DTYPE_F32 / _F64 / _F16 / _BF16 / _I8 / _I32 / _I64 / _U8 / _U32 (the word's byte) */
    int64_t rank;           /* 0 .. 8 */
    int64_t vendor;         /* MOJOLEARN_VENDOR_CUDA 2 / _HIP 3 (_METAL 1 is refused) */
    int64_t ordinal;        /* the device's index as its framework counts it (torch's device.index) */
    int64_t stream;         /* 0 (the caller synchronized its stream before the call); any other value refused */
    /* words 6 .. 13: the extents, axis 0 first (mojolearn_strided's positions) */
    int64_t extent0, extent1, extent2, extent3, extent4, extent5, extent6, extent7;
    /* words 14 .. 21: the BYTE strides, axis 0 first; any at rank 1 or 2, C order above rank 2 (refused otherwise) */
    int64_t stride0, stride1, stride2, stride3, stride4, stride5, stride6, stride7;
} mojolearn_device_array;
/* Or-ed into the x_dtype (or a float y_dtype) of mojolearn_member_fit / _call: the matrix is COLUMN-MAJOR (R,
 * Julia, Fortran order: element (i, j) at i + j * rows). The core casts such a matrix, or a float64 / int32 / int64
 * X, once into dense row-major float32 (ABI 5; core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR,
 * `member_host_cast`: after a named state's fit-stage checks, where the Python door admits X). */
#define MOJOLEARN_LAYOUT_COLUMN_MAJOR 256
/* `classes` of mojolearn_member_fit (ABI 6): y holds the caller's class LABELS, which the core encodes
 * (core/member_labels.mojo MEMBER_CLASSES_LABELS): NUMBERS (float32, float64, int32 or int64), or, ABI 9, TEXT.
 * THE LABELS RULE (ABI 9, every adapter): NO ADAPTER ENCODES LABELS (an encoding is a sort: computation). Text labels
 * (Python str, R characters and factors, Julia / Go / Rust / C++ strings) travel as a TEXT y: y_dtype
 * MOJOLEARN_DTYPE_TEXT, y_rows values x y_cols 1, ONE buffer holding the values' UTF-8 bytes one after the other, each
 * followed by a NUL byte (the form of a TEXT attribute, so the classes come back in the form they went in; a language
 * holding its strings elsewhere copies them once into this buffer, and a label containing a NUL byte cannot be passed:
 * the core finds the values by their NULs and takes no byte length, as every `const char *` of this API, so the
 * adapter refuses such a label in its one packing copy, the one check the core cannot make; R strings cannot hold
 * one, Rust's CString and Julia's Cstring refuse one, Go and C++ check while they copy).
 * The core sorts them as Python sorts str (by code point; for UTF-8 that is the byte order) with the Python door's
 * encoder, so classes_ and the fitted bits are the Python fit's. Then:
 *   - classes_ is a TEXT attribute: mojolearn_estimator_attribute answers all of it (rows 1, cols its byte count,
 *     MOJOLEARN_DTYPE_TEXT), and it is a LIST read by item: mojolearn_estimator_attribute_items answers the class
 *     count, mojolearn_estimator_attribute_item class i's text with its NUL;
 *   - PREDICT writes the CLASS INDEX of each row (an index 0 .. classes-1 into classes_, in the dtype the dst names:
 *     int32 / int64 / float32 / float64; mojolearn_member_outputs answers int32). A C caller may ask that index in a
 *     dst; every generated adapter asks mojolearn_member_output_form (ABI 14), which answers MOJOLEARN_DTYPE_TEXT with
 *     MOJOLEARN_CALL_FORM_RESULT: the RESULT field holds the LABELS themselves (core/member_labels.mojo
 *     `member_labels_text_values`), so no adapter maps indices. A class-coded RESULT field of a method
 *     (MultiLabelBinarizer.inverse_transform's labels) is written as the labels too. predict_proba /
 *     decision_function columns are in classes_ order (the same index). A dst of MOJOLEARN_DTYPE_TEXT is refused in
 *     words;
 *   - SCORE takes its y as TEXT labels in the same form (a label the fit did not see is a miss);
 *   - a save keeps classes_ (its TEXT bytes) beside the blocks and mojolearn_member_labels_restore gives it back
 *     (dtype MOJOLEARN_DTYPE_TEXT);
 *   - digest_ of such a fit is served: classes_ is hashed as its text (lane M-DIGEST);
 *   - TRANSFORM takes its y as TEXT labels in the same form too (ABI 10: a label transformer's transform, a
 *     splitter's split).
 * A TEXT y of a fit is refused unless classes is MOJOLEARN_CLASSES_LABELS; it is y_rows x 1, or y_rows x c columns for
 * a fit whose y is taken as given (Harmony's batch: its fit input "y:batch[n,c]"). A PARTIAL fit on labels (ABI 10, lanes
 * M-NB / M-MLPSEQ) codes y against the FIRST call's classes: its `classes` (labels) travels as the partial_fit keyword
 * `classes` (an ARRAY / INTEGERS of numbers, or a TEXTS list), Python's classes=; a later call without it uses the
 * first call's. An output='sequence' recurrent predict is sized n x (T width) by mojolearn_member_outputs. Numeric
 * labels keep their path (PREDICT writes the labels themselves); class codes with their count (classes > 0) stay
 * valid. */
#define MOJOLEARN_CLASSES_LABELS -1
/* lane core9 (ABI 15 addition): A MISSING TEXT LABEL (R's NA_character_, a MATLAB <missing> string, Python's None among
 * str labels) travels in a TEXT y as the ONE byte 255 (0xFF, never a byte of valid UTF-8) and its NUL, so no adapter
 * refuses or maps a missing label itself. The core refuses a fit or score given one in np.unique's words ("TypeError:
 * '<' not supported between instances of 'NoneType' and 'str'"; core/member_labels.mojo MEMBER_LABELS_TEXT_NA). */
#define MOJOLEARN_TEXT_NA 255
/* core-owed-a (ABI 15 addition): A NON-STR VALUE AMONG TEXT LABELS (Python's 3 among str labels, a number in an R list
 * of strings) travels in a TEXT y as the byte 254 (0xFE, never a byte of valid UTF-8), then optionally the value's type
 * name in UTF-8 ("int"), then its NUL. The core refuses a fit or score given one in np.unique's words ("TypeError: '<'
 * not supported between instances of 'int' and 'str'"; core/member_labels.mojo MEMBER_LABELS_TEXT_MIXED). */
#define MOJOLEARN_TEXT_MIXED 254
/* lane w14-core (ABI 15 addition): THE FORM OF TEXT LABELS, carried with the fitted state. Or-ed into a TEXT y's dtype
 * word of a FIT: the caller's labels are OBJECTS (Python's object array, a pandas object column); without it TEXT labels
 * are a fixed-width text array (NumPy's '<U': a text array or a list of str). The core keeps the form with the fit (and
 * in its saved state) and answers every label of that fit in it, as scikit-learn answers predict in the dtype of
 * classes_: a RESULT's TEXT field of labels has word 14 of its directory entry (mojolearn_result_fields) =
 * MOJOLEARN_TEXT_FIXED for a fixed-width text array, -1 for objects; a PRESENT_TEXTS attribute form
 * (mojolearn_estimator_attribute_form) has word 3 = MOJOLEARN_TEXT_FIXED, or 0 for classes_ of a fit on object labels.
 * A language with one text type (R, Julia, Go, Rust, C++, MATLAB, Lean) reads neither. (core/member_present.mojo
 * MEMBER_TEXT_OBJECTS, MEMBER_TEXT_FIXED) */
#define MOJOLEARN_TEXT_OBJECTS 32768
#define MOJOLEARN_TEXT_FIXED 1
/* lane w14-core (ABI 15 addition): A BYTE STRING IN A RESULT. A U8 rank-1 field whose word 14 (mojolearn_result_fields)
 * is MOJOLEARN_FIELD_BYTES is ONE byte string: its stored bytes (a NUL kept), its length the field's byte count, as an
 * array travels; never NUL-ended text. A BYTES value answered by the core (get_params of TrainedBpeVocabulary's tokens:
 * MOJOLEARN_VALUE_BYTES in) and a list of byte strings (a ragged attribute) are a LIST ("@nesting") of such fields. A
 * language whose byte string is its uint8 vector reads it as every U8 field; Python reads bytes.
 * (core/member_present.mojo MEMBER_FIELD_BYTES, core/answer_fields.mojo `answer_byte_string`) */
#define MOJOLEARN_FIELD_BYTES 2
/* ABI 14 (lane core-labels-out, row 4): `classes` of mojolearn_member_fit: y AS THE CALLER HOLDS IT. The core routes it
 * by the fit method's schema inputs (core/member_present.mojo `member_present_y_role`): labels encoded (as
 * MOJOLEARN_CLASSES_LABELS), targets cast (an integer y too), a y taken as given kept, and a method of class codes
 * without labels refused in Python's NotImplementedError words. Every generated adapter passes it; none routes y.
 * mojolearn_member_call_named's fits route a given y this way. */
#define MOJOLEARN_CLASSES_GIVEN -2
/* ABI 14: or-ed into y_dtype of mojolearn_member_fit (and of mojolearn_member_output_form): a DENSE y is a MATRIX
 * (rank 2) even of one column (a strided y says its rank itself). The core keeps it with the fit (a "[n,t]" output is
 * then a matrix). 4096: above MOJOLEARN_LAYOUT_STRIDED 2048, which shares the word. */
#define MOJOLEARN_LAYOUT_Y_MATRIX 4096

/* ---- operations (core/member_abi.mojo MEMBER_OP_*) -------------------------------------------- */

#define MOJOLEARN_OP_CAPABILITIES 0
#define MOJOLEARN_OP_NEW 1
#define MOJOLEARN_OP_FREE 2
#define MOJOLEARN_OP_FIT 3
#define MOJOLEARN_OP_PREDICT 4
#define MOJOLEARN_OP_PREDICT_PROBA 5
#define MOJOLEARN_OP_DECISION 6
#define MOJOLEARN_OP_SCORE 7
#define MOJOLEARN_OP_OUTPUTS 8
#define MOJOLEARN_OP_TRANSFORM 9
#define MOJOLEARN_OP_INVERSE_TRANSFORM 10
#define MOJOLEARN_OP_PARTIAL_FIT 11
#define MOJOLEARN_OP_PREDICT_STD 12
#define MOJOLEARN_OP_SCORE_SAMPLES 13
#define MOJOLEARN_OP_EXPORT 14
#define MOJOLEARN_OP_IMPORT 15
/* get_feature_names_out (decision (a)): mojolearn_member_call_named only, no X; its names in the RESULT field "names" */
#define MOJOLEARN_OP_NAMES 64

/* ---- fitted-state blocks (core/member_abi.mojo MEMBER_BLOCK_*) -------------------------------- */

#define MOJOLEARN_BLOCK_COEF 1
#define MOJOLEARN_BLOCK_INTERCEPT 2
#define MOJOLEARN_BLOCK_FEATURE_IMPORTANCES 3
#define MOJOLEARN_BLOCK_SCALARS 4
#define MOJOLEARN_BLOCK_NOTICES 5
#define MOJOLEARN_BLOCK_FAMILY 64
/* flags of mojolearn_member_export: `block` is an index 0 .. count-1 (MEMBER_BLOCK_BY_INDEX) */
#define MOJOLEARN_BLOCK_BY_INDEX 1
/* flags of mojolearn_member_import: this is the last block; the state is checked and marked fitted */
#define MOJOLEARN_IMPORT_DONE 2
/* the name of the fitted-shape block the core adds to a SAVE walk (mojolearn_member_export; never a member's block) */
#define MOJOLEARN_BLOCK_FITTED_SHAPE 63

/* ---- capability bits (core/member_abi.mojo MEMBER_CAN_* and the kind words) ------------------- */

#define MOJOLEARN_CAN_FIT 1
#define MOJOLEARN_CAN_PREDICT 2
#define MOJOLEARN_CAN_PREDICT_PROBA 4
#define MOJOLEARN_CAN_DECISION 8
#define MOJOLEARN_CAN_SCORE 16
#define MOJOLEARN_CAN_TRANSFORM 32
#define MOJOLEARN_CAN_INVERSE_TRANSFORM 64
#define MOJOLEARN_CAN_PARTIAL_FIT 128
#define MOJOLEARN_CAN_PREDICT_STD 256
#define MOJOLEARN_CAN_SCORE_SAMPLES 512
#define MOJOLEARN_CAN_EXPORT 1024
#define MOJOLEARN_CAN_IMPORT 2048
#define MOJOLEARN_CAN_SAMPLE_WEIGHT 4096
#define MOJOLEARN_CAN_CLASSIFIER 524288
#define MOJOLEARN_CAN_MULTI_OUTPUT 1048576
/* ABI 9: a fit of this kind may leave warnings (mojolearn_estimator_notice reads them as text) */
#define MOJOLEARN_CAN_NOTICES 134217728
#define MOJOLEARN_BORROWS_FIT 67108864
#define MOJOLEARN_GIL_FREE 268435456
/* ABI 11 (THE ONE GENERAL PAIR, audit-p3-n-prophet): the kind reads X (Y) AS THE CALLER GAVE IT: its dtype word, layout
 * and stride reach the member, which admits or converts it itself (no float32 cast by the core): ProphetForecaster's
 * time column, Pelt's float64 signal, the survival times, the splitters, TargetEncoder's y. An adapter hands such an
 * input in its own dtype (no conversion of its own). */
#define MOJOLEARN_Y_AS_GIVEN 8589934592
#define MOJOLEARN_X_AS_GIVEN 34359738368
/* (with MOJOLEARN_GIL_FREE) the kind's one-state calls run under the state's OWN lock, never the process lock; a call
 * that names other states takes the process lock, then each named state's lock in ascending handle order (THREADS) */
#define MOJOLEARN_STATE_LOCKED 137438953472

/* ---- families (core/member_families.mojo MEMBER_FAMILY_*; numbers are never reused) ----------- */
/* Routed by every library, on its column (core/member_route_resolve.mojo MEMBER_ROUTE_FAMILIES): every family
 * below up to FORECAST_SEQ except SEARCH and PIPELINE (ENSEMBLE from ABI 9: its estimators are made by name with
 * their nested estimators' handles; GBDT on both columns from ABI 10), and from ABI 11 SURVIVAL .. RANDSTREAM,
 * SPLIT, FORECAST_X, GRAPH, SIGNAL, FFT, BIOMED, SIGNAL_SPATIAL and COVARIANCE (CAUSAL, CONFORMAL and EXPLAIN are
 * served as functions; their member families wait for their lanes). An unrouted family is refused at
 * mojolearn_member_new with a text naming the routed ones; the numbers are here so a caller is written once. */

#define MOJOLEARN_FAMILY_LINEAR 0
#define MOJOLEARN_FAMILY_LOGISTIC 1
#define MOJOLEARN_FAMILY_XLINEAR 2
#define MOJOLEARN_FAMILY_SGD 3
#define MOJOLEARN_FAMILY_CD 4
#define MOJOLEARN_FAMILY_LINEAR_SVM 5
#define MOJOLEARN_FAMILY_KERNEL_SVM 6
#define MOJOLEARN_FAMILY_KERNEL_RIDGE 7
#define MOJOLEARN_FAMILY_KERNEL_APPROX 8
#define MOJOLEARN_FAMILY_NAIVE_BAYES 9
#define MOJOLEARN_FAMILY_DISCRIMINANT 10
#define MOJOLEARN_FAMILY_NEIGHBORS 11
#define MOJOLEARN_FAMILY_XNEIGHBORS 12
#define MOJOLEARN_FAMILY_TREE 13
#define MOJOLEARN_FAMILY_FOREST 14
#define MOJOLEARN_FAMILY_EXTRA_TREES 15
#define MOJOLEARN_FAMILY_GBDT 16
#define MOJOLEARN_FAMILY_DART 17
#define MOJOLEARN_FAMILY_ISOLATION_FOREST 18
#define MOJOLEARN_FAMILY_MLP 19
#define MOJOLEARN_FAMILY_SEQUENCE 20
#define MOJOLEARN_FAMILY_CNN 21
#define MOJOLEARN_FAMILY_PLS 22
#define MOJOLEARN_FAMILY_GP 23
#define MOJOLEARN_FAMILY_KMEANS 24
#define MOJOLEARN_FAMILY_XCLUSTER 25
#define MOJOLEARN_FAMILY_MIXTURE 26
#define MOJOLEARN_FAMILY_DENSITY 27
#define MOJOLEARN_FAMILY_HDBSCAN 28
#define MOJOLEARN_FAMILY_HIERARCHY 29
#define MOJOLEARN_FAMILY_SPECTRAL 30
#define MOJOLEARN_FAMILY_DECOMPOSITION 31
#define MOJOLEARN_FAMILY_XDECOMP 32
#define MOJOLEARN_FAMILY_MANIFOLD 33
#define MOJOLEARN_FAMILY_SCALER 34
#define MOJOLEARN_FAMILY_PREP 35
#define MOJOLEARN_FAMILY_SELECT 36
#define MOJOLEARN_FAMILY_FORECAST 37
#define MOJOLEARN_FAMILY_CHOLESKY 38
#define MOJOLEARN_FAMILY_ENSEMBLE 39
#define MOJOLEARN_FAMILY_SEARCH 40
#define MOJOLEARN_FAMILY_PIPELINE 41
#define MOJOLEARN_FAMILY_TSNE 42
#define MOJOLEARN_FAMILY_FORECAST_SEQ 43
/* ABI 9: the families of pass 3 (44 and 45 were the two spares); a library routes each one once its member lane
 * has landed (mojolearn_member_route_check answers it) */
#define MOJOLEARN_FAMILY_SURVIVAL 44
#define MOJOLEARN_FAMILY_SURVX 45
#define MOJOLEARN_FAMILY_SEQMC 46
#define MOJOLEARN_FAMILY_STATESPACE 47
#define MOJOLEARN_FAMILY_MIXEDMODELS 48
#define MOJOLEARN_FAMILY_BAYES 49
#define MOJOLEARN_FAMILY_NLME 50
#define MOJOLEARN_FAMILY_GEOSTAT 51
#define MOJOLEARN_FAMILY_COPULA 52
#define MOJOLEARN_FAMILY_RANDSTREAM 53
#define MOJOLEARN_FAMILY_CAUSAL 54
#define MOJOLEARN_FAMILY_CONFORMAL 55
#define MOJOLEARN_FAMILY_EXPLAIN 56
#define MOJOLEARN_FAMILY_SPLIT 57
#define MOJOLEARN_FAMILY_FORECAST_X 58
#define MOJOLEARN_FAMILY_GRAPH 59
#define MOJOLEARN_FAMILY_SIGNAL 60
#define MOJOLEARN_FAMILY_FFT 61
/* 62 .. 72: the neural / language-model surface's (docs/plans/C_LIBRARY_NN_SURFACE.md section 8), defined below (ABI 13). ABI 11: the
 * second batch's families named by its lanes (the time-varying Cox model, the ECG detectors and ComBat; CSP / SPoC /
 * Xdawn; the covariance estimators); COUNT is the highest number + 1 (a number is never reused). */
#define MOJOLEARN_FAMILY_BIOMED 73
#define MOJOLEARN_FAMILY_SIGNAL_SPATIAL 74
#define MOJOLEARN_FAMILY_COVARIANCE 75
/* ABI 13 (lane wire-core, docs/plans/WIRE_WAVE1_CONTRACT.md A1): the neural / language-model surface's numbers by
 * docs/plans/C_LIBRARY_NN_SURFACE.md section 8 and the parallel lanes' 76, 77. Wave 2 (lane wire-core2): 63, 64 (by
 * the layer kind, NEW word 0) and 69 are routed; the second wave (lane integ2): 66 is routed (lane nn2b2's optimizers). */
#define MOJOLEARN_FAMILY_NN_SESSION 62
#define MOJOLEARN_FAMILY_NN_SEQUENTIAL 63
#define MOJOLEARN_FAMILY_NN_LAYER 64
#define MOJOLEARN_FAMILY_NN_BLOCK 65
#define MOJOLEARN_FAMILY_NN_OPTIM 66
#define MOJOLEARN_FAMILY_NN_SCHEDULE 67
#define MOJOLEARN_FAMILY_NN_GENERATOR 68
#define MOJOLEARN_FAMILY_NN_SCVI 69
#define MOJOLEARN_FAMILY_LM_TOKENIZER 70
#define MOJOLEARN_FAMILY_LM_BYTE 71
#define MOJOLEARN_FAMILY_LM_CAUSAL 72
#define MOJOLEARN_FAMILY_PARALLEL 76
#define MOJOLEARN_FAMILY_CROSS_VENDOR 77
#define MOJOLEARN_FAMILY_COUNT 78

/* ---- named parameter values (core/member_schema_types.mojo SCHEMA_VALUE_*) ------------------- */
/* A value is (kind, number, integer, text, tuple): INT reads `integer` (an exact int64; `number` when no integers
 * are given), FLOAT / BOOL read `number` (a bool is 0 or 1), TEXT reads `text` (UTF-8, NUL-terminated), NUMBERS
 * reads `tuple` (integers[i] doubles: a tuple of numbers, MinMaxScaler's feature_range), NONE reads none of them
 * (Python's None). Python's int / float / bool / str / tuple of floats / None. */

#define MOJOLEARN_VALUE_INT 0
#define MOJOLEARN_VALUE_FLOAT 1
#define MOJOLEARN_VALUE_BOOL 2
#define MOJOLEARN_VALUE_TEXT 3
#define MOJOLEARN_VALUE_NONE 4
#define MOJOLEARN_VALUE_NUMBERS 5
/* ABI 8: an ARRAY (a float64 matrix or vector): integers[i] its element count, numbers[i] its columns (0: a vector),
 * tuples[i] its elements row-major. A DICT: integers[i] its entry count n; text keys: texts[i] the n keys joined by
 * "\x1f" (the unit separator) and tuples[i] the n values; numeric keys: texts[i] NULL and tuples[i] the n keys then
 * the n values. Both borrowed for the call.
 * ABI 13 (wave 2, lane wire-core2; lane nn3b W1): a DICT with text keys may give TEXT values: texts[i] is then the n
 * keys joined by "\x1f", then "\x1e" (the record separator), then the n value texts joined by "\x1f" (an empty item for
 * a numeric value); tuples[i] holds NaN for a text value. A texts[i] without "\x1e" carries no text values (TransformerBlock
 * rope_scaling={'type': 'linear', 'factor': 2.0}). */
#define MOJOLEARN_VALUE_ARRAY 6
#define MOJOLEARN_VALUE_DICT 7
/* ABI 9: A NESTED ESTIMATOR is a STATE HANDLE of this library (an estimator made by name: a meta-estimator's
 * `estimator`, a search's base estimator, a splitter given as `cv`, a make_scorer specification). An ESTIMATOR value
 * is integers[i], the handle (0 is refused; Python's None is MOJOLEARN_VALUE_NONE). An ESTIMATOR_LIST value is
 * integers[i] the count n and handles[i] its n handles (int64: a handle has 64 bits, so it never travels as a double),
 * each a handle or MOJOLEARN_HANDLE_DROP ('drop') / MOJOLEARN_HANDLE_PASSTHROUGH ('passthrough') where the parameter
 * takes them; texts[i] the n names joined by "\x1f" for a list of (name, estimator) pairs, NULL for a plain list.
 * The meta-estimator CLONES each nested estimator's settings when it is made, as scikit-learn clones at fit: the
 * caller may free its nested handles at once, and a later change of a nested state does not reach the
 * meta-estimator. A handle of another loaded library (another column or mode), a freed handle or a made-up one is
 * refused in words. These values travel only through the calls that take `handles`
 * (mojolearn_estimator_new_with_handles, mojolearn_member_call_named, mojolearn_function_call / _outputs,
 * mojolearn_estimator_set_params); elsewhere they are refused in words. */
#define MOJOLEARN_VALUE_ESTIMATOR 8
#define MOJOLEARN_VALUE_ESTIMATOR_LIST 9
/* ABI 9: n tensor ids of a neural session (integers[i] the count, handles[i] the ids): the neural surface's value
 * kind; read since ABI 13 (a tensor parameter's list; a single id is an INT value). */
#define MOJOLEARN_VALUE_TENSORS 10
/* ABI 13: BYTES, a list of byte strings that may hold NUL bytes (a tokenizer's token bytes): integers[i] the item
 * count n, texts[i] the items' bytes back to back, handles[i] the address of n int64 byte lengths. Borrowed for the
 * call. Read only by a parameter that takes bytes; refused in that parameter's text words elsewhere. */
#define MOJOLEARN_VALUE_BYTES 15
/* ABI 10 (decision (c)): INTEGERS, an EXACT int64 array (naive Bayes classes above 2^53, a GBDT's index lists, an int
 * list Python checks by type): integers[i] its element count, numbers[i] its columns (0: a vector, as ARRAY), tuples[i]
 * points at its int64 elements row-major. TEXTS, a list of texts (Harmony's reference values, a categories list, a
 * partial_fit's text classes): integers[i] its item count, texts[i] points at that many NUL-ended UTF-8 values back to
 * back (a value holding a NUL cannot be passed). Both borrowed for the call; the core keeps the exact elements beside
 * their float64 view (core/member_schema_types.mojo SchemaValue.exact / .texts), and get_param answers the kind they
 * were given as (mojolearn_estimator_get_param_items: the elements). */
#define MOJOLEARN_VALUE_INTEGERS 11
#define MOJOLEARN_VALUE_TEXTS 12
/* ABI 11: DATETIMES, an int64 array of NANOSECONDS since 1970 (numpy datetime64[ns]), laid out as INTEGERS (integers[i]
 * its count, numbers[i] its columns, tuples[i] its int64 words); read only by a parameter whose times may be datetimes
 * (ProphetForecaster's changepoints), refused in the parameter's words elsewhere.
 * CALLABLE, a value of the caller's language that is a function (a Python callable, an R function, a Go func): texts[i]
 * its repr (or NULL). No function of the caller is ever called by the core (no callbacks: AGENTS.md "No calls back into
 * Python"); the core refuses the value in the parameter's own words (the native alternative it names), so an adapter
 * passes a callable through instead of deciding the refusal itself. */
#define MOJOLEARN_VALUE_DATETIMES 13
#define MOJOLEARN_VALUE_CALLABLE 14
/* Lane fix-py: AN OBJECT OF THE CALLER'S LANGUAGE that is no value the core reads (not a number, text, bool, none,
 * list, array, dict, nested value, callable or estimator: a Python object of another class, a subclass of int / float
 * / str whose hooks an adapter never runs). texts[i] a NUL-ended description naming its type ("<Seed object, a
 * subclass of int>"), never its repr (a repr is the caller's code). The core refuses it AT THE PARAMETER'S STAGE, in
 * order with every other refusal (an unknown name first, an earlier stage's refusal first), as a TypeError naming the
 * parameter; an adapter never refuses it itself. */
#define MOJOLEARN_VALUE_OBJECT 18
/* ABI 14 (lane core-params, core/member_param_tree.mojo): A NESTED VALUE of the caller's language (a list / tuple /
 * dict of scalars, lists and dicts: a param_grid, a (host, port) pair, a list of commit dicts, a checkpoint dict, a
 * check's data, torch's param groups), laid out pre-order as n NODES: integers[i] n; handles[i] the address of 2n int64
 * words (node j: words[2j] = its kind | (its child count << 8), words[2j+1] an INT's exact value, an ESTIMATOR's handle
 * or an ARRAY's position in the call's array block, else 0); tuples[i] n doubles (a FLOAT's or BOOL's value, else 0);
 * texts[i] n NUL-ended UTF-8 texts back to back (a TEXT node's text, "" for any other). Node kinds:
 * MOJOLEARN_VALUE_INT 0, _FLOAT 1, _BOOL 2, _TEXT 3, _NONE 4, _ESTIMATOR 8, MOJOLEARN_TREE_LIST 20, MOJOLEARN_TREE_TUPLE
 * 21, MOJOLEARN_TREE_DICT 22 (its child count ENTRIES follow, each a key node then its value node), MOJOLEARN_TREE_ARRAY
 * 23. THE NODE WORD, ONE LAYOUT (fix-py audit, 2026-12-10): bits 0-7 the kind, bits 8 and up the child count (0 for a
 * leaf); MOJOLEARN_VALUE_UNTYPED (bit 10) is read on a LEAF's word only (it is or-ed into a FLOAT leaf, whose count is
 * 0); on a container node (LIST, TUPLE, DICT, RECORD) bit 10 is bit 2 of its count and is never read as a flag.
 * Borrowed for the call; it travels through the calls that take `handles` (mojolearn_estimator_new_with_handles /
 * _new_with_block / _new_framework, _set_params, mojolearn_member_call_named, mojolearn_function_call). The core reads
 * it: a "json_text" param gets its JSON text, a param_grid its candidates, a param-groups param its ParamGroup states.
 * An adapter only lays its value out. */
#define MOJOLEARN_VALUE_TREE 16
/* (Deleted, thin-core audit 2026-12-09, after lane adapters-thin: MOJOLEARN_VALUE_FOLD_PAIRS 17, THE FOLDS WORDS
 * value kind. No adapter sends it: explicit folds are ONE TREE, below "EXPLICIT FOLDS AS A TREE". Kind 17 stays
 * unused; a value of kind 17 is refused as an unknown kind.) */
/* ABI 15 (lane wiring-core): or-ed into a TREE kind holding explicit folds: their rows count from 1 (a 1-based language:
 * Julia, R); the core takes 1 off each row once, at admission. No adapter shifts an index. Or-ed into an INT /
 * INTEGERS / NUMBERS / ARRAY value of positions: each element is a whole number of at least 1 (1 taken off once), or -1,
 * "no position" in every base (kept -1); any other element is refused in words (lane capi-root2). */
#define MOJOLEARN_VALUE_BASE1 512
/* ABI 15 (lane wiring-rows): or-ed into an INTEGERS kind: its 0 / 1 elements are a BOOLEAN array's (NumPy bool, a list
 * of bools, a logical vector), which a parameter that tells a mask from indices reads (TotalCountNormalizer's columns).
 * Never shifted by MOJOLEARN_VALUE_BASE1. */
#define MOJOLEARN_VALUE_BOOLS 128
/* A DICT NODE'S KEYS (lane w80-r-adapter, same ABI: word 2 of a DICT node was always 0): word 2 = 1 says its TEXT keys
 * are the language's NAMES, given by a language whose only map has text keys (an R named list): a key that spells a
 * number then names the numeric class it spells where a dict is matched to a fit's labels (class_weight =
 * list("0" = 1, "1" = 2) on labels 0 / 1). Word 2 = 0, every other adapter: the keys are as the caller gave them, so a
 * TEXT key names only a text label (Python's {'0': 2} on int labels is scikit-learn's absent-key refusal). The core
 * reads the word; an adapter only states it. */
#define MOJOLEARN_TREE_LIST 20
#define MOJOLEARN_TREE_TUPLE 21
#define MOJOLEARN_TREE_DICT 22
#define MOJOLEARN_TREE_ARRAY 23
/* ABI 15 (lane adapters-thin, row 6): TREE LEAVES FOR ANY VALUE, so digest(value) takes the value as ONE TREE (every
 * adapter's tree packer; the nine structure encoders are gone). MOJOLEARN_TREE_BYTES 24: bytes; with word 2 = its byte
 * count + 1 (lane thin3-core) its text is the RAW bytes (a NUL among them kept) and the core writes their lower-case
 * hex itself, so no adapter writes hex text; word 2 = 0 (the old form) its text the bytes as lower-case hex (two
 * digits a byte); the same digest either way; MOJOLEARN_TREE_BIGINT 25: an int outside int64, its text
 * the decimal digits with an optional '-'; MOJOLEARN_TREE_RECORD 26: an OBJECT as the language holds it (a class
 * instance, a struct of a class), its text the class name, its child count ENTRIES as a DICT's (a key node then its
 * value node; EVERY field: the core keeps those whose key is a text not starting with '_'); MOJOLEARN_TREE_OTHER 27: any
 * other value, its text the type's name (refused in Python's words where it is reached). An ARRAY node of the digest
 * is item k of its "items" array list (word 2 = k; a bool array lent with MOJOLEARN_DTYPE_BOOL). The core writes the
 * structure text from the tree (core/member_param_tree.mojo `tree_digest_structure`), so a digest is the same bits as
 * before. A node of these kinds given to any other reader (a param_grid, a json_text param) is refused in its words.
 * A TEXT LEAF WITH ITS LENGTH (thin-core audit): a TEXT node's word 2 may be its UTF-8 byte length + 1; the core then
 * reads exactly that many bytes from the texts buffer (a NUL byte among them is part of the text) and skips the NUL
 * that still follows them. Word 2 = 0 is the NUL-ended form, as before. Every adapter sends the length for the TEXT
 * leaves of digest's tree, so a text holding NUL digests as the old encoders' "s<hex of every byte>;". */
#define MOJOLEARN_TREE_BYTES 24
#define MOJOLEARN_TREE_BIGINT 25
#define MOJOLEARN_TREE_RECORD 26
#define MOJOLEARN_TREE_OTHER 27
/* ABI 15 (lane adapters-thin, rows 7, 8): EXPLICIT FOLDS AS A TREE. A TREE value whose root is a non-empty LIST or
 * TUPLE of pairs, each a LIST or TUPLE whose items are LISTS or TUPLES of INT nodes (scikit-learn's cv given as
 * [(train, test), ...]), is read by the core as explicit folds: the core makes an `_IterableCV` splitter of them for a
 * `cv` parameter (a handle the caller never sees, freed exactly once by what keeps it: with the state for a
 * construction, set_params or a search's grid entry; with the RESULT for a call that keeps one, at
 * mojolearn_result_free; after the call otherwise, and at once on a refusal), or takes them as `_IterableCV`'s own cv;
 * travels through the calls that take `handles`. A pair of other than two sides is refused in scikit-learn's words
 * ("each explicit fold must contain exactly train and test indices"). A function's "tree_structure" param (digest's
 * value) keeps its TREE: it is data there, never folds. MOJOLEARN_VALUE_BASE1 or-ed into the TREE kind: its rows count
 * from 1.
 * An adapter lays its value out as it lays out any nested value (a side as a LIST of INT nodes, never an ARRAY node)
 * and never detects folds or writes the folds words. */
/* ABI 14 (lane core-admission): or-ed into kinds[i] of an INTEGERS / DATETIMES / ARRAY value: tuples[i] is a
 * `mojolearn_strided` descriptor (rank 1 or 2; the core admits and copies it once into its own form). */
#define MOJOLEARN_VALUE_STRIDED 64
/* ABI 14 (leftovers3 W-LO9): a None inside a NUMBERS value or a DICT's numbers is THIS NaN (bits 0x7FF800004E4F4E45),
 * never a plain NaN (a caller's own NaN stays a NaN). */
#define MOJOLEARN_NONE_NAN_BITS 0x7FF800004E4F4E45ULL
#define MOJOLEARN_HAS_CORE_PARAMS 1
/* ABI 11 (decision (q); lane LENT, core/member_lent.mojo): THE LENT ARRAY. A flag or-ed into kinds[i] of an ARRAY given
 * to a CONSTRUCTION (mojolearn_estimator_new_named / _new_with_handles, mojolearn_estimator_set_params): the elements
 * at tuples[i] are LENT TO THE STATE, not copied: the C entry, the core's reader and the state keep only the address.
 * WHAT IS LENT: integers[i] >= MOJOLEARN_LENT_MIN_ELEMENTS float64 elements, DENSE, C (row-major) order, numbers[i]
 * columns (0 a vector): the ARRAY encoding exactly. A smaller ARRAY is copied (the flag is ignored: a setting-sized
 * value); an INTEGERS or DATETIMES value with the flag is converted once into the core's own form (a copy, owned by the
 * state); another dtype, a strided or a Fortran-order array is the ADAPTER's to make contiguous float64 first (it then
 * keeps that copy) or to pass without the flag.
 * WHO OWNS: the caller (its language's array). UNTIL WHEN: until the state is freed (mojolearn_member_free), or until
 * mojolearn_estimator_set_params gives that parameter a new value, whichever comes first (the parameters set_params
 * does not give stay borrowed by the remade state). A state made from it (mojolearn_estimator_clone, a meta-estimator's
 * nested clone, a state an attribute hands back, MixedLM's Results.model) BORROWS THE SAME MEMORY under the same rule,
 * so the array's life extends to the last such state. WHAT AN ADAPTER MUST KEEP ALIVE: the array object itself,
 * unmodified and not moved, held by the model object beside the handle (a reference in the R / Python / Julia object,
 * a pinned slice in Go, an owned Vec / Arc in Rust, an owning member in C++), and copied onto every object made from
 * it (a clone, a returned model). THE CORE never writes it and reads it where it needs the data: a mixed model reads
 * its data in place at every fit and predict; a Kalman filter and a kriging model convert their matrices to their
 * float32 form once, when the state is made; the forecasters' endog (an auxiliary array) is converted once when the
 * state is made; every other estimator packs the elements into its own settings once (its one copy). THE DIGEST
 * hashes the elements, read from the caller's memory when it is asked (never the address): a lent and a copied
 * construction of the same values have the same digest. MOJOLEARN MODEL FILES (mojolearn_model_save) hold the bytes;
 * a loaded state owns its arrays. Without the flag the value is copied once during the call and owned by the state.
 * On a fit keyword, a method keyword or a function value the flag means "lent for the call" (the same as without it).
 * mojolearn_estimator_get_param of a lent value answers the plain kind (ARRAY), its count and columns, and in *handle
 * THE CALLER'S OWN ADDRESS (0 for a copied value): no copy is made; _get_param_items copies the elements out of it. */
#define MOJOLEARN_VALUE_LENT 256
#define MOJOLEARN_LENT_MIN_ELEMENTS 64
/* ABI 15 (lane adapters-thin, row 9): THE CORE ALONE DECIDES VIEW OR COPY. An adapter may or the LENT flag into EVERY
 * ARRAY it gives a construction or set_params (whatever its size, its param, its kind) and holds the array object as
 * the rule above says; the core keeps a view where the rule above lends (>= MOJOLEARN_LENT_MIN_ELEMENTS dense float64
 * C order; a float32 NN-block state described by a strided descriptor) and copies everything else, exactly as before.
 * No adapter compares a size with MOJOLEARN_LENT_MIN_ELEMENTS or keeps a list of lent params. (MATLAB passes no LENT:
 * copy-on-write arrays; an open decision.) */
/* ABI 15 (lane adapters-thin, rows 25, 26): or-ed into the kind of a FLOAT value given BY NAME at the top level (not a
 * TREE node, not a NUMBERS item): the double came from a language whose numbers are untyped (R, MATLAB: 8 is a
 * double), so the core decides int or float by the parameter's value type, the rule those adapters applied, verbatim:
 * a WHOLE finite double (|v| < 9.2e18, inside int64) given to a parameter whose value type takes an int is an INT when the type takes
 * no float or |v| > 1, else it stays a FLOAT (max_features = 1 is the fraction 1.0, max_features = 3 the count 3).
 * Typed languages never set it.
 * ABI 15 (lane core-forms, B5; same bump, signatures unchanged): also or-ed into a STRIDED NUMBERS value
 * (MOJOLEARN_VALUE_NUMBERS | MOJOLEARN_VALUE_STRIDED: tuples[i] a mojolearn_strided of rank 1 or 2, any real, integer
 * or bool dtype, as the language holds it) and into a TEXT value: the core chooses the kind by the parameter's stated
 * value type, the rule R's and MATLAB's adapters applied: a bool array is INTEGERS | BOOLS where the type takes
 * "integers" / "bools_mask"; an integer array INTEGERS (exact) where it takes an array, list, tuple or integers; a real
 * array INTEGERS (each a whole number, a fraction refused in words) for a "bools_mask" parameter or an "integers" /
 * positions one with no array / list / tuple form, else ARRAY ("array", rank 1 a vector, rank 2 a matrix) or NUMBERS
 * ("tuple" / "list"); any other type refuses it in the parameter's words. A TEXT is a TEXTS list of one where the type
 * takes "texts" and not "str", else the TEXT. Construction, set_params, method keywords and function values. No
 * adapter reads the manifest's value type to choose a kind.
 * ABI 15 (lane core-asks, same bump, signatures unchanged): THE ONE RULE FOR EVERY UNTYPED VALUE. A function's values
 * are read by the function's own params exactly as a construction's and a method keyword's are (its schema states each
 * named argument's value type; resolved once when the call's values are decoded), so no adapter chooses a function
 * value's kind either. And the flag is also or-ed into four forms a language holds whose reading the parameter's type
 * decides (each sent as the language holds it):
 *   a BYTE STRING      MOJOLEARN_VALUE_BYTES of ONE item: one BYTES item where the type takes "bytes"; else, where it
 *                      takes "array", the NUMBERS of its byte values; else the object "<bytes object>" (numbers[i] 0)
 *                      or "<bytearray object>" (numbers[i] 1), refused at the parameter's stage.
 *   a NAME             MOJOLEARN_VALUE_CALLABLE (a function, or a class: numbers[i] 1 for a type, 0 for a function) or
 *                      MOJOLEARN_VALUE_OBJECT (a type the language holds as an object: a NumPy dtype), texts[i] its
 *                      repr / description as always, tuples[i] the address of its NUL-ended NAME: the TEXT of the name
 *                      where the parameter is stated "callable_by_name" (a function) / "type_as_name" (a type), else the
 *                      CALLABLE / OBJECT it is.
 *   a LISTED CONTAINER a TREE whose root is a LIST of its items, the root node's text the container's description
 *                      ("<range object>"): where the type takes "array", its items as a list is read (all numbers a
 *                      NUMBERS, all texts a TEXTS, else the TREE list); else that object, refused at the parameter's
 *                      stage. A dict is a TREE whose root is a DICT: the list of its KEYS where the type takes "array"
 *                      and not "dict", else the dict.
 *   a TUPLE WITH None  a TREE whose root is a TUPLE of INT / FLOAT / NONE leaves: where the type takes "tuple", NUMBERS
 *                      with MOJOLEARN_NONE_NAN_BITS for each None; else the same TREE with a LIST root.
 * UNTYPED | INT at the top level carries a language integer outside int64. integers[i] holds
 * its low 64 bits and texts[i] its decimal spelling. Parameters declaring low_bits consume the
 * integer word. Other parameters retain their existing reading of the decimal spelling. */
#define MOJOLEARN_VALUE_UNTYPED 1024
#define MOJOLEARN_HANDLE_DROP -1
#define MOJOLEARN_HANDLE_PASSTHROUGH -2

/* ---- methods and attributes (core/member_schema_types.mojo SCHEMA_INPUT_* / _OUTPUT_* / _ROLE_*) ----- */
/* A method's inputs, a mask: X (float32 rows x features), y (float32 targets; with Y_CODES int32 class codes
 * 0 .. classes-1, the labels encoded by the caller), optional float32 sample weights. */
#define MOJOLEARN_INPUT_X 1
#define MOJOLEARN_INPUT_Y 2
#define MOJOLEARN_INPUT_Y_CODES 4
#define MOJOLEARN_INPUT_WEIGHTS 8
/* y may also be the caller's numeric labels (classes = MOJOLEARN_CLASSES_LABELS); the core encodes them (ABI 6) */
#define MOJOLEARN_INPUT_Y_LABELS 16
/* ABI 8: partial_fit's `classes` (labels, optional); a forecaster's exogenous matrix (optional); a sequence fit's
 * per-row lengths (optional); a method without X (a forecaster's fit, a transformer whose only input is y); X of rank
 * 3 (rows x steps x features, given as rows x (steps * features)); scalar arguments (steps / h / start / end). */
/* ABI 11 (decision (m)): a forecaster's `exog`, a sequence fit's `lengths` and the per-record columns of a record fit
 * (NonlinearMixedEffects' AMT, ...) are passed as METHOD KEYWORDS of that name, an ARRAY / INTEGERS value (float64
 * matrix or vector) on mojolearn_member_fit and mojolearn_member_call_named: lent to the member for the call, not
 * packed. These two bits say the method takes them. */
#define MOJOLEARN_INPUT_CLASSES 32
#define MOJOLEARN_INPUT_EXOG 64
#define MOJOLEARN_INPUT_LENGTHS 128
#define MOJOLEARN_INPUT_NO_X 256
#define MOJOLEARN_INPUT_X3 512
#define MOJOLEARN_INPUT_SCALARS 1024
/* ABI 9 amended (lane P3-W1B): y may be left out (Python's y=None: HighlyVariableGenes' batches). A fit method with
 * MOJOLEARN_INPUT_Y and without this bit refuses a missing y in Python's words ("TypeError: <Estimator>.fit() missing
 * 1 required positional argument: 'y'"), after an unknown keyword and before any stage: no adapter decides it. */
#define MOJOLEARN_INPUT_Y_OPTIONAL 2048
/* ABI 10 (decision (g), C_LIBRARY_SPARSE_INPUT.md 2.4): the method's X may be a sparse descriptor (mojolearn_sparse,
 * MOJOLEARN_LAYOUT_SPARSE). 4096, not the design's 2048, which MOJOLEARN_INPUT_Y_OPTIONAL took first. */
#define MOJOLEARN_INPUT_SPARSE 4096
/* ABI 10 (lane audit-p3-m-xcl X3; schema "y:batch[n,c]"): y is handed to the member AS GIVEN (no label encoding, no
 * cast): Harmony's batch covariates. SCHEMA_INPUT_Y_RAW in core/member_schema_types.mojo. */
#define MOJOLEARN_INPUT_Y_RAW 8192
/* ABI 15 (lane wiring-core): X of rank 4 (n x c x h x w, a CNN's images): pass it as n rows of c * h * w columns in C
 * order (the member reads n x CHW; no steps word). SCHEMA_INPUT_X4 in core/member_schema_types.mojo. */
#define MOJOLEARN_INPUT_X4 16384
/* ABI 15 (lane old-python-core r2): the method's y is a VECTOR (its schema y has one axis: "y:F32[n]", "y:labels[n]").
 * A fit given an (n, 1) y with MOJOLEARN_LAYOUT_Y_MATRIX ravels it and raises a DataConversionWarning
 * (MOJOLEARN_NOTICE_CATEGORY_DATA_CONVERSION; scikit-learn's column_or_1d). SCHEMA_INPUT_Y_VECTOR in
 * core/member_schema_types.mojo. */
#define MOJOLEARN_INPUT_Y_VECTOR 32768
/* ABI 15 (lane core-forms, T1; same bump): EACH OUTPUT ROW DEPENDS ON ITS OWN INPUT ROW AND THE FITTED STATE ALONE: the
 * answer for two X stacked is the two answers stacked, bit for bit, so a serving front-end may join several requests'
 * rows into one call. Set only where the schema states it for the algorithm (the manifest's method key
 * "rows_independent"); a method without it (a signal filter along the rows, a forecast over a horizon, anything that
 * reads other rows) is called once per request. A row-count output (MOJOLEARN_OUTPUT_ROWS) says nothing of it. */
#define MOJOLEARN_INPUT_ROWS_INDEPENDENT 65536
/* (w12-audit; additive, signatures unchanged): the fit's y is one series per row (schema "y:F32[s,o]": ARIMA, Theta,
 * ETS, GARCH, Prophet). A y given as a VECTOR (rank 1, without MOJOLEARN_LAYOUT_Y_MATRIX) is ONE series of its values,
 * taken by the core as 1 x n (the same words, no copy), as statsmodels' endog: no adapter reshapes it.
 * SCHEMA_INPUT_Y_SERIES in core/member_schema_types.mojo. */
#define MOJOLEARN_INPUT_Y_SERIES 131072
/* Its output: the estimator itself (fit), rows x mojolearn_member_outputs columns of the output dtype, or one
 * double (mojolearn_member_call's *value: score). */
#define MOJOLEARN_OUTPUT_SELF 0
#define MOJOLEARN_OUTPUT_ROWS 1
#define MOJOLEARN_OUTPUT_SCALAR 2
/* ABI 9: the method's outputs are kept in a RESULT handle (mojolearn_member_call_named's *result; read by name with
 * mojolearn_result_get): data-sized outputs (radius_neighbors) */
#define MOJOLEARN_OUTPUT_RESULT 3
/* The STAGE of a parameter's checks (the manifest's "stages"; capi/mojolearn_estimators.h lists each parameter's):
 * where its refusal is raised (the "STAGES" paragraph below). */
#define MOJOLEARN_STAGE_CONSTRUCT 0
#define MOJOLEARN_STAGE_FIT 1
#define MOJOLEARN_STAGE_FIT_XY 2
#define MOJOLEARN_STAGE_FIT_DATA 3
#define MOJOLEARN_STAGE_FIT_X 4
#define MOJOLEARN_STAGE_CALL 5
/* ABI 11 (audit-p3-n-geo S-A; core/member_schema_types.mojo SCHEMA_STAGE_UNFITTED_CALL, the manifest's "stages"
 * "unfitted_call"): checked at construction; its refusal is raised by the state's calls made BEFORE its first fit (a
 * VariogramModel's variogram() / covariance() unfitted), and the first successful fit replaces it */
#define MOJOLEARN_STAGE_UNFITTED_CALL 6
/* How a SCORE method is answered (the manifest's "scores", a method's "score"): the member's own score, or the core's
 * predict then accuracy / R^2 / R^2 with sample_weight (mojolearn_member_call SCORE). */
#define MOJOLEARN_SCORE_MEMBER 0
#define MOJOLEARN_SCORE_ACCURACY 1
#define MOJOLEARN_SCORE_R2 2
#define MOJOLEARN_SCORE_R2_WEIGHTED 3
#define MOJOLEARN_SCORE_MEMBER_OR_ACCURACY 4
/* What the output's numbers are: values; class codes (map them back to the caller's labels); cluster numbers
 * from 0 (a language numbering from 1 adds 1). */
#define MOJOLEARN_ROLE_VALUES 0
#define MOJOLEARN_ROLE_CLASS_CODES 1
#define MOJOLEARN_ROLE_CLUSTER_LABELS 2

/* ---- functions (core/function_call.mojo FUNCTION_*; ABI 9) ------------------------------------- */
/* An output's kind (mojolearn_function_output *kind): one number (into `values`), an array whose shape the inputs
 * give (into its dst, or kept in the RESULT when no dst is given), data whose size is known only after the call
 * (kept in the RESULT). */
#define MOJOLEARN_OUTPUT_KIND_SCALAR 0
#define MOJOLEARN_OUTPUT_KIND_ARRAY 1
#define MOJOLEARN_OUTPUT_KIND_DATA 2
/* The dtypes an array of a function takes as given (mojolearn_function_array *dtypes, a mask); LABELS: any numeric
 * dtype, read as labels. */
#define MOJOLEARN_FUNCTION_DTYPE_F32 1
#define MOJOLEARN_FUNCTION_DTYPE_F64 2
#define MOJOLEARN_FUNCTION_DTYPE_I32 4
#define MOJOLEARN_FUNCTION_DTYPE_I64 8
#define MOJOLEARN_FUNCTION_DTYPE_LABELS 64
/* ABI 11 (THE ONE dtype table; the bit is 1 << the dtype code): uint8 (a mask, a fingerprint), TEXT (an array of
 * labels or names: rank 1 [values] or rank 2 [values, bytes], its NUL-ended UTF-8 values back to back), bfloat16,
 * uint32, int8, complex64, complex128. */
#define MOJOLEARN_FUNCTION_DTYPE_U8 16
#define MOJOLEARN_FUNCTION_DTYPE_TEXT 32
#define MOJOLEARN_FUNCTION_DTYPE_BF16 128
#define MOJOLEARN_FUNCTION_DTYPE_U32 512
#define MOJOLEARN_FUNCTION_DTYPE_I8 1024
#define MOJOLEARN_FUNCTION_DTYPE_C64 2048
#define MOJOLEARN_FUNCTION_DTYPE_C128 4096
/* float16 (MOJOLEARN_DTYPE_F16 6; 1 << 13, never 1 << 6, which is LABELS): core/function_call.mojo FUNCTION_DTYPE_F16
 * (lane AUDIT-W2-CAPI: the core declared it, the header did not) */
#define MOJOLEARN_FUNCTION_DTYPE_F16 8192
/* bool (MOJOLEARN_DTYPE_BOOL 16, one byte 0 / 1; 1 << 17) taken as given by an array that lists it (resample's frame
 * columns: a bool column's resampled rows come back bool, lane doors-data P6): core/function_call.mojo
 * FUNCTION_DTYPE_BOOL */
#define MOJOLEARN_FUNCTION_DTYPE_BOOL 131072
/* The largest rank of an array, a dst or a result field; an array that may be a vector or a matrix ([n] or [n, k])
 * answers the rank MOJOLEARN_FUNCTION_RANK_1_OR_2. ABI 11: an array of ANY rank 0 .. 8 (numpy.fft's `a`; its rank and
 * extents are read by the entry) answers MOJOLEARN_FUNCTION_RANK_ANY; one of rank 2 or 3 MOJOLEARN_FUNCTION_RANK_2_OR_3. */
#define MOJOLEARN_FUNCTION_RANK_MAX 8
#define MOJOLEARN_FUNCTION_RANK_1_OR_2 12
#define MOJOLEARN_FUNCTION_RANK_ANY 13
#define MOJOLEARN_FUNCTION_RANK_2_OR_3 14
/* An array of rank 1 .. 8 whose first axis is the rows the call binds ("[n,...]": resample's arrays, lane doors-data
 * P6) answers MOJOLEARN_FUNCTION_RANK_LEAD; its later extents are its own. */
#define MOJOLEARN_FUNCTION_RANK_LEAD 15
/* mojolearn_function_outputs writes, per visible output, its rank, its dtype and MOJOLEARN_FUNCTION_RANK_MAX extents
 * (the caller passes dst_ranks / dst_dtypes of n_outputs words and dst_shapes of n_outputs * 8 words). */
#define MOJOLEARN_FUNCTION_SIZE_WORDS 10
/* A bit of mojolearn_function_describe's *flags beside MOJOLEARN_GIL_FREE (ABI 11 amended, lane fnfix): the function
 * reads or writes PROCESS STATE, so two equal calls may answer differently by design (set_numeric_profile returns the
 * default it replaces; activity_begin / activity_end start and read the activity record). Its schema says so. */
#define MOJOLEARN_FUNCTION_PROCESS_STATE 536870912

/* ---- info ------------------------------------------------------------------------------------- */

/* MOJOLEARN_CORE_ABI_VERSION of the loaded library: compare it with the header's before any call. This first call is
 * also where the core does its once-per-process check before any device context (core/process_setup.mojo): on the AMD
 * GPU library, MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE must be set BEFORE the library is opened (the selector,
 * adapters/select/mojolearn_select.c, sets it to 1 GiB for the adapters that open the core at run time, unless the
 * caller set it); when it is still unset here the core sets it and says so on stderr. Calling it again costs one
 * process-wide slot lookup. An adapter calls it at load, before anything else. */
int64_t mojolearn_core_abi_version(void);

/* The hash of the estimator schema the library was built from (tools/ops/gen_member_schema.py writes it from the
 * canonical JSON of the files of core/schema/; MOJOLEARN_SCHEMA_HASH in mojolearn_estimators.h and "schema_hash" in
 * capi/mojolearn_api.json carry the same number). An adapter generated from other schema data compares it at
 * load and refuses with a clear text. */
int64_t mojolearn_core_schema_hash(void);

/* ABI 10: the package version this library was generated with (core/member_schema_table.mojo SCHEMA_PACKAGE_VERSION,
 * the version file of the Python package read by the generator), UTF-8 into buf with a NUL (a short buffer refused,
 * nothing written), *length its bytes (written first: buf NULL asks the length). */
int64_t mojolearn_core_version(char *buf, int64_t cap, int64_t *length);

/* The citation text of this library (2026-12-08; added under ABI 15, which is not yet released; no signature changes):
 * the paper's BibTeX entry, then a software entry carrying this library's version and the software
 * concept DOI, which covers every release. UTF-8 into buf with a NUL (a short buffer refused, nothing written), *length its bytes (written
 * first: buf NULL asks the length). Every adapter's `cite` prints this text and adds nothing. */
int64_t mojolearn_core_citation(char *buf, int64_t cap, int64_t *length);

/* The calling thread's last refusal text (UTF-8). Returns its full length in bytes (no terminator),
 * 0 when this thread has none. Copies at most cap-1 bytes into buf and terminates it with NUL when
 * buf != NULL and cap > 0 (call with buf NULL to size a buffer). */
int64_t mojolearn_core_last_error(char *buf, int64_t cap);
/* ABI 15 (lane behind-c-a for behind-c-b B8; same bump): THE CALLING THREAD'S LAST REFUSAL AS A RESULT, read with the
 * one RESULT reader (no adapter parses the text): "kind" TEXT rank 0 (the class word; "Error" when the text names
 * none), "message" TEXT rank 0 (the text before its first "\n@" field line), "text" TEXT rank 0 (the whole text), one
 * TEXT rank-0 field per "@<name>: <value>" line but "problem", and "problems" a LIST (in "@nesting") of TUPLE items
 * (name, op, why) from the "@problem: <name>\t<op>\t<why>" lines, op MOJOLEARN_DTYPE_NONE for a value. Returns 0 with
 * *result 0 when the thread holds no refusal; the thread's text is unchanged by the read. Free it with
 * mojolearn_result_free. Refusal path only. */
int64_t mojolearn_core_last_error_result(int64_t *result);

/* This library's column (ABI 7): *device MOJOLEARN_DEVICE_CPU or _GPU, *vendor MOJOLEARN_VENDOR_*, *mode
 * MOJOLEARN_MODE_IDENTICAL or _FAST (each pointer may be NULL). An adapter compares it with the library it meant
 * to load ("DEVICE AND NUMERIC MODE"). */
int64_t mojolearn_core_column(int64_t *device, int64_t *vendor, int64_t *mode);

/* 0 when this library routes `family` on `device` in numeric `mode` (MOJOLEARN_DEVICE_DEFAULT / MOJOLEARN_MODE_DEFAULT:
 * the library's own; ABI 7 added `mode`); nonzero with the reason in mojolearn_core_last_error otherwise (the same
 * words mojolearn_member_new and a fit refuse with). Makes no state. MOJOLEARN_DEVICE_CPU asked of a GPU library is
 * answered by the CPU column's library beside it ("DEVICE AND NUMERIC MODE"); *devices of
 * mojolearn_member_capabilities then includes the CPU bit for a family that library serves. */
int64_t mojolearn_member_route_check(int64_t family, int64_t device, int64_t mode);

/* ---- the member surface ----------------------------------------------------------------------- */

/* NEW: an unfitted state of `family` from its hyperparameter words params[0 .. n_params) (borrowed for
 * the call; the order is the family's, capi/README.md) on `device` (MOJOLEARN_DEVICE_DEFAULT or the library's own
 * device; ABI 7). *state receives the handle (> 0). */
int64_t mojolearn_member_new(int64_t family, const double *params, int64_t n_params, int64_t device,
                             int64_t *state);

/* FREE: release the state. A handle that is 0 is nothing to free (returns 0). */
int64_t mojolearn_member_free(int64_t family, int64_t state);

/* HELD: *held = 1 when `state` is live, or freed by its caller while another state still holds it (its free
 * deferred until the last holder goes); 0 once it is released (or it never was a state). Takes no state lock; any
 * thread. */
int64_t mojolearn_member_held(int64_t state, int64_t *held);

/* The capability mask (MOJOLEARN_CAN_* bits) of the state's kind; state 0: the family's union. ABI 7: *devices
 * (bits 1 << MOJOLEARN_DEVICE_*) and *modes (bits 1 << MOJOLEARN_MODE_*) this library serves the family on (0 and 0
 * for a family it does not route; `modes` holds FAST on an identical library too, where its identical kernels
 * answer it). Any pointer may be NULL (not all three). ABI 15 (lane old-python-core r2 F9): for a state (state != 0)
 * *mask also carries MOJOLEARN_CALL_NOTICES (bit 61, never a capability) while the state holds warnings to read with
 * mojolearn_estimator_notice: a construction's (a CausalLM / ParallelCausalLM whose numeric profile was measured
 * slower than fp32_v1 on this library's vendor: MOJOLEARN_NOTICE_CATEGORY_NUMERIC_SPEED 7, once per profile and vendor
 * per process), the construction's MOJOLEARN_NOTICED. An adapter that asks the mask once after a construction reads
 * the warnings then, and only then. */
int64_t mojolearn_member_capabilities(int64_t family, int64_t state, int64_t *mask, int64_t *devices,
                                      int64_t *modes);

/* THE FITTED DIGESTS (ABI 7; one rule in core, lane M-DIGEST 2026-12-06: core/member_digest.mojo). digest: 64
 * lowercase hex digits over the schema's served fitted attributes that decide the answers (less the training and run
 * records) in name order, then the packed settings, hashed under the class name by core/fitted_digest.mojo
 * `fitted_digest_hex`. training_digest (ABI 10): the training records (iteration counts, losses, convergence) under
 * "<class>#training". They are the core's: not the existing Python package's digest_ until its Python pass. Nothing
 * of the device or vendor is hashed: in `identical` mode the same fit gives the same digests on every column.
 * Written into buf with a NUL (cap >= 65); *length 64 (each may be NULL: buf NULL answers the length alone). A buffer
 * too short is refused, nothing written. Refused in words: a state of a FAST library (fast promises no identical
 * bits); a state made by mojolearn_member_new (no schema estimator: "<Estimator> has no digest_ through the C library
 * yet: ..."); an unfitted state, in the member's words; a fitted state whose read fails (a failed factorization). */
int64_t mojolearn_member_digest(int64_t family, int64_t state, char *buf, int64_t cap, int64_t *length);
int64_t mojolearn_member_training_digest(int64_t family, int64_t state, char *buf, int64_t cap, int64_t *length);

/* WHAT THE STATE RUNS ON (ABI 10, lane P3-F9): the column a state of this library runs on, from its route record
 * (core/member_used.mojo): *device MOJOLEARN_DEVICE_CPU / _GPU, *vendor MOJOLEARN_VENDOR_*, *mode MOJOLEARN_MODE_IDENTICAL
 * / _FAST (each pointer may be NULL, not all three). Python's numeric_mode_used() is 'identical' / 'fast' of *mode;
 * vendor_used() is 'cpu' / 'metal' / 'cuda' / 'hip' of *vendor. Needs no fit. */
int64_t mojolearn_member_used(int64_t family, int64_t state, int64_t *device, int64_t *vendor, int64_t *mode);

/* FIT: x is rows x cols of x_dtype; y is y_rows x y_cols of y_dtype (NULL / 0 rows: none, for a
 * transformer or a clusterer); weights is weights_len sample weights of weights_dtype (MOJOLEARN_DTYPE_F32 or
 * _F64, cast once by the core; NULL: none; non-NULL with 0: given empty, refused); classes is a classifier's class count (y holds int32 codes
 * 0 .. classes-1), MOJOLEARN_CLASSES_LABELS (y holds the caller's numeric labels: the core encodes them, ABI 6), 0
 * otherwise; flags (ABI 8: the caller's fields only; the core sets a fit's own flags; any other bit is refused in
 * words): 0 for FIT, or MOJOLEARN_OP_PARTIAL_FIT (partial_fit: one more batch over the state, after the same
 * admission and weights; fit_output 0; y a classifier's class codes, numeric labels refused), plus
 * MOJOLEARN_X_STEPS(t) when X is rank 3 (n x t x f, cols = t * f). fit_output 0, or the
 * operation whose output for the training rows the fit also writes into dst (dst_rows x dst_cols of dst_dtype, in
 * that dtype and layout: "DTYPES") in the same call: MOJOLEARN_OP_PREDICT (KMeans labels, LinearRegression / Ridge
 * predictions) or MOJOLEARN_OP_TRANSFORM (the scalers); a family without the form refuses it (the forests). The
 * fit method's KEYWORDS (ABI 6; a state made by mojolearn_estimator_new_named only, n_keywords 0 otherwise):
 * keywords[i] a keyword name with its value (kinds[i], numbers[i], integers[i], texts[i], tuples[i]) as in
 * mojolearn_estimator_new_named (each array may be NULL when n_keywords is 0; texts / tuples when no value needs
 * them); an unknown keyword is refused with Python's words ("<Name>.fit() got an unexpected keyword argument ..."),
 * every value at its stage. Every buffer is borrowed for the call only. A refit replaces the state's fitted words.
 * ABI 11 (decision (p)): A REFUSED REFIT (a stage, the admission or the member refusing a fit of a fitted state) leaves
 * the state's previous fit as it was, as scikit-learn's fit raising before it sets attributes; only where the existing
 * Python package clears the fit on that refusal for that estimator (the core keeps that list, beside its refusal) is
 * the state then unfitted. */
int64_t mojolearn_member_fit(int64_t family, int64_t state,
                             const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
                             const void *y, int64_t y_rows, int64_t y_cols, int64_t y_dtype,
                             const void *weights, int64_t weights_len, int64_t weights_dtype,
                             int64_t classes, int64_t flags,
                             int64_t fit_output, void *dst, int64_t dst_rows, int64_t dst_cols, int64_t dst_dtype,
                             int64_t n_keywords, const char *const *keywords, const int64_t *kinds,
                             const double *numbers, const int64_t *integers, const char *const *texts,
                             const double *const *tuples);

/* One operation over a fitted state: op is MOJOLEARN_OP_PREDICT, _PREDICT_PROBA, _DECISION, _SCORE,
 * _TRANSFORM, _INVERSE_TRANSFORM, _PREDICT_STD or _SCORE_SAMPLES (NEW, FREE, FIT, OUTPUTS, EXPORT and
 * IMPORT have their own functions and are refused here; PARTIAL_FIT is mojolearn_member_fit's flags
 * MOJOLEARN_OP_PARTIAL_FIT). x as for fit; y only for SCORE (else NULL /
 * 0; the labels themselves for a classifier fitted on numeric labels: a label the fit did not see is a miss);
 * weights (ABI 8) SCORE's sample_weight, weights_len of weights_dtype (MOJOLEARN_DTYPE_F32 or _F64, cast once; NULL:
 * none; non-NULL with 0: given empty, refused; refused for every other op);
 * dst is dst_rows x dst_cols of dst_dtype (its dtype and layout as the caller wants them: "DTYPES"; a classifier
 * fitted on numeric labels predicts the labels), written by the call (NULL / 0 for SCORE); *value receives SCORE's
 * value (value may be NULL for every other op). flags (ABI 8): bits 0-15 the method's QUERY field: its *query from
 * mojolearn_estimator_method plus 1 (predict_log_proba, kneighbors, sample, ...: the base op with a query word), 0 for
 * a method without one; plus MOJOLEARN_X_STEPS(t) when X is rank 3; any other bit is refused in words. A state whose call-stage parameters were refused after
 * its fit (the CALL stage) is refused here with that text, as Python's first predict / transform refuses it; a method
 * the C path does not serve yet (its manifest "c_pending" words) is refused here in those words. x is never written
 * (const): an in-place transform (StandardScaler(copy=False)) is the caller passing its own X buffer as dst, of the
 * same dtype, layout and shape (ABI 8). THE ONE EXCEPTION, which the caller asks for (lane doors-data P9): x_dtype
 * or-ed with MOJOLEARN_ARRAY_INOUT says X is WRITABLE (here and in mojolearn_member_call_named); a StandardScaler or
 * MinMaxScaler transform / inverse_transform whose copy is False (the call's keyword, else the constructor's) then
 * also writes its result into X when X is a dense row-major float32 host matrix of the output's shape that the core
 * read in place (any other X: a copy, as numpy's copy=False; not written). The bit is taken out of x_dtype before X
 * is read; without it X is never written by any operation. */
int64_t mojolearn_member_call(int64_t family, int64_t state, int64_t op,
                              const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
                              const void *y, int64_t y_rows, int64_t y_cols, int64_t y_dtype,
                              const void *weights, int64_t weights_len, int64_t weights_dtype,
                              void *dst, int64_t dst_rows, int64_t dst_cols, int64_t dst_dtype,
                              int64_t flags, double *value);

/* THE TWO-CALL PROTOCOL (ask, allocate, call). ASK: the output of `op` with the coming call's `flags` (its query + 1
 * and MOJOLEARN_X_STEPS(t), exactly as mojolearn_member_call / _call_named take them) for `rows` x `features` X and
 * `targets` y columns: *out_rows its rows, *out_cols its columns per row, *out_dtype its MOJOLEARN_DTYPE_* (-1: the
 * member does not say; the family's documented dtype holds; a classifier fitted on numeric labels: PREDICT's labels'
 * dtype, float64 or int64; on TEXT labels: int32, the class index). ALLOCATE out_rows x out_cols of that dtype (or
 * another the call converts to, "DTYPES"). CALL with that dst. A QUERY method is sized by its schema rule: the size of
 * the method the schema names for it (predict_log_proba and predict_joint_log_proba as predict_proba: the class count),
 * one float64 for a score query; a query whose shape names a size the inputs do not give (kneighbors' k, sample's
 * n_samples) and a method
 * without X are REFUSED in words, never answered with the base operation's width. A FIT OUTPUT (fit_transform,
 * fit_predict) is asked with op = the fit's fit_output and MOJOLEARN_SIZE_FIT_OUTPUT or-ed into flags (ABI 10,
 * decision (e)): the core answers from the constructor settings and THIS input's rows / features, whether the state
 * is fitted or not (a refit on wider X is never sized by the last fit: core/member_host_door.mojo
 * `member_host_fit_outputs_sized`), else refuses in the member's words. ABI 9 amended (lane P3-W1B: flags, rows,
 * *out_rows added). out_rows and out_dtype may be NULL; out_cols may not. */
/* ZERO WIDTH (ABI 15, lane parity-api): *out_cols MOJOLEARN_COLS_ZERO_WIDTH says the output has *out_rows rows and NO
 * column (scikit-learn's (n, 0): LinearDiscriminantAnalysis.transform of a fit whose projection has rank 0, alone or
 * through a search's best_estimator_). It is never a buffer size: allocate nothing, and call
 * mojolearn_member_call_named with n_dst 0 (mojolearn_member_output_form answers rank 2, extents (rows, 0) and
 * MOJOLEARN_CALL_FORM_RESULT): the call still checks the state and X in its own words, writes nothing, and keeps the
 * output in the RESULT field named as the method's output, of rank 2 and extents (rows, 0). A dst of cols 0 is a
 * VECTOR, so mojolearn_member_call with a dst cannot express it. An answer of *out_cols 0 is no size (the member does
 * not size this output): the call that follows refuses it in words, never as an empty result. */
#define MOJOLEARN_COLS_ZERO_WIDTH -2
int64_t mojolearn_member_outputs(int64_t family, int64_t state, int64_t op, int64_t flags, int64_t rows,
                                 int64_t features, int64_t targets, int64_t *out_rows, int64_t *out_cols,
                                 int64_t *out_dtype);
/* ABI 14 (lane core-labels-out, rows 5, 7): THE PRESENTED FORM of an output, asked as mojolearn_member_outputs is (same
 * op, flags, rows, features, targets) plus the coming y's dtype word (-1 none; with MOJOLEARN_LAYOUT_Y_MATRIX for a 2-D
 * y) for a fit-output ask. form[8]: rows, cols, dtype (a class-coded output of a fit on numeric labels: the fit's y
 * dtype; on TEXT labels: MOJOLEARN_DTYPE_TEXT), rank (1 .. 3), extent0, extent1, extent2, call form
 * (MOJOLEARN_CALL_FORM_DST: a dst of rows x cols laid out at that rank; MOJOLEARN_CALL_FORM_RESULT: no dst,
 * mojolearn_member_call_named with n_dst 0, the output in the RESULT field named as the method's output). A ZERO-WIDTH
 * output (MOJOLEARN_COLS_ZERO_WIDTH above; ABI 15, lane parity-api) is form rows, cols 0, its dtype, rank 2, extents
 * (rows, 0), MOJOLEARN_CALL_FORM_RESULT: cols 0 with the RESULT form and rank 2 is never a vector. */
#define MOJOLEARN_CALL_FORM_DST 0
#define MOJOLEARN_CALL_FORM_RESULT 1
/* ABI 15 (lane adapters-thin, row 1): THE LIST FORM. A method whose schema states "split_by_attribute" (a
 * multi-output classifier's predict_proba: MultiOutputClassifier, the forest / tree / k-NN classifiers) answers, for a
 * fit of SEVERAL outputs (the fitted counts attribute is not None), ONE ARRAY PER OUTPUT: form[7] is
 * MOJOLEARN_CALL_FORM_LIST (rows, cols: the whole answer's, for information only). Call mojolearn_member_call_named with
 * n_dst 0 and result != NULL: the RESULT holds the fields "<output>.0" .. "<output>.<t-1>" (output j's rows x k_j, k_j
 * the j-th count) and "@nesting" lists "<output>" as a LIST of t (mojolearn_result_form: FIELDS, nested). A dst call
 * (mojolearn_member_call, or _call_named with a dst count other than t) of such a fit is refused in the core's words
 * ("ValueError: <class>.<method>: this fit has t outputs, so the answer is one array per output: ..."). A fit of one
 * output answers MOJOLEARN_CALL_FORM_DST (or _RESULT) as before, and a RESULT call of it the one field "<output>"
 * (MOJOLEARN_RESULT_FORM_VALUE). Counts that do not cover the answer are refused in words. No adapter reads the
 * counts attribute or cuts an answer.
 * A DESCRIBED DST (lane core12): mojolearn_member_call's dst, and mojolearn_member_call_named's outputs 0 and 1, may be
 * a writable mojolearn_strided descriptor with MOJOLEARN_LAYOUT_STRIDED in its dtype word (dst_rows / dst_cols, or the
 * output's rank and shape words, unread): rank 0, 1 or 2, native byte order, C-contiguous or (a matrix) Fortran-
 * contiguous, written in place in its own dtype and layout after the call's usual dtype and shape checks; any other
 * strides refused in words before anything is written. (A list-form or admit method's dst block, and a function's dsts,
 * take dense dsts only.)
 * THE LIST FORM IN PLACE (lane thin2-core, the two-call protocol of a plain call): mojolearn_member_list_counts asks
 * the fit's output count *t (0: one output, or no list-form method: the plain call) and each output's columns
 * counts[j] (j < min(*t, cap); counts NULL with cap 0 asks *t only); then mojolearn_member_call_named with n_dst == t
 * (up to 64) and dst j a host array of rows x counts[j] (rank 2, or rank 1 for one column) in the method's output dtype
 * (mojolearn_member_output_form's form[2]): the core writes output j into dst j, one copy of the answer, no RESULT. A
 * dst of another shape, dtype or home is refused in words before anything is written. */
#define MOJOLEARN_CALL_FORM_LIST 2
/* ABI 15 (audit of lane fix-round2b; unreleased, so added in the same bump): THE KEYWORD-SIZED FORM. A method whose
 * answer's dtype or shape follows a keyword of the call (the spherical transforms: pairs=True answers float32 (re, im)
 * pairs with a last axis of 2 where the default answers complex64), which a sizing call cannot see (it takes no
 * keywords): form[7] is MOJOLEARN_CALL_FORM_KEYWORDS and the other words are THE ANSWER OF A CALL WITHOUT KEYWORDS
 * (mojolearn_member_output_form_x lays it out in X's terms: X's leading axes, then one field's extents). A call
 * without keywords allocates that dst and passes it, as for MOJOLEARN_CALL_FORM_DST (the core writes straight into
 * it); a call WITH keywords passes no dst (mojolearn_member_call_named, n_dst 0, result != NULL) and reads the answer
 * from the RESULT, sized and shaped by the core with the keywords. An adapter that treats the value as
 * MOJOLEARN_CALL_FORM_DST serves every call without keywords; a keyworded call given such a dst is refused in the
 * core's words when the keywords change the answer. */
#define MOJOLEARN_CALL_FORM_KEYWORDS 3
/* lane thin3-core (rows 23, 29): `features` = MOJOLEARN_FEATURES_VECTOR asks the form for a RANK-1 X of `rows` values;
 * the core reads the method's form of it (one row (1, rows) or one column (rows, 1)) and refuses it for a method that
 * states none, so an adapter sends a vector as it holds it with no sizing word of its own. */
#define MOJOLEARN_FEATURES_VECTOR -1
int64_t mojolearn_member_output_form(int64_t family, int64_t state, int64_t op, int64_t flags, int64_t rows,
                                     int64_t features, int64_t targets, int64_t y_dtype, int64_t *form);
/* ABI 15 (lane thin4-core, D1 a; unreleased, so added in the same bump): THE FORM GIVEN X'S DESCRIPTOR. `x` is the
 * mojolearn_strided descriptor (MOJOLEARN_LAYOUT_STRIDED in x_dtype) of the X the coming call passes, of ANY rank 0 ..
 * 8, as the caller holds it. The core sizes the output as that call takes X: a method stating "x_vector_row" takes a
 * vector as one row, "x_vector_column" a vector (or a number) as one column, "x_lead_rows" an X (..., d) as its
 * (prod(leading), d) rows, "x_any_rank" X's values as one column; a rank-3 X of a steps method its (n, t * f) with its t.
 * form[MOJOLEARN_X_FORM_WORDS]: words 0 .. 7 as mojolearn_member_output_form (rows x cols the member writes, the
 * dtype, the call form), word 8 the ANSWER'S RANK in X's terms (0 .. 8) and words 9 .. 16 its extents: a single value
 * of a vector X is rank 0 (a scalar), a column method's vector X answers rank 1, an x_lead_rows / x_any_rank answer of
 * X's size takes X's shape; otherwise word 3 and its extents. Allocate the dst at words 8 .. 16 (the same C-order bytes
 * as rows x cols) and call with the same X: no adapter reshapes X or an answer. A method stating no form refuses an X
 * of rank other than 2 (3 for a steps method) in words. mojolearn_member_output_form is unchanged: a caller that sends
 * no descriptor pays nothing new. */
#define MOJOLEARN_X_FORM_WORDS 17
int64_t mojolearn_member_output_form_x(int64_t family, int64_t state, int64_t op, int64_t flags, const void *x,
                                       int64_t x_dtype, int64_t targets, int64_t y_dtype, int64_t *form);
/* ABI 15 (lane caps2-core, same bump): THE y DTYPE WORD OF A TABLE y. A fit-output form (MOJOLEARN_SIZE_FIT_OUTPUT)
 * reads the coming y's dtype word for the labels' dtype; a y given as a table of Arrow number columns
 * (MOJOLEARN_X_TABLE in y_dtype) holds no dtype in its word. Ask this first with the same y and y_dtype: *word is the
 * y dtype word the fit will keep (the columns' own label dtype where a classifier keeps it, bool / int8 / int16 /
 * uint8 .. uint64 / float16, else float64, float32 or int64 as the core writes the table; MOJOLEARN_LAYOUT_Y_MATRIX
 * for several columns), read from the table's piece words and Arrow formats only. Any other y_dtype is answered as
 * given. The two form entries refuse a fit-output ask whose y_dtype still carries MOJOLEARN_X_TABLE. */
int64_t mojolearn_member_y_word(const void *y, int64_t y_dtype, int64_t *word);
/* ABI 15 (lane behind-c-a, E2; unreleased, so added in the same bump): THE FORM OF THE COMING CALL, ASKED WITH THE
 * CALL'S OWN ARGUMENTS. op, flags, x, rows, cols, x_dtype, y, y_rows, y_cols and y_dtype exactly as the coming
 * mojolearn_member_call_named passes them (x a strided, table, sparse or text descriptor or a dense array; flags with its
 * query field; MOJOLEARN_CALL_NOTICES and MOJOLEARN_CALL_CHECK_DST ignored), and n_keywords, the keyword count that call
 * passes. form[MOJOLEARN_X_FORM_WORDS] as mojolearn_member_output_form_x (words 0 .. 7 mojolearn_member_output_form's,
 * word 8 the answer's rank in X's terms, 9 .. 16 its extents; for an X that is no strided descriptor, word 3 and its
 * three extents). The core makes the call's sizing ask itself: op MOJOLEARN_OP_FIT with a query field q (a fit output)
 * is q's fit-output ask (MOJOLEARN_SIZE_FIT_OUTPUT), a FIT without one and a PARTIAL_FIT answer nothing to size and are
 * refused in words; a strided X is read as the call reads it; a TABLE y's word is the one its fit keeps (the
 * mojolearn_member_y_word rule: no second call), a strided y's element word beside MOJOLEARN_LAYOUT_STRIDED,
 * MOJOLEARN_LAYOUT_Y_MATRIX as y_dtype carries it, y's columns the targets; X NULL with y given is sized by y's rows;
 * MOJOLEARN_CALL_FORM_KEYWORDS asked with n_keywords > 0 answers MOJOLEARN_CALL_FORM_RESULT. Then: allocate the dst at
 * words 8 .. 16 in dtype form[2] and call (MOJOLEARN_CALL_FORM_DST), or call with n_dst 0 and result
 * (MOJOLEARN_CALL_FORM_RESULT), or ask mojolearn_member_list_counts (MOJOLEARN_CALL_FORM_LIST). One call (it replaces
 * mojolearn_member_output_form / _output_form_x and, for a table y, mojolearn_member_y_word, which stay for C callers).
 * Lane core-forms (B2, same bump): a FIT without a fit output whose schema states Python's RESULT OBJECT (STL.fit's
 * DecomposeResult; the manifest's "result_object") answers MOJOLEARN_CALL_FORM_RESULT (every other word 0): call
 * mojolearn_member_call_named with a result; its RESULT holds one field per result_object attribute (by its Python
 * name, each as mojolearn_estimator_present writes it) and "@result_class" (TEXT rank 0, the Python class). Any other
 * FIT without a fit output is refused as before. */
int64_t mojolearn_member_call_form(int64_t family, int64_t state, int64_t op, int64_t flags, const void *x,
                                   int64_t rows, int64_t cols, int64_t x_dtype, const void *y, int64_t y_rows,
                                   int64_t y_cols, int64_t y_dtype, int64_t n_keywords, int64_t *form);
/* ABI 15 (lane core-asks, item 1; unreleased, so added in the same bump): THE FORM OF THE COMING CALL, ASKED WITH ITS
 * KEYWORDS. As mojolearn_member_call_form, with the coming mojolearn_member_call_named's named values (n_keywords,
 * keywords, kinds, numbers, integers, tuples exactly as that call passes them; texts and handles are not read) in place
 * of its keyword count. An input given as its COLUMNS (the named values "X.0" .. "X.<k-1>" / "y.0" .. "y.<k-1>", each
 * one vector as the language holds it: NonlinearMixedEffects.predict(ID=..., TIME=...)) is sized as the call stacks
 * it: X rows x k float64 (a column's rows: a described column's extent 0, a dense one's integers[i] over numbers[i]),
 * y a float64 matrix of its k columns (MOJOLEARN_LAYOUT_Y_MATRIX for a fit); x / y are then NULL. The KEYWORDS rule
 * counts the call's own keywords, including its n_arrays array entries (not the columns, not the reserved "feature_names_in" / "feature_names_by_name"). A
 * call given no column is answered exactly as mojolearn_member_call_form. One call; no element is read. */
int64_t mojolearn_member_call_form_named(int64_t family, int64_t state, int64_t op, int64_t flags, const void *x,
                                         int64_t rows, int64_t cols, int64_t x_dtype, const void *y, int64_t y_rows,
                                         int64_t y_cols, int64_t y_dtype, int64_t n_keywords,
                                         const char *const *keywords, const int64_t *kinds, const double *numbers,
                                         const int64_t *integers, const double *const *tuples, int64_t n_arrays, int64_t *form);
int64_t mojolearn_member_list_counts(int64_t family, int64_t state, int64_t op, int64_t flags, int64_t *counts,
                                     int64_t cap, int64_t *t);

/* A fitted block (MOJOLEARN_BLOCK_*, e.g. KMeans centers MOJOLEARN_BLOCK_FAMILY, linear coefficients
 * MOJOLEARN_BLOCK_COEF): *rows, *cols, *dtype receive its shape; with dst != NULL the block is COPIED
 * into dst, which must hold dst_bytes >= rows * cols * element size (else refused, nothing written).
 * Call with dst NULL to size, then again to copy. flags 0 (block is a name) or MOJOLEARN_BLOCK_BY_INDEX
 * (block is an index 0 .. count-1). *name receives the block's name (with BY_INDEX: the name to import it
 * under), *count the state's block count (each may be NULL). SAVE = for i in 0 .. count-1: export by index.
 * THE FITTED SHAPE (lane SFIX-CORE, ABI 10 amended): a state made by name whose family keeps the shape its last fit
 * saw (no reading of its own: naive Bayes, trees, neighbors, GP, SGD, ...) answers it as index 0 of that walk, block
 * MOJOLEARN_BLOCK_FITTED_SHAPE, int64 1 x 3 (features, outputs, classes); its member's blocks follow. A RESTORE that
 * imports every exported (name, block) gives it back, so the restored state answers n_features_in_, its shape and
 * mojolearn_member_labels_restore as the saved one did. A walk needs no change for it. */
int64_t mojolearn_member_export(int64_t family, int64_t state, int64_t block, int64_t flags,
                                void *dst, int64_t dst_bytes,
                                int64_t *rows, int64_t *cols, int64_t *dtype, int64_t *name, int64_t *count);

/* IMPORT one block (by NAME) into a state made by mojolearn_member_new with the same words: src is rows x
 * cols of dtype, COPIED in (borrowed for the call). flags MOJOLEARN_IMPORT_DONE on the last block: the
 * state is checked complete and becomes fitted; classes then is a classifier's class count (else 0).
 * RESTORE = new, then import every exported (name, block), the last with MOJOLEARN_IMPORT_DONE. An import
 * forgets the numeric labels the core kept for the state (ABI 6): the blocks hold class codes only. */
int64_t mojolearn_member_import(int64_t family, int64_t state, int64_t block, int64_t flags,
                                const void *src, int64_t rows, int64_t cols, int64_t dtype, int64_t classes);

/* A classifier fitted on labels (MOJOLEARN_CLASSES_LABELS) keeps its classes in the core, not in its
 * exported blocks. SAVE such a state by also reading its "classes_" (mojolearn_estimator_attribute, dst_dtype -1:
 * float64 or int64 words, or TEXT bytes, and that dtype); RESTORE it by importing the blocks, then handing them back
 * here: labels is count words of dtype (MOJOLEARN_DTYPE_F64 or _I64), or (ABI 9) count NUL-ended UTF-8 values packed
 * in one buffer (MOJOLEARN_DTYPE_TEXT), strictly increasing (code-point order for TEXT), count the state's class count.
 * The restored state then predicts, scores and serves classes_ as the saved one did. ABI 6 (lane AUDIT-ADMIT). */
int64_t mojolearn_member_labels_restore(int64_t family, int64_t state, const void *labels, int64_t count,
                                        int64_t dtype);

/* MODEL FILES (ABI 10; lane P3-S1, as revised by audit-p3-s1): ONE FORMAT, ONE READER, ONE WRITER for every language.
 * A model file is the BYTES the Python package's `save` writes (a ZIP of .npy members per format tag
 * "mojolearn-kmeans-1", ...); the file and its path are the caller's language's, the content and every check the
 * core's. A file saved by the Python package loads here and predicts what the saved model predicts; a file saved here
 * loads in the Python package.
 * mojolearn_model_save: the bytes of a fitted state made by mojolearn_estimator_new_named (or loaded). buf NULL asks
 * *length AND KEEPS THE BUILT FILE ON THE STATE until the copy call (or the state's next fit, import, labels restore,
 * set_params or free): call again with a buffer of that length, which takes the kept bytes (the file is built once
 * per pair); a short buffer is refused, nothing written, the bytes kept for the retry. The Python save's refusals in
 * its words (an unfitted state: "RuntimeError: this estimator is not fitted yet", ...). A state of
 * mojolearn_member_new is refused (no class). The pair is one operation of the state (THREADS).
 * mojolearn_model_load: a fitted state from the bytes of any format this library serves, made by name on `device`
 * (MOJOLEARN_DEVICE_*, as mojolearn_member_new) with the file's hyperparameters; *family / *state as
 * mojolearn_estimator_new_named answers them. The reader's refusals in its words ("mojolearn: the model bytes ..."
 * where Python names the path). A format whose estimator this library does not serve yet is refused in words naming
 * the lane that owes it. A loaded state answers an attribute its file does not hold as Python's loaded model does
 * (AttributeError). THE ONE WAY a saved model reaches the core from C (decision (k)): a forest file Python's
 * HostForest reads loads here as its RandomForest* / ExtraTrees* state on the CPU library.
 * mojolearn_model_format: the format tag, without loading. A meta-estimator (Voting*, Stacking*, OneVsRest,
 * CalibratedClassifierCV, MultiOutput*, Bagging*, AdaBoost*, GridSearchCV, RandomizedSearchCV, RFE, IterativeImputer)
 * saves the format "mojolearn-meta-1" (lane META-SAVE, core/member_meta_archive.mojo): a recursive archive of its
 * settings, its nested estimators' settings and every nested fitted state; it loads through mojolearn_model_load like
 * any other file (the C library's own format: the Python package's save does not write it). */
int64_t mojolearn_model_save(int64_t family, int64_t state, void *buf, int64_t cap, int64_t *length);
int64_t mojolearn_model_load(const void *bytes, int64_t length, int64_t device, int64_t *family, int64_t *state);
int64_t mojolearn_model_format(const void *bytes, int64_t length, char *buf, int64_t cap, int64_t *len);
/* ABI 14 (lane core-state, rows 15, 21): THE STATE BLOB (core/member_meta_archive.mojo "mojolearn-state1"): the bytes of
 * any state made by name, fitted or not (pickle, copy, every language's saved state), with its fit's y rank / dtype and
 * kept feature names, by the two-call protocol of mojolearn_model_save (buf NULL sizes and keeps; a short buffer
 * refused). mojolearn_state_load: a state from a blob (borrowed), made on device (MOJOLEARN_DEVICE_DEFAULT: the saved
 * state's own device setting); expected the class restored into (NULL or "": any). Refused in words: another class,
 * another library build. mojolearn_model_load_as: mojolearn_model_load refusing a file of another class than expected
 * (NULL or "": mojolearn_model_load). */
int64_t mojolearn_state_save(int64_t family, int64_t state, void *buf, int64_t cap, int64_t *length);
int64_t mojolearn_state_load(const void *bytes, int64_t length, int64_t device, const char *expected, int64_t *family,
                             int64_t *state);
/* ABI 15 (lane core-forms, R15; same bump): THE CLASS A STATE BLOB HOLDS, read from the blob itself (its header), by the
 * text buffer protocol (*length first; buf NULL asks it; a short buffer refused, nothing written); nothing is made.
 * The blob carries its class: a saved state is the blob alone, restored with mojolearn_state_load(expected NULL) into
 * the class it holds (mojolearn_estimator_class answers it after the load). No adapter frames a class name before the
 * blob. Bytes that are no blob are refused in mojolearn_state_load's words. Any thread. */
int64_t mojolearn_state_class(const void *bytes, int64_t length, char *buf, int64_t cap, int64_t *length_out);
int64_t mojolearn_model_load_as(const void *bytes, int64_t length, int64_t device, const char *expected,
                                int64_t *family, int64_t *state);
/* ABI 14 (lane core-admission, row 22): `device` as text: device NULL is None (MOJOLEARN_DEVICE_DEFAULT); is_text 1: its
 * UTF-8 text ('gpu', 'cpu'); is_text 0: the language's repr of a value that is not a text (always refused). Refused in
 * the constructor's words ("device must be None, 'gpu' or 'cpu', got ..."). Any time, any thread. */
int64_t mojolearn_device_word(const char *device, int64_t is_text, int64_t *word);

/* The hyperparameter words of the Python class's constructor defaults for (family, kind): SCALER 0
 * StandardScaler / 1 MinMaxScaler; KMEANS 0; LINEAR 0 LinearRegression / 1 Ridge; FOREST 0 classifier /
 * 1 regressor. *n receives the word count; with dst != NULL and cap >= *n they are copied to dst (else
 * refused when dst != NULL). Edit a copy and pass it to mojolearn_member_new. random_state=None of the
 * forests is seed 0, the Python adapter's own reading of None; KMeans takes no None (default 0). */
int64_t mojolearn_member_defaults(int64_t family, int64_t kind, double *dst, int64_t cap, int64_t *n);

/* A fitted state's shape: *features (n_features_in_), *outputs (columns of predict / transform: targets,
 * transformed width, 1 for labels), *classes (a classifier's class count, else 0). Refused for an unfitted
 * state, in the member's words. */
int64_t mojolearn_member_shape(int64_t family, int64_t state, int64_t *features, int64_t *outputs,
                               int64_t *classes);

/* ---- estimators by name (the core schema; ABI 3) ---------------------------------------------- */
/* Every public estimator the schema describes (capi/mojolearn_estimators.h lists them with their
 * parameters, methods and attributes) is made from NAMED parameters with the Python surface's defaults and
 * the Python door's refusal texts, checked in the door's order (core/member_schema.mojo). The state it
 * makes is an ordinary member state: fit / call / export / free it with *family. */

/* The number of estimators the library describes. */
int64_t mojolearn_estimator_count(void);

/* The name of estimator `index` (0 .. count-1) into buf (NUL-terminated, at most cap-1 bytes); *length its
 * full length in bytes. */
int64_t mojolearn_estimator_name(int64_t index, char *buf, int64_t cap, int64_t *length);

/* The member family, kind word and parameter count of the estimator `name` (its Python class name). */
int64_t mojolearn_estimator_describe(const char *name, int64_t *family, int64_t *kind, int64_t *n_params);

/* Parameter `index` of `name` (in the door's check order): its name into name_buf, its reading
 * (*reads: 0 ignored, 1 truthy, 2 number, 3 enum, 4 numeric mode, 5 device, 6 refused unless default,
 * 7 max_leaves, 8 max_features, 9 a tuple of numbers; ABI 8: 10 a list of numbers, 11 a list of whole numbers,
 * 12 an array, 13 a dict, 14 a union of forms, 15 a core hook), its default as a value (a NUMBERS default reads as its kind
 * only: the manifest capi/mojolearn_api.json carries its elements) (*default_kind MOJOLEARN_VALUE_*, *default_number,
 * the text into text_buf). Either buffer may be NULL; a buffer too short for its whole text (and NUL) is refused
 * and nothing is written (ABI 5). */
int64_t mojolearn_estimator_param(const char *name, int64_t index, char *name_buf, int64_t name_cap,
                                  int64_t *reads, int64_t *default_kind, double *default_number,
                                  char *text_buf, int64_t text_cap);

/* STAGES: each parameter's checks run where the Python surface raises them (capi/mojolearn_estimators.h
 * lists the stage per parameter): construct here; fit, fit_x (after X's shape; ABI 8), fit_xy (after X and y) and
 * fit_data (after the weights) in mojolearn_member_fit of this state; call (ABI 8) once after a successful fit, its
 * refusal raised by the state's next mojolearn_member_call; unfitted_call (ABI 11, MOJOLEARN_STAGE_UNFITTED_CALL)
 * checked here, its refusal raised by a call of the state before its first fit (a fit replaces it). */
/* NEW from named parameters: keys[i] is a parameter name, its value (kinds[i], numbers[i], integers[i], texts[i],
 * tuples[i]); an INT value is integers[i], EXACT (an int64: a random_state above 2**53 keeps every bit), when
 * integers is not NULL, else numbers[i] (exact up to 2**53); a FLOAT or BOOL is numbers[i]; a NUMBERS value is the
 * integers[i] doubles at tuples[i] (integers is then required); texts may be NULL when no value is TEXT, tuples
 * when none is NUMBERS; every array is borrowed for the call. A parameter not given takes its default. A whole number a member
 * reads as a float64 word (KMeans n_clusters, ...) is refused at its stage beyond 2**53 in magnitude, never
 * rounded. Refusals HERE: an unknown or repeated name (Python's TypeError words), then each construct-stage
 * check in the door's order; the fit stages refuse at mojolearn_member_fit (ABI 4). *family receives the member family, *state the new state (as mojolearn_member_new). */
int64_t mojolearn_estimator_new_named(const char *name, int64_t n, const char *const *keys,
                                      const int64_t *kinds, const double *numbers, const int64_t *integers,
                                      const char *const *texts, const double *const *tuples, int64_t *family,
                                      int64_t *state);

/* ---- methods and attributes by name (core/member_schema_run.mojo; ABI 5) ----------------------- */
/* Everything an adapter needs to know about a method or a fitted attribute is the core's: a dynamic language
 * enumerates them at load time; no adapter stores where an attribute lives. */

/* Method `method` of `estimator` (by name; or, with method NULL, method `index` in 0 .. *count-1; index -1 with
 * count != NULL answers the count alone): its name into name_buf, *count the estimator's method count, *op its
 * MOJOLEARN_OP_* (FIT for fit, fit_predict, fit_transform: call mojolearn_member_fit; else mojolearn_member_call),
 * *fit_output the operation a fit also writes for the training rows (0 none), *inputs a MOJOLEARN_INPUT_* mask,
 * *output a MOJOLEARN_OUTPUT_*, *output_dtype its MOJOLEARN_DTYPE_* (-1 for OUTPUT_SELF), *role a MOJOLEARN_ROLE_*,
 * *query (ABI 8) -1, or the query word the call passes as mojolearn_member_call's flags = *query + 1.
 * Every output pointer may be NULL. An unknown method is refused with Python's AttributeError words; a name_buf
 * too short for the whole name (and NUL) is refused and nothing is written. */
int64_t mojolearn_estimator_method(const char *estimator, const char *method, int64_t index, char *name_buf,
                                   int64_t name_cap, int64_t *count, int64_t *op, int64_t *fit_output,
                                   int64_t *inputs, int64_t *output, int64_t *output_dtype, int64_t *role,
                                   int64_t *query);

/* Fitted attribute `attribute` of `estimator` (by name; or by index as above): its name, *count the estimator's
 * attribute count, *rank (0 a scalar, 1 a vector, 2 a matrix) and *dtype (MOJOLEARN_DTYPE_*; -1: the dtype of the
 * fit's labels, "classes_", which mojolearn_estimator_attribute answers per state); a name_buf too
 * short for the whole name is refused, nothing written. ABI 10: *rank -2 for an attribute whose rank a setting decides
 * (ask the state: mojolearn_estimator_attribute_shape). */
int64_t mojolearn_estimator_attribute_info(const char *estimator, const char *attribute, int64_t index,
                                           char *name_buf, int64_t name_cap, int64_t *count, int64_t *rank,
                                           int64_t *dtype);

/* READ fitted attribute `attribute` (e.g. "cluster_centers_", "coef_", "n_features_in_", "classes_") of a fitted
 * `state` of `estimator` (its family's state; of that estimator's own kind, else refused): *rows, *cols, *dtype
 * receive its shape and stored dtype (a scalar is 1 x 1; a vector 1 x n); with dst != NULL it is COPIED into dst:
 * dst_dtype -1 as stored, dense row-major, dst_bytes >= rows * cols * element size; else in the dtype dst_dtype
 * names (MOJOLEARN_DTYPE_F32 / _F64 / _I32 / _I64, or-ed with MOJOLEARN_LAYOUT_COLUMN_MAJOR for a column-major
 * matrix; ABI 6), dst_bytes >= rows * cols of that dtype (else refused, nothing written). Call with dst NULL to
 * size, then again to copy (as mojolearn_member_export). An unfitted state is refused in the member's words.
 * SIZING BY DTYPE (lane P3-W1B, core/member_schema_run.mojo): a TEXT attribute (*dtype MOJOLEARN_DTYPE_TEXT) is
 * rows 1 x cols = its BYTE COUNT (every value's UTF-8 bytes and its NUL): dst_bytes >= cols, copied as stored only
 * (dst_dtype -1 or MOJOLEARN_DTYPE_TEXT; another is refused in words). A FLAG attribute (a Python bool or a bool
 * array, stored one byte 0 or 1 per element) answers *dtype MOJOLEARN_DTYPE_BOOL (Wave 2 below) and is copied as stored
 * only (dst_dtype -1, one byte an element; a converted dtype is refused in the converter's words): the adapter reads
 * each byte as its language's boolean (nonzero = true), a change of type, not a computation. *dtype
 * MOJOLEARN_DTYPE_U8 is NUMBERS, never a flag (an item of a list of byte strings: its bytes, read as the language's
 * uint8 / byte vector). A held scalar (n_features_in_, ...) is 1 x 1 of
 * int64. ABI 11 (audit-p3-n-rand N-1): an attribute whose value is Python's None (a copula's always-None theta_, ...)
 * answers *rows 0, *cols 0, *dtype MOJOLEARN_DTYPE_NONE, fitted or not, and copies nothing (dst may be NULL): the
 * adapter answers its language's null (None, NULL, nothing, nil, std::nullopt).
 * ABI 15 (lane core-forms, B6; same bump): MOJOLEARN_LAYOUT_COLUMN_MAJOR at ANY RANK: an attribute of rank above 2
 * (mojolearn_estimator_attribute_shape_n's rank: a GaussianMixture's covariances_, a Conv2d weight_) read with the flag
 * is written in the column-major order of ITS extents (the first axis fastest), once, by the core (no adapter reorders
 * after the copy); a rank-2 read as before.
 * Wave 2 (one rule for flag attributes; signature unchanged): a BYTE attribute answers *dtype MOJOLEARN_DTYPE_BOOL
 * (16), the kind mojolearn_estimator_attribute_form / _present answer for it, here, in mojolearn_estimator_attribute_item
 * / _item_shaped and in mojolearn_estimator_attribute_info; the bytes are the same one byte 0 / 1 an element. A list of
 * byte strings (LMTokenizer tokens) stays MOJOLEARN_DTYPE_U8. */
int64_t mojolearn_estimator_attribute(const char *estimator, int64_t state, const char *attribute, void *dst,
                                      int64_t dst_bytes, int64_t dst_dtype, int64_t *rows, int64_t *cols,
                                      int64_t *dtype);

/* ---- ABI 9: nested estimators, method keywords, several outputs, lists, parameters, notices ---- */

/* As mojolearn_estimator_new_named, with `handles` for MOJOLEARN_VALUE_ESTIMATOR / _ESTIMATOR_LIST values (handles[i]
 * points at the n handles of an ESTIMATOR_LIST value, NULL for every other value; `handles` itself may be NULL when
 * no value is a list). A meta-estimator (VotingClassifier, a search, ...) is made here from its nested estimators'
 * handles: their values are checked by the meta-estimator's parameters (role, capabilities, fitted or not) in the
 * Python class's words, then cloned. */
int64_t mojolearn_estimator_new_with_handles(const char *name, int64_t n, const char *const *keys,
                                             const int64_t *kinds, const double *numbers, const int64_t *integers,
                                             const char *const *texts, const double *const *tuples,
                                             const int64_t *const *handles, int64_t *family, int64_t *state);
/* ABI 14 (lane core-state, row 28): THE ONE-CALL CONSTRUCTION. As mojolearn_estimator_new_with_handles, then in the SAME
 * call the construction's ARRAY BLOCK (the block of mojolearn_member_call_named: n_arrays, array_keys, arrays, ranks,
 * shapes, array_dtypes) handed to every method the schema delivers it to (core member_construct_steps: CausalLM's
 * weights -> load_state_dict, an optimizer's params -> bind_params, a dict param's method), then, for a class that fits
 * on its data (core member_construct_fit: WaveletPacket(data), BatchFeed(batches)), that fit on x (rows x cols of
 * x_dtype; x NULL with the fit's arrays in the block). Any refusal frees the state and nothing is answered (*state 0). */
int64_t mojolearn_estimator_new_with_block(const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
    const double *numbers, const int64_t *integers, const char *const *texts, const double *const *tuples,
    const int64_t *const *handles, int64_t n_arrays, const char *const *array_keys, const void *const *arrays,
    const int64_t *ranks, const int64_t *const *shapes, const int64_t *array_dtypes, const void *x, int64_t rows,
    int64_t cols, int64_t x_dtype, int64_t *family, int64_t *state);
/* ABI 14 (lane core-params, row 33): a state made from another framework's model description (core/member_parsnip.mojo):
 * framework "parsnip" (tidymodels: model "logistic_reg", mode "classification", parsnip's main arguments by parsnip's
 * names and set_engine()'s by the estimator's). The estimator chosen and the arguments converted by the core.
 * *family, *state as mojolearn_estimator_new_named's. */
int64_t mojolearn_estimator_new_framework(const char *framework, const char *model, const char *mode, int64_t n,
                                          const char *const *keys, const int64_t *kinds, const double *numbers,
                                          const int64_t *integers, const char *const *texts,
                                          const double *const *tuples, const int64_t *const *handles,
                                          int64_t *family, int64_t *state);
/* ABI 14 (lane core-params, row 26): the method a call of `method` (its index in the estimator's methods) with these
 * keywords runs (core/member_call_forms.mojo member_call_flag_choice): a flag keyword set (GaussianProcessRegressor
 * .predict's return_std, RFE.get_support's indices) selects another method, answered in *chosen; none set: `method`.
 * Two flags set, or a flag whose method this library does not serve, refused in words. */
int64_t mojolearn_estimator_method_for(int64_t state, int64_t method, int64_t n, const char *const *keys,
                                       const int64_t *kinds, const double *numbers, const int64_t *integers,
                                       const char *const *texts, const double *const *tuples,
                                       const int64_t *const *handles, int64_t *chosen);

/* One operation over a fitted state with the method's KEYWORDS and SEVERAL OUTPUTS (the form of kneighbors,
 * predict(return_std=True), sample, a forecaster's predict(h)). op, x, y, weights, flags and value as
 * mojolearn_member_call (NEW, FREE, OUTPUTS, EXPORT and IMPORT are refused here; PARTIAL_FIT is one step with its
 * keywords, ESTIMATOR / TREE / BYTES values through handles, with no query, no dst and no array block). ABI 10: op
 * MOJOLEARN_OP_FIT runs a FIT METHOD WHOSE OUTPUTS ARE A RESULT (RandomTreesEmbedding's fit_transform: its width is
 * known only after the fit): the flags' query field is the method's *fit_output (mojolearn_estimator_method), no dst,
 * result may NOT be NULL; a plain fit (query 0), with or without KEYWORDS (ESTIMATOR values through handles) or its
 * keyword arrays (n_arrays > 0), is taken here with result NULL (lane behind-c-a, E1: ONE CALL ENTRY: every fit, partial
 * step and call an adapter makes is this call; mojolearn_member_fit and mojolearn_member_call stay for C callers). A
 * fit's TEXT y is its labels (y_rows x 1; n x c TEXT columns only for a y taken as given), a whole fit and a fit output
 * written into its dsts answer MOJOLEARN_NOTICED as mojolearn_member_fit does, and MOJOLEARN_CALL_CHECK_DST is taken as
 * mojolearn_member_call takes it. ANY fit_output (fit_transform, fit_predict) asked here with n_dst 0
 * and result not NULL is sized, allocated and kept by the core as the RESULT field named as the method's output (ABI
 * 11's rule for a fit); mojolearn_member_output_form answers a fit output whose width only its fit decides
 * (OneHotEncoder's categories, a binarizer's classes; a forecaster's forecast(y, h), sized by h and the fitted series)
 * as MOJOLEARN_CALL_FORM_RESULT, rank 0, cols 0, dtype -1; the core fits ONCE (the fit holds its own output, or its
 * operation runs on the fitted state): ask it
 * this way. A TEXT y (MOJOLEARN_DTYPE_TEXT, y_rows x 1) is
 * SCORE's or TRANSFORM's (a label transformer, a splitter). The keywords:
 * n_keywords values (kinds, numbers, integers, texts, tuples, handles as mojolearn_estimator_new_with_handles) named by
 * keywords[i], or, with keywords NULL, the method's parameters in their documented order (the first n_keywords of
 * them, the rest at their defaults). A method without X (sample, log_marginal_likelihood) takes x NULL. The array
 * block (n_arrays, array_keys, arrays, ranks, shapes, array_dtypes) is read by the neural surface's methods: n_arrays
 * must be 0 for every other method. The outputs: n_dst 0, 1 or 2 buffers (dsts[0] the method's first output,
 * dsts[1] its second, as mojolearn_estimator_method_output describes them), each of dst_ranks[k] 0, 1 or 2 with
 * dst_shapes[k] its extents and dst_dtypes[k] its dtype and layout ("DTYPES"). A method whose outputs are known only
 * after the call (radius_neighbors) keeps them in a RESULT: *result receives its handle (0 when the method keeps
 * none; read it with mojolearn_result_get, free it with mojolearn_result_free).
 * ABI 11 (decision (m); audit-a3-rust SHARED NEED 4): with n_dst 0 and result NOT NULL, a method of ROWS outputs (one
 * or several, sized by a keyword such as kneighbors' n_neighbors or sample's n_samples, or without X such as a
 * forecaster's predict(h), PLS transform with y, get_covariance) keeps EVERY output in the RESULT under its
 * mojolearn_estimator_method_output name, sized and allocated by the core during the call (as mojolearn_function_call
 * keeps an output whose dst is NULL): no adapter sizes them. A SCORE whose method answers in a RESULT (a splitter's
 * get_n_splits) may pass value NULL. get_feature_names_out is op MOJOLEARN_OP_NAMES, n_dst 0, result NOT NULL.
 * ABI 14 (the move lanes): the core shapes the call first, so no adapter does: a method's "settings" param (SCVI
 * .set_state's init_params) is set on the state before the call; a block keyword's flag / count params are derived from
 * the NAMED array block; a TREE of torch's param groups becomes ParamGroup states (freed after the call); keyword "Y"
 * (an input alias) is y when y is not given; a call of a method with a `<name>_tensor` sibling, given no X and a
 * keyword only the sibling takes, runs the sibling; the reserved TEXTS keyword "feature_names_in" (the caller's column
 * names, the old Python package's convention: kept whole, a later call's names must equal them in order, else
 * Python's ValueError; the two UserWarnings through MOJOLEARN_CALL_NOTICES) or "feature_names_by_name" (R's: kept when
 * distinct, a later call's X matched BY NAME and reordered, R's words; lane wire6) is kept by a fit with its
 * convention, saved in the state blob; a FIT's given y is routed as
 * MOJOLEARN_CLASSES_GIVEN; a fit output of class codes on TEXT labels (fit_predict) with n_dst 0 and result answers the
 * labels themselves; x / y / weights may be strided descriptors (MOJOLEARN_LAYOUT_STRIDED).
 * A RAGGED method (its X a list of items: texts / byte strings, id sequences) takes its items as the array block, one
 * entry named "X" per item (the core joins them; y their lengths is the core's). An EMPTY item list is sent as no X
 * and n_arrays 0: the core takes it as the X of zero items (lane thin5-core) and the method answers or refuses zero
 * items in its own words. */
int64_t mojolearn_member_call_named(int64_t family, int64_t state, int64_t op,
                                    const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
                                    const void *y, int64_t y_rows, int64_t y_cols, int64_t y_dtype,
                                    const void *weights, int64_t weights_len, int64_t weights_dtype,
                                    int64_t n_keywords, const char *const *keywords, const int64_t *kinds,
                                    const double *numbers, const int64_t *integers, const char *const *texts,
                                    const double *const *tuples, const int64_t *const *handles,
                                    int64_t n_arrays, const char *const *array_keys, const void *const *arrays,
                                    const int64_t *ranks, const int64_t *const *shapes, const int64_t *array_dtypes,
                                    int64_t n_dst, void *const *dsts, const int64_t *dst_ranks,
                                    const int64_t *const *dst_shapes, const int64_t *dst_dtypes,
                                    int64_t flags, double *value, int64_t *result);

/* Output `index` of method `method` of `estimator`: its name into name_buf, *dtype (MOJOLEARN_DTYPE_*) and *rank (0 a
 * number, 1 a vector, 2 a matrix, -1 the estimator itself); *n_outputs the method's output count (index -1 with
 * n_outputs != NULL: the count alone). A method of one output answers one output named as the method. Every
 * pointer but method may be NULL. */
int64_t mojolearn_estimator_method_output(const char *estimator, const char *method, int64_t index, char *name_buf,
                                          int64_t cap, int64_t *n_outputs, int64_t *dtype, int64_t *rank);

/* A LIST attribute of a fitted state (MLPClassifier's coefs_, CategoricalNB's category_count_): *items its item
 * count, -1 for an attribute that is not a list. The classes_ of a fit on TEXT labels is a list too (lane P3-W1B):
 * *items its class count, item i class i's text (MOJOLEARN_CLASSES_LABELS); on numeric labels it answers -1.
 * ABI 15 (lane core-forms, R13; same bump, signature unchanged): *items GIVEN as MOJOLEARN_ITEMS_REFUSE asks the core
 * to refuse an attribute that is not a list, in its one text ("TypeError: <Class>.<attribute> is not a list
 * attribute"), instead of answering -1: no adapter words its own refusal of that misuse. */
#define MOJOLEARN_ITEMS_REFUSE -2
int64_t mojolearn_estimator_attribute_items(const char *estimator, int64_t state, const char *attribute,
                                            int64_t *items);
/* ABI 14 (lane core-labels-out, rows 8, 9): THE PRESENTED FORM of a fitted attribute: form[6] = kind
 * (MOJOLEARN_PRESENT_*), rank, extent0, extent1, extent2, dtype (classes_ of a fit on numeric labels: the fit's y
 * dtype; read it with that dst_dtype). OPTIONAL items: mojolearn_estimator_attribute_items answers the count,
 * mojolearn_estimator_attribute_item answers MOJOLEARN_DTYPE_NONE (rows 0) for a sentinel entry. An empty sentinel
 * attribute answers MOJOLEARN_DTYPE_NONE. "feature_names_in_" of a class whose schema has no such attribute
 * (core-admission row 32): the names its last fit was given (TEXTS; Python's AttributeError when none). Once per first
 * read after a fit. */
#define MOJOLEARN_PRESENT_ARRAY 0
#define MOJOLEARN_PRESENT_SCALAR 1
#define MOJOLEARN_PRESENT_TEXTS 2
#define MOJOLEARN_PRESENT_BOOL 3
#define MOJOLEARN_PRESENT_LIST 4
#define MOJOLEARN_PRESENT_NONE 5
#define MOJOLEARN_PRESENT_STATE 6
#define MOJOLEARN_PRESENT_STATES 7
#define MOJOLEARN_PRESENT_OPTIONAL 8
/* ABI 15 (lane adapters-thin, rows 3-5): A CONTAINER ATTRIBUTE (schema "container": "tuple" / "list" / "csr", with
 * "item_types", "container_rows", "width", "csr_shape"): read it with mojolearn_estimator_result(state, name), a RESULT
 * NESTED BY THE CORE in the grammar of "@nesting" (below MOJOLEARN_NESTING_TUPLE): a tuple is the fields "0" .. "n-1"
 * with "" (the root) listed as a TUPLE of n, a list the same as a LIST; each item a rank-0 field in its stated type
 * (item_types cycled: "int" MOJOLEARN_DTYPE_I64, "float" _F64, "bool" _BOOL, "str" _TEXT; none stated: as read); with
 * "container_rows" one container per ROW ("<i>.<j>", the root a LIST of rows, each row a TUPLE / LIST): the row width is
 * "width" when stated, else the read's columns when it is a matrix of more than one row and column, else 2 (a flat read
 * of pairs: n_train, n_test); a "csr" is MOJOLEARN_RESULT_FORM_CSR with the fields "data", "indices", "indptr" and
 * "shape" (int64 [2]: from the attributes "csr_shape" names, "rows" the row count indptr gives). Python's None stays
 * MOJOLEARN_PRESENT_NONE. An adapter keeps ONE nested RESULT reader and no container code.
 * ABI 15 (lane core-asks, item 3; same bump): a "labels_dict" container (LogisticRegressionCV.scores_, Python's
 * {class label: the read}) is ONE MAPPING keyed by the label VALUES its "keys_from" attribute holds (classes_), each key
 * written as THE KEY SEGMENTS write a caller's key (a text, an int, "%T" / "%F", a float), each field the whole read as
 * stored, sharing one array (MOJOLEARN_RESULT_FORM_SHARED_TABLE); for exactly two labels the first is left out.
 * mojolearn_estimator_present and
 * mojolearn_estimator_result answer it; the plain read (mojolearn_estimator_attribute) is the table itself. */
#define MOJOLEARN_PRESENT_RESULT 9
int64_t mojolearn_estimator_attribute_form(const char *estimator, int64_t state, const char *attribute, int64_t *form);

/* Item `item` (0 .. items-1) of a LIST attribute, read as mojolearn_estimator_attribute reads a whole attribute
 * (*rows, *cols, *dtype; copied into dst when dst != NULL; dst_dtype -1 as stored). A TEXT attribute
 * (MOJOLEARN_DTYPE_TEXT) is its UTF-8 values, each followed by a NUL byte: rows 1, cols its byte count (one class of
 * a TEXT classes_: its bytes and one NUL). */
int64_t mojolearn_estimator_attribute_item(const char *estimator, int64_t state, const char *attribute,
                                           int64_t item, void *dst, int64_t dst_bytes, int64_t dst_dtype,
                                           int64_t *rows, int64_t *cols, int64_t *dtype);

/* ABI 10 (decision (f)): THE RUN-TIME SHAPE of attribute `attribute` of `state`: *rank (0 .. 3) and extents[0 .. 2]
 * (the unused ones 0). For an attribute whose rank a setting decides (mojolearn_estimator_attribute_info answers *rank
 * -2: GaussianMixture's covariances_ / precisions_cholesky_ by covariance_type) the state's own rank; a rank-3
 * attribute is rows x n_features_in_ x (cols / n_features_in_) of the row-major words mojolearn_estimator_attribute
 * copies. */
int64_t mojolearn_estimator_attribute_shape(const char *estimator, int64_t state, const char *attribute,
                                            int64_t *rank, int64_t *extents);

/* ABI 15: mojolearn_estimator_attribute_shape with an extents buffer of `capacity` words (MOJOLEARN_SHAPE_MAX 8 holds
 * every attribute): *rank 0 .. 8 and extents[0 .. rank - 1] (the rest 0). An attribute whose state holds its full
 * shape (Conv2d weight_ (out, in / groups, kh, kw), a pool's indices_, Dropout2d mask_) answers its own rank; the
 * three-extent entry above answers such a rank with its first three extents only. A capacity below the rank is
 * refused (*rank written). */
#define MOJOLEARN_SHAPE_MAX 8
int64_t mojolearn_estimator_attribute_shape_n(const char *estimator, int64_t state, const char *attribute,
                                              int64_t *rank, int64_t *extents, int64_t capacity);

/* ABI 15 (lane wiring-core): THE INDEX BASE of a state's position outputs, 0 (the core's, the default) or 1 (a 1-based
 * language: Julia, R). The library adds it where it writes an attribute, a method output, a RESULT field or a
 * get_param value the schema marks "positions" (the core's "none" word -1 becomes 0). Values a caller GIVES 1-based
 * carry MOJOLEARN_VALUE_BASE1 (the library takes 1 off once). A function call takes its base as the reserved named
 * INT "__index_base__". No adapter adds or subtracts 1.
 * Lane core12: explicit folds (a TREE of (train, test) sides) are taken in the CALL's base: the state's for a method
 * call, set_params or a grid, the values' own "__index_base__" for a construction or a function, so no adapter marks a
 * folds TREE MOJOLEARN_VALUE_BASE1 (a marked one is still taken once). A method keyword the schema marks "positions"
 * (ParameterGrid.__getitem__'s ind) is taken in the state's base likewise.
 * Lane core12: mojolearn_member_call_named takes the reserved INT keyword "__classes__" on a fit: its class count (y
 * int32 codes 0 .. count-1, as mojolearn_member_fit's `classes`), so a fit with handles or a RESULT form passes it.
 * Lane core-audit3: mojolearn_member_fit takes the same keyword (it then overrides `classes`), so a language passes a
 * class count the same way on either entry. A value given MOJOLEARN_VALUE_BASE1 is shifted once, never again by the
 * state's base. */
int64_t mojolearn_estimator_index_base(int64_t state, int64_t base);

/* ABI 10 (decision (d)): A HANDLE-VALUED ATTRIBUTE (an attribute whose value is an estimator: a GP's fitted kernel_,
 * a meta-estimator's fitted estimators_, a search's best_estimator_) as a RESULT: *result receives its handle (read it
 * with mojolearn_result_get, free it with mojolearn_result_free). Its fields: `name` (int64: rank 0 one NEW state
 * handle, rank 1 one per item of a list attribute) and "family" (int64, the same rank: each state's member family).
 * EVERY HANDLE IS A NEW STATE THE CALLER OWNS: free each with mojolearn_member_free (freeing the result does not). An
 * attribute that is not handle-valued is refused in words (read it with mojolearn_estimator_attribute); an unknown
 * one in Python's AttributeError words; an unfitted state in the member's words.
 * ABI 11 (audit-p3-e0b SHARED NEED B): A fitted meta-estimator's RESULT attribute (a search's cv_results_, best_params_,
 * best_index_, best_score_, best_estimator_, n_splits_, multimetric_; every meta-estimator's estimators_,
 * named_estimators_, final_estimator_, calibrated_classifiers_, estimator_, imputation_sequence_, MultiOutputClassifier's
 * classes_): *result receives its handle (mojolearn_result_get / mojolearn_result_free). A handle-valued field holds NEW
 * state handles the caller owns (free each with mojolearn_member_free) beside a `family` field. Refused in Python's words
 * where the attribute does not exist. Name each handed-out state's class with mojolearn_estimator_class.
 * ABI 14 (lane core-labels-out, row 24): the RESULT also holds the core's form words: "@form" (int64 rank 0:
 * MOJOLEARN_RESULT_FORM_VALUE 0 one field named as the attribute, _FIELDS 1 a mapping of every field not starting with
 * '@', _STATE 2 one state, _STATES 3 a list, _NAMED_STATES 4 a mapping), "@handles" (TEXT: the handle field), "@names"
 * (TEXT: the field naming each state). Every field the core adds starts with '@' ("@nesting" too). CausalLM's "blocks"
 * (lane core-state, row 29) is ONE RESULT of NEW NN_BLOCK states ("blocks", "family"). */
#define MOJOLEARN_RESULT_FORM_VALUE 0
#define MOJOLEARN_RESULT_FORM_FIELDS 1
#define MOJOLEARN_RESULT_FORM_STATE 2
#define MOJOLEARN_RESULT_FORM_STATES 3
#define MOJOLEARN_RESULT_FORM_NAMED_STATES 4
/* ABI 14 (lane core-state, rows 13, 30): a RESULT whose fields are one nested value flattened by DOTTED NAMES (an
 * optimizer's state_dict) carries its form: "@nesting" (TEXT: the paths whose form is not a mapping / array, "" the
 * root), "@nesting_forms" (int64 per path: MOJOLEARN_NESTING_LIST 1, _TUPLE 2), "@nesting_counts" (int64 per path: its
 * item count). Grammar: core/result_store.mojo. */
#define MOJOLEARN_NESTING_LIST 1
#define MOJOLEARN_NESTING_TUPLE 2
/* ABI 15 (audit core-forms, same bump): MOJOLEARN_NESTING_MAPPING (count 0) an EMPTY mapping at that path (it has no
 * field of its own; a non-empty mapping is the default and never listed). THE KEY SEGMENTS: a path segment the core
 * writes from a CALLER'S KEY (a dict parameter's or a nested value's key in mojolearn_estimator_get_params /
 * mojolearn_estimator_present, a grid candidate's) is encoded so the dotted grammar holds for every key: a text key
 * with each '%' written "%25" and each '.' written "%2E" ("%s" before it when it is empty or all decimal digits: a
 * text, not an integer key); an int key its decimal digits when 0 or more, else "%i" and its digits ("%i-1"); a float
 * key "%r" and Python's repr with '.' written "%2E" ("%r0%2E5"); True "%T", False "%F", None "%N". Decode a segment
 * in that order: a whole-segment mark, then "%r" / "%i" / "%s", then "%2E" -> '.' and "%25" -> '%'; a segment of
 * decimal digits alone is an int key. Names the core writes itself (outputs, attributes, parameters) hold neither
 * '.' nor '%'. */
#define MOJOLEARN_NESTING_MAPPING 3
/* ABI 15 (lane adapters-thin, rows 11-15): a RESULT of a sparse matrix (a "csr" container attribute): the fields
 * "data", "indices", "indptr" (each rank 1, as stored) and "shape" (int64 [2]). */
#define MOJOLEARN_RESULT_FORM_CSR 5
/* A mapping in which all public keys (encoded label segments) refer to one array. The public directory's
 * descriptors share the first field's storage. Materialize that field once and bind each key to it. Zero keys
 * represent an empty mapping; one key still represents a mapping. Named reads accept every listed key. */
#define MOJOLEARN_RESULT_FORM_SHARED_TABLE 6
int64_t mojolearn_estimator_result(int64_t state, const char *name, int64_t *result);
/* ABI 15 (lane core-forms, B1; same bump): EVERY ATTRIBUTE ANSWER, BY THE CORE, in ONE RESULT (*result; free it with
 * mojolearn_result_free) the one nested reader reads, for any attribute the manifest marks with an answer and for every
 * other one: a class constant one TEXT rank 0; the construction's value (the manifest's "param") get_params()[name] as
 * mojolearn_estimator_get_params writes it; a composed object (the manifest's "compose": monitor_) FIELDS, one per
 * Python field name (each attribute as presented, each parameter as get_params writes it) and "@result_class" (TEXT) its
 * class; a state attribute keyed by another (the manifest's "dict" + "keys_from") the NEW states with their families
 * in the NAMED_STATES form ("@handles", "@names": the names the keys' values, a text as given, a whole number its
 * digits, any other Python's repr); a U8 text (the manifest's "text") utf8 / json ONE TEXT rank 0, trailing NULs cut
 * (a JSON text is never parsed), bool a BOOL rank 1; a list of byte strings a LIST of uint8 rank-1 fields; a
 * container, handle-valued or meta-estimator RESULT attribute what mojolearn_estimator_result answers (its NEW states
 * the caller frees); any other attribute its PRESENTED value (mojolearn_estimator_attribute_form's form) as one field
 * named `name`, a list a LIST at the root (an item None MOJOLEARN_DTYPE_NONE, an optional item int64, a scalar int64
 * for an integer read else float64), positions in the state's index base. Refused in the core's words for an unknown
 * name. One call where the adapter made two per read (and 1 + 2k for a composed object). */
int64_t mojolearn_estimator_present(int64_t state, const char *name, int64_t *result);

/* ABI 10 (decision (e)): scikit-learn's clone: a NEW UNFITTED state with the state's parameters (its named values;
 * nested estimators as the core cloned them at construction), *family its member family, *clone its handle (free it
 * with mojolearn_member_free). What an adapter sizes a refit on, and remakes a state from. */
/* ABI 14 (lane core-state, row 19): a META state, or one holding a param grid or explicit folds, is cloned too, through
 * its settings (core/member_meta_archive.mojo meta_clone: each nested estimator made again from its current settings,
 * the grid and folds carried, unfitted). */
int64_t mojolearn_estimator_clone(int64_t state, int64_t *family, int64_t *clone);

/* ABI 11 (decision (m); audit-a3-go / -rust / -cpp / -julia SHARED NEED "the class of a state"): the Python class name
 * of a state made by name, loaded (mojolearn_model_load), cloned (mojolearn_estimator_clone) or handed out
 * (mojolearn_estimator_result), UTF-8 into buf with its NUL; THE TEXT BUFFER PROTOCOL (*length, the name's bytes without
 * the NUL, always written first; a buffer too short refused, nothing written; buf NULL asks the length). A state of
 * mojolearn_member_new is refused in words (it has no class). It reads the state's record: one state, one thread. */
int64_t mojolearn_estimator_class(int64_t state, char *buf, int64_t cap, int64_t *length);

/* ABI 11 (decision (m)): the model file format class `estimator` saves (mojolearn_model_save: "mojolearn-kmeans-1",
 * ...), UTF-8 into buf with its NUL by the text buffer protocol; *length 0 and an empty text when the class has no
 * model file (its save is refused in words: use the block form, mojolearn_member_export / _import). The same table the
 * save and the load read (core/archive_member_entry.mojo), so an adapter's one `save` picks the model file or the
 * blocks without trying. A schema read: any time, any thread. */
int64_t mojolearn_estimator_model_format(const char *estimator, char *buf, int64_t cap, int64_t *length);

/* Lane core12: the words a call on a CLOSED model of class `estimator` is refused in (an adapter's model freed by its
 * close / reset / move: it holds no state the core could name), by the text buffer protocol: the class's own words
 * where its schema states them ("RuntimeError: ParallelCausalLM is closed"), else the core's one default "RuntimeError:
 * this <Class> has been closed" (the old package's). The adapter raises them as any refusal (the class word first), so
 * no language keeps words of its own. A schema read: any time, any thread; read on the refusal path only.
 * ABI 15 (lane core-forms, B8b; same bump, signature unchanged): buf NULL with cap -1 asks the words AS A REFUSAL: they
 * become the calling thread's last refusal and the call returns 1, a refusal (*length answered when given), so
 * mojolearn_core_last_error_result answers their kind and message and no adapter classes a text. */
int64_t mojolearn_estimator_closed_text(const char *estimator, char *buf, int64_t cap, int64_t *length);

/* scikit-learn's set_params on a state made by name: the n named values (as mojolearn_estimator_new_with_handles
 * takes them) replace or join the state's own and the state is made again from them (its construct-stage checks run
 * again). The handle stays the same. A key that is not a parameter is refused as scikit-learn refuses it
 * ("ValueError: Invalid parameter ..."); another library's spelling of a parameter (a GBDT's CatBoost / XGBoost /
 * LightGBM names) is mapped onto the class's first. ABI 10: a FITTED state KEEPS ITS FIT, as scikit-learn's does: its
 * fitted blocks, labels and fitted shape are carried into the new state, so predict answers from the fit and a
 * partial_fit / warm start continues it with the new values; where the member refuses the carry (the new values change
 * what its blocks mean) it is refused in words and the state is left as it was. Refused in words: a specification's
 * set_params (the GP kernels: Python's have none).
 * ABI 14 (lane core-params, rows 16, 35): keys as scikit-learn takes them: `a__b` at any depth (the nested state set,
 * each state above made again), a NAMED MEMBER of a list parameter replaced whole (an ESTIMATOR, 'drop' or
 * 'passthrough'), a whole param_grid as ONE TREE value, cv given drops explicit folds; a fit the new values cannot carry
 * WAITS: the state answers its old fit until the next fit, which takes the new values (a partial_fit is refused in the
 * carry's words). */
int64_t mojolearn_estimator_set_params(int64_t state, int64_t n, const char *const *keys, const int64_t *kinds,
                                       const double *numbers, const int64_t *integers, const char *const *texts,
                                       const double *const *tuples, const int64_t *const *handles);

/* scikit-learn's get_params()[key] of a state made by name: the value it was made with, else the parameter's
 * default. *kind MOJOLEARN_VALUE_*, *number, *integer (an INT's exact value, the element count of a NUMBERS /
 * ARRAY / DICT value, the count of an ESTIMATOR_LIST), a TEXT into text_buf with its NUL, *text_length the TEXT's
 * length in bytes without the NUL (0 for every other kind), *handle (an ESTIMATOR's handle as given, an
 * ESTIMATOR_LIST's first). THE TEXT BUFFER PROTOCOL (as every text entry): *text_length is ALWAYS written; a buffer
 * too short (text_cap <= *text_length) is refused and nothing is written into it: call again with *text_length + 1
 * bytes; text_buf NULL asks the length alone. ABI 9 (amended, lane P3-W1B: text_length added before handle). Every
 * pointer but key may be NULL. An unknown key is refused with Python's KeyError words. ABI 10: a value given as
 * MOJOLEARN_VALUE_INTEGERS / _TEXTS answers that kind (*integer its count; a TEXTS value's text its items joined by
 * "\x1f"). ABI 11 (audit-a3-rust SHARED NEED 2): *number is an ARRAY's (or a matrix INTEGERS value's) COLUMN COUNT, 0
 * for a vector, as the value encoding's numbers[i]; a DATETIMES value answers MOJOLEARN_VALUE_DATETIMES; a value given
 * LENT answers its plain kind, and *handle THE ADDRESS THE CALLER LENT (no copy; 0 for a value the core copied). */
int64_t mojolearn_estimator_get_param(int64_t state, const char *key, int64_t *kind, double *number,
                                      int64_t *integer, char *text_buf, int64_t text_cap, int64_t *text_length,
                                      int64_t *handle);
/* ABI 14 (lane core-params, rows 17, 20): get_param takes `name__key` (a nested state's or a named member's value), a
 * member name (its state, or 'drop' / 'passthrough' as TEXT), a whole grid; a waiting set_params' values answer.
 * mojolearn_estimator_param_names: scikit-learn's get_params(deep) KEYS of a state made by name (core/member_host_params
 * .mojo member_host_param_names): every parameter; with deep != 0 a nested estimator's keys as name__key and the named
 * members of a list parameter, depth first. The keys joined by "\x1f" into buf (the text buffer protocol: *length
 * first, buf NULL asks it), *count their number. Read each value with mojolearn_estimator_get_param. */
int64_t mojolearn_estimator_param_names(int64_t state, int64_t deep, char *buf, int64_t cap, int64_t *length,
                                        int64_t *count);

/* ABI 10 (a2-go SHARED NEED 1): THE ELEMENTS of get_params()[key]: `numbers` the value's doubles as stored (a NUMBERS
 * / ARRAY value's elements row-major; a DICT with text keys its n values, with numeric keys its n keys then its n
 * values; numbers_cap doubles), `integers` an ESTIMATOR_LIST's handles or an INTEGERS value's exact elements
 * (integers_cap words), `texts_buf` a DICT's text keys, a TEXTS value's items or an ESTIMATOR_LIST's names joined by
 * "\x1f" with a NUL (texts_cap bytes); *count the item count (as get_param's *integer), *texts_length the text's bytes
 * without the NUL. The counts are written first; a buffer too short for its part is refused before anything is
 * written into any. Every pointer but key may be NULL (that part not written). ABI 11: a DATETIMES value answers as an
 * INTEGERS value does: its int64 nanoseconds in `integers` (exact) and their float64 views in `numbers`.
 * ABI 15 (lane core-forms, B6; same bump, signature unchanged): numbers_cap or integers_cap passed NEGATED (-cap) asks
 * that part of a MATRIX value (an ARRAY, a matrix INTEGERS or DATETIMES value) COLUMN-MAJOR: the same one copy in
 * MATLAB's / R's / Julia's order (a vector, a list or a dict is the same either way). */
int64_t mojolearn_estimator_get_param_items(int64_t state, const char *key, double *numbers, int64_t numbers_cap,
                                            int64_t *integers, int64_t integers_cap, char *texts_buf,
                                            int64_t texts_cap, int64_t *count, int64_t *texts_length);
/* ABI 15 (lane behind-c-a, E3; same bump): THE PARTS OF get_params()[key], SIZED BY THE CORE: *n_numbers, *n_integers
 * and *texts_length are the element counts mojolearn_estimator_get_param_items writes into numbers, integers and
 * texts_buf for this value (0 for a part the value has not; *texts_length without the NUL: give texts_cap
 * *texts_length + 1). Allocate exactly those and call mojolearn_estimator_get_param_items once: no adapter keeps a
 * table of the parts each kind has. Every pointer but key may be NULL. */
int64_t mojolearn_estimator_get_param_sizes(int64_t state, const char *key, int64_t *n_numbers, int64_t *n_integers,
                                            int64_t *texts_length);
/* ABI 15 (lane core-forms, B4; same bump): scikit-learn's get_params(deep) WHOLE, in ONE RESULT (*result; free it with
 * mojolearn_result_free), read with the one nested reader: one field per key in mojolearn_estimator_param_names order
 * (deep as there; a key whose read is refused refuses the call): an int an int64 rank 0, a float float64 rank 0, a bool BOOL
 * rank 0, a text TEXT rank 0 (a list of texts TEXT rank 1), None MOJOLEARN_DTYPE_NONE, a tuple / list of numbers
 * float64 rank 1 (exact integers int64) listed in "@nesting" as a TUPLE where the parameter's stated type is a tuple,
 * else a LIST; an array float64 (int64) rank 1 / 2; date-times MOJOLEARN_DTYPE_DATETIME_NS; a dict a mapping of its
 * entries (each key a segment encoded as MOJOLEARN_NESTING_MAPPING states: a whole numeric key its digits, an empty
 * dict an empty mapping listed there), a nested value (MOJOLEARN_VALUE_TREE) its nested fields; an estimator
 * the handle GIVEN (a MOJOLEARN_DTYPE_ESTIMATOR field: never a new state; the adapter answers its own model for it), an
 * estimator list a LIST of them ((name, handle) TUPLEs when named; 'drop' / 'passthrough' their TEXT). A lent array's
 * field holds its elements and "@lent.<key>" (int64) the address the caller lent (the adapter answers its own array).
 * One call where the adapter made 1 + N (or 1 + 3N) reads. */
int64_t mojolearn_estimator_get_params(int64_t state, int64_t deep, int64_t *result);

/* ABI 15: THE ELEMENTS of a DATETIMES get_params()[key] in the CALLER'S tick: int64 ticks of `unit` x `unit_count`
 * (the mojolearn_strided unit words: D 4, h 5, m 6, s 7, ms 8, us 9, ns 10; floored as numpy's astype), counted from
 * 1970-01-01, or from 0000-12-31 with MOJOLEARN_STRIDED_EPOCH_RATA_DIE in `flags` (Julia's DateTime milliseconds).
 * The core converts; the adapter wraps the ticks in its own date-time type. NaT stays INT64_MIN. *count the element
 * count, written first (ticks may be NULL to ask it; count may be NULL); a ticks_cap too short is refused before
 * anything is written; a value that is not DATETIMES, or a calendar unit, is refused in words. */
int64_t mojolearn_estimator_get_param_times(int64_t state, const char *key, int64_t unit, int64_t unit_count,
                                            int64_t flags, int64_t *ticks, int64_t ticks_cap, int64_t *count);

/* One entry of a search's param_grid (or param_distributions): `grid` the index of its dict in a list of dicts
 * (0 for one dict), `key` the parameter, its n candidate values (kinds[i], numbers[i], integers[i], texts[i],
 * tuples[i], handles[i], as named values without names). Called once per (dict, key), before the fit. An empty
 * list is refused in scikit-learn's words. */
int64_t mojolearn_estimator_grid(int64_t state, int64_t grid, const char *key, int64_t n, const int64_t *kinds,
                                 const double *numbers, const int64_t *integers, const char *const *texts,
                                 const double *const *tuples, const int64_t *const *handles);

/* Explicit folds of a `cv` parameter: fold `fold` (given in order 0, 1, ...) of n_train train and n_test test row
 * numbers (int64), before the fit. */
int64_t mojolearn_estimator_folds(int64_t state, int64_t fold, const int64_t *train, int64_t n_train,
                                  const int64_t *test, int64_t n_test);

/* The WARNINGS a fit left (UMAP's n_neighbors truncation, a forest's max_samples ignored, ...), as Python raises
 * them: index -1 answers *count alone; index i writes warning i's text into buf (UTF-8 with a NUL; a buffer too
 * short is refused, nothing written into it, *length still set: call again with *length + 1 bytes; buf NULL asks
 * the length alone), *length its length in bytes without the NUL and *category its class
 * (MOJOLEARN_NOTICE_CATEGORY_USER 1 UserWarning, _RUNTIME 2 RuntimeWarning, _UNDEFINED_METRIC 3
 * UndefinedMetricWarning, ABI 15 _DATA_CONVERSION 4 DataConversionWarning, _DEPRECATION 5 DeprecationWarning,
 * _COMPLEX 6 numpy's ComplexWarning, _NUMERIC_SPEED 7 NumericProfileSpeedWarning, _FIT_FAILED 8 scikit-learn's
 * FitFailedWarning: mojolearn_estimators.h). Every pointer may be NULL. */
int64_t mojolearn_estimator_notice(int64_t family, int64_t state, int64_t index, char *buf, int64_t cap,
                                   int64_t *length, int64_t *category, int64_t *count);

/* ---- THE FUNCTIONS (ABI 9): every public function of the core, found by its path once, called by id ---- */
/* An ARRAY is (key, data, rank, shape, dtype): rank 0 .. MOJOLEARN_FUNCTION_RANK_MAX, shape its `rank` extents,
 * row-major (a rank-2 matrix may be MOJOLEARN_LAYOUT_COLUMN_MAJOR in its dtype word, an array of rank above 2 is
 * row-major), dtype a MOJOLEARN_DTYPE_*; borrowed for the call, except an array the function writes in place (its
 * mojolearn_function_array says so in its documentation): that buffer is written. A NULL array is an absent optional
 * one. The named values are as mojolearn_estimator_new_with_handles takes them, or positional (keys NULL: the
 * function's parameters in their order). Each call refuses in the Python function's words.
 * ABI 10 (decision (c)): an array of LABELS (a metric's y_true / y_pred on str labels) may be TEXT: dtype
 * MOJOLEARN_DTYPE_TEXT, rank 1 [values] (ABI 11: or rank 2 [values, bytes], the byte count every NUL included, the
 * canonical case form), data its NUL-ended UTF-8 values back to back (the TEXT y form);
 * an array the function reads as integers takes MOJOLEARN_DTYPE_I64 exactly (no float64 view); mojolearn_function_array
 * *dtypes says which dtypes the array takes (bit 1 << MOJOLEARN_DTYPE_*).
 * ABI 11 (THE FUNCTION SURFACE'S ONE LIST, audit-p3-f1b and the later function audits):
 *   - ANY RANK: an array of *rank MOJOLEARN_FUNCTION_RANK_ANY takes ranks 0 .. 8 (its rank and extents read by the
 *     entry); RANK_2_OR_3 a matrix or a cube.
 *   - THE ARRAY LIST: an array the function takes as a list of arrays (train_test_split's *arrays, bootstrap's, the
 *     low-bit tensors) is given by repeating its key once per item, in order; each item is admitted as any array (its
 *     own rank, shape and dtype). Its per-item outputs are RESULT fields "<list>_<output>_<i>".
 *     A NONE ITEM (lane core12; a language's None / nothing / NULL in the list) is sent as an entry with NULL data and
 *     RANK 0: the one None form (a rank-0 array always holds one element, so it cannot be an array). The core refuses
 *     it in the list's "none_item_text" words, else "TypeError: <fn>() argument '<list>' item <i> is None, not an
 *     array". An EMPTY item (rank >= 1, an extent 0) is an array, given, whatever its data pointer.
 *   - A DICT OF ARRAYS (lane thin5-core; bayes.rhat / ess / mcse / summary's data): an array the function's schema
 *     marks "python_dict_data" may be given as named items "<array>.<key>" (one per key, in the dict's order): ONE CALL
 *     PER KEY made by the core, the keys selected by the names param (var_names: a name or a list of names, in its order;
 *     none every key), a name not given refused in words. The answer is the RESULT only (no dst; every output rank -1):
 *     field "<key>" for a function of one output, "<key>.<output>" otherwise.
 *   - FOLDED TAIL: a "[a,b] or [a,b,c]" array marked fold_tail (the bayes draws) takes any rank 2 .. 8, its axes past
 *     the second folded into c; its "tail_of" outputs are answered in those axes' shape (rank 0, one value, for a rank-2
 *     array): mojolearn_function_outputs gives that rank and extents.
 *   - ENTRY-MADE RESULTS: a function whose outputs only its entry can shape (linalg's, astro's, the survival tables)
 *     answers every output in the RESULT (*result; mojolearn_function_outputs answers rank -1 for it: read the rank
 *     and extents from the RESULT with mojolearn_result_shape).
 *   - THE SIZING CALL: mojolearn_function_outputs asks the entry itself for a size the arguments do not give (a
 *     fingerprint's byte count, a variogram's bins); an extent known only after the call is -1 (on the counted axis,
 *     which may be past the first).
 *   - TEXT RESULT FIELDS (a classification report, names; MOJOLEARN_DTYPE_TEXT) are read as mojolearn_result_get says;
 *     a function's WARNINGS are on its RESULT (mojolearn_result_notice).
 *   - A function that returns an estimator in Python (pharmacometrics.from_nmtran, model_selection.check_cv /
 *     get_scorer) answers a NEW state handle (int64, dtype MOJOLEARN_DTYPE_ESTIMATOR) the caller owns and frees with
 *     mojolearn_member_free; its class by mojolearn_estimator_class. ABI 15 (lane core-forms, R17): where that output
 *     is the very handle the caller GAVE (check_cv given a splitter, get_scorer given a scorer, a tokenizer passed
 *     through), the RESULT also holds "@given.<output>" (TEXT rank 0, the parameter's name): the adapter answers the
 *     caller's own object for it and owns nothing new (no adapter scans its values to tell).
 *   - check(X, method=, fit=) of the existing Python package (decision (s), audit-p3-f9 design): ONE driver, written once
 *     in the adapter templates until the core loads its sibling library: refuse unless both loaded libraries answer
 *     identical (mojolearn_core_column); mojolearn_model_save on the GPU library, mojolearn_model_load on the CPU one;
 *     per side the runtime functions activity_begin, the same method call, activity_end; then the runtime function
 *     check_verdict(gpu_output, cpu_output) (the verdict as JSON text, the core's one body). Without a GPU library: the
 *     CPU side alone, "ran" False, as Python. */

/* The number of functions the library describes, and the public path of function `index` ("metrics.r2_score"; a
 * top-level function its name) into buf (NUL-terminated, at most cap-1 bytes), *length its full length. */
int64_t mojolearn_function_count(void);
int64_t mojolearn_function_name(int64_t index, char *buf, int64_t cap, int64_t *length);

/* The id of the function whose path is `name`: resolve it once and keep it (a call by id looks nothing up). */
int64_t mojolearn_function_find(const char *name, int64_t *function);

/* Its parameter, array and VISIBLE output counts, the devices / modes this library serves it on (as
 * mojolearn_member_capabilities answers them), and *flags (ABI 9 amended, lane P3-W1B) its thread word:
 * MOJOLEARN_GIL_FREE when calls of it may run on several threads at once ("THREADS"). No function is traced for that
 * yet: every function answers 0 today (one call of it at a time per process). *flags also carries
 * MOJOLEARN_FUNCTION_PROCESS_STATE when the function reads or writes process state (lane fnfix). Every pointer may be
 * NULL. */
int64_t mojolearn_function_describe(int64_t function, int64_t *n_params, int64_t *n_arrays, int64_t *n_outputs,
                                    int64_t *devices, int64_t *modes, int64_t *flags);

/* Parameter `index`: as mojolearn_estimator_param answers an estimator's. */
int64_t mojolearn_function_param(int64_t function, int64_t index, char *name_buf, int64_t name_cap, int64_t *reads,
                                 int64_t *default_kind, double *default_number, char *text_buf, int64_t text_cap);

/* Array `index`: its name, the dtypes it takes as given (*dtypes, MOJOLEARN_FUNCTION_DTYPE_* bits: any other is
 * converted once, or refused), its *rank (MOJOLEARN_FUNCTION_RANK_1_OR_2: a vector or a matrix) and whether it is
 * optional. */
int64_t mojolearn_function_array(int64_t function, int64_t index, char *name_buf, int64_t cap, int64_t *dtypes,
                                 int64_t *rank, int64_t *optional);

/* Visible output `index`: its name into name_buf with its NUL, *length the name's length in bytes (always written; a
 * buffer too short is refused, nothing written into it: the text buffer protocol of mojolearn_estimator_get_param;
 * ABI 9 amended, lane P3-W1B), *kind (MOJOLEARN_OUTPUT_KIND_*), *dtype and *rank. */
int64_t mojolearn_function_output(int64_t function, int64_t index, char *name_buf, int64_t cap, int64_t *length,
                                  int64_t *kind, int64_t *dtype, int64_t *rank);

/* The size of each visible output for these values and array shapes, BEFORE a call (to allocate the dsts): per
 * output k, dst_ranks[k], dst_dtypes[k] and its MOJOLEARN_FUNCTION_RANK_MAX extents at dst_shapes[8k .. 8k+7] (the
 * unused ones 0). A data-sized output answers a first extent of -1 (read it from the RESULT after the call); an output
 * that does not exist for these values answers rank 0 and dtype -1. An output the ENTRY makes answers rank -1 (its rank
 * and extents known after the call) with its dtype, which is -1 when the entry also decides the dtype per call (the
 * schema's "dtype": "entry": accuracy_score's score, the confusion matrices): rank -1 with dtype -1 EXISTS and is read
 * from the RESULT; only rank >= 0 with dtype -1 is absent. An array output the call keeps in the RESULT and takes no
 * dst for (a result object's field, an item list, one cut by or cutting another) answers rank -1 too. An entry output the entry writes for some calls only (the
 * schema's and the manifest's "entry_omits": lfilter / sosfilt zf without zi, rank_genes_groups pts_rest, lu_factor's a
 * for a plain pair) cannot be told absent before the call: it is sized rank -1 and, when the entry left it out, is 0 in
 * the RESULT's "@present" (mojolearn_function_call); every adapter reads it absent there, as the language's
 * None / nil / missing. A function this library does not run is refused in the words mojolearn_function_call says,
 * before any argument is admitted, or, where the call would be forwarded to the library beside this one (a CPU-only
 * function asked of a GPU library, a function with no fast kernel asked of a fast library), answered by that library.
 * No data is read. */
int64_t mojolearn_function_outputs(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                                   const double *numbers, const int64_t *integers, const char *const *texts,
                                   const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                                   const char *const *array_keys, const int64_t *ranks, const int64_t *const *shapes,
                                   int64_t *dst_ranks, int64_t *dst_shapes, int64_t *dst_dtypes);
/* THE DTYPE AN OUTPUT FOLLOWS (lane thin2-core): mojolearn_function_outputs sizes from the shapes alone; then this
 * call, given the arrays' keys and their dtype words (as mojolearn_function_call takes them), sets dst_dtypes[k] of
 * each visible output k < n_dst whose dtype follows an input array (linalg.matmul's product of a float64 `a`) to
 * MOJOLEARN_DTYPE_F64 when that array is float64, and leaves every other entry as it is. A function with no such
 * output returns at once. */
int64_t mojolearn_function_output_dtypes(int64_t function, int64_t n_arrays, const char *const *array_keys,
                                         const int64_t *array_dtypes, int64_t n_dst, int64_t *dst_dtypes);
/* ABI 15 (lane behind-c-a, E4; same bump): A FUNCTION'S OUTPUTS SIZED AND FORMED FOR THE CALL'S ARRAYS, in one call:
 * mojolearn_function_outputs (dst_ranks, dst_dtypes one word per visible output, dst_shapes 8 per output) with the
 * arrays' dtype words given (array_dtypes as mojolearn_function_call takes them; NULL: none follows), so an output whose
 * dtype follows an input array is answered in it (mojolearn_function_output_dtypes' rule, folded in), and dst_forms[k]
 * how the coming mojolearn_function_call takes visible output k: MOJOLEARN_CALL_FORM_DST (pass a buffer of dst_shapes[k]
 * at dst_ranks[k] in dst_dtypes[k]), MOJOLEARN_CALL_FORM_RESULT (pass NULL: data-sized, made by the entry, or answered
 * nested; read it from the RESULT by name), MOJOLEARN_CALL_FORM_NONE (absent for these values, or the sizes another
 * output is cut by: pass NULL, nothing to read), MOJOLEARN_CALL_FORM_SCALAR (a number: its slot in `values`, in the
 * outputs' order, kept whether it exists or not). An adapter allocates by dst_forms alone: no generated "follows" fact,
 * no second call, no rule of its own on kinds, extents or nested outputs. */
#define MOJOLEARN_CALL_FORM_NONE 4
#define MOJOLEARN_CALL_FORM_SCALAR 5
int64_t mojolearn_function_call_form(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                                     const double *numbers, const int64_t *integers, const char *const *texts,
                                     const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                                     const char *const *array_keys, const int64_t *ranks,
                                     const int64_t *const *shapes, const int64_t *array_dtypes, int64_t *dst_ranks,
                                     int64_t *dst_shapes, int64_t *dst_dtypes, int64_t *dst_forms);

/* ONE CALL. dsts[k] is visible output k's buffer (dst_ranks[k], dst_shapes[k], dst_dtypes[k] as an array's; the
 * function's own dtype or any other, converted once), NULL to keep that output in the RESULT. `values` receives the
 * visible SCALAR outputs in order (n_values places; an output absent for these values keeps its place as NaN); a
 * function whose result is a result object keeps them in the RESULT as well, and may be given values NULL.
 * *result receives the RESULT handle when an output is kept (0 otherwise; result NULL: nothing is kept). ABI 11: a call
 * that leaves WARNINGS keeps a RESULT for them even when every output went into a dst (its only fields then the
 * reserved "notices" / "notice_categories": core/function_call.mojo appends them before it decides to mint), so an
 * adapter reads mojolearn_result_notice from any nonzero *result. A RESULT asked (result not NULL) carries the form
 * field "@present" (uint8, one byte per visible output in mojolearn_function_output's order, 1 exists / 0 absent for
 * these values; read by name, never enumerated) when any visible output is absent; a scalar absent keeps its place in
 * `values` as NaN. A call whose outputs all exist has no such field.
 * Lane core-audit3: a dst is described by ITS OWN rank and extents (a language's out= buffer as the caller holds it):
 * one of another element count than the output is refused in the core's words ("<fn>() out= for '<output>' holds m
 * elements; this output has n"), and a row-major one of the same count in another shape takes the output's
 * row-major words, so no adapter checks an out= count of its own. */
int64_t mojolearn_function_call(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                                const double *numbers, const int64_t *integers, const char *const *texts,
                                const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                                const char *const *array_keys, const void *const *arrays, const int64_t *ranks,
                                const int64_t *const *shapes, const int64_t *dtypes, int64_t n_dst,
                                void *const *dsts, const int64_t *dst_ranks, const int64_t *const *dst_shapes,
                                const int64_t *dst_dtypes, double *values, int64_t n_values, int64_t *result);

/* ---- RESULT handles (ABI 9): the outputs a function or a method keeps, read BY NAME ---- */

/* Field `name` of a result: *rows, *cols (0: a vector), *dtype; copied into dst (dst_bytes long; dst_dtype -1 as
 * stored, else the dtype wanted, or-ed with MOJOLEARN_LAYOUT_COLUMN_MAJOR) when dst != NULL; a buffer too short is
 * refused, nothing written. A field of rank above 2 answers its row-major flat view (rows = its first extent); read
 * with MOJOLEARN_LAYOUT_COLUMN_MAJOR in dst_dtype it is written in COLUMN-MAJOR (Fortran) order, the first axis
 * fastest (lane thin2-core: MATLAB's and Julia's N-d order; was refused). ABI 10
 * (decision (a)): a TEXT field (*dtype MOJOLEARN_DTYPE_TEXT; get_feature_names_out's names) is *rows NUL-ended UTF-8
 * values back to back and *cols its BYTE count: dst_bytes >= *cols, copied as stored (dst_dtype -1 or TEXT).
 * ABI 15 (lane parity-api): a ZERO-WIDTH field (rows x 0: MOJOLEARN_COLS_ZERO_WIDTH above) answers *rows its rows,
 * *cols MOJOLEARN_COLS_ZERO_WIDTH (never 0, which is a vector) and copies nothing; mojolearn_result_shape answers
 * rank 2 and extents (rows, 0). */
int64_t mojolearn_result_get(int64_t result, const char *name, void *dst, int64_t dst_bytes, int64_t dst_dtype,
                             int64_t *rows, int64_t *cols, int64_t *dtype);

/* Field `name`'s rank (0 .. 8) and its extents into shape[0 .. 7] (the unused ones 0). */
int64_t mojolearn_result_shape(int64_t result, const char *name, int64_t *rank, int64_t *shape);

/* The number of fields, and field `index`'s name. ABI 15 (lane adapters-thin, rows 13-15): the PUBLIC fields only, in
 * their order: a field whose name starts with '@' (the core's form words: "@form", "@handles", "@names", "@nesting",
 * "@nesting_forms", "@nesting_counts") and the notices' "notices" / "notice_categories" are left out of the count and
 * the names (each still read by name: mojolearn_result_get / _shape; the notices by mojolearn_result_notice). No
 * adapter filters a field name. */
int64_t mojolearn_result_count(int64_t result, int64_t *count);
int64_t mojolearn_result_name(int64_t result, int64_t index, char *buf, int64_t cap, int64_t *length);

/* ABI 15 (lane adapters-thin, rows 11-15): THE FORM OF A RESULT, one call: form[4] = (MOJOLEARN_RESULT_FORM_*: the form
 * the core wrote in "@form", else MOJOLEARN_RESULT_FORM_VALUE for exactly one public field of a RESULT that is not
 * nested (a nested RESULT of one field, a container of one item, is _FIELDS: its structure stands) and _FIELDS otherwise;
 * the public field count (mojolearn_result_count's); 1 when the RESULT is NESTED (it holds "@nesting": read the three
 * nesting fields by name and build the value by the grammar beside MOJOLEARN_NESTING_LIST), else 0; the bytes of the
 * public field names, each NUL-ended: the `names` buffer mojolearn_result_fields fills (audit adopt-py; was 0 reserved)).
 * VALUE: the answer is the one field itself (rank 0 a number, a rank-0 TEXT one string, MOJOLEARN_DTYPE_NONE the
 * language's none / absent, else an array); FIELDS: a mapping of the public fields by name (dotted names nested by the
 * grammar); STATE / STATES / NAMED_STATES: as mojolearn_estimator_result says; CSR: a sparse matrix. A dynamic
 * language answers the form; a typed wrapper whose return type is fixed reads its fields by name. Any thread; one read
 * of the RESULT's few names (no copy). */
int64_t mojolearn_result_form(int64_t result, int64_t *form);

/* ABI 15 (audit adopt-py, 2026-12-11; same bump, an addition: ABI 15 has not shipped): THE DIRECTORY OF A RESULT, ONE
 * call for every public field (mojolearn_result_name's order), so a k-field answer is mojolearn_result_form and this,
 * not a name, size, shape and copy call per field. words[MOJOLEARN_RESULT_FIELD_WORDS * i + j], field i:
 *   j 0       the end of its name in `names` (the byte offset just past its NUL; field 0's name starts at 0)
 *   j 1, 2    its dtype word and rank (mojolearn_result_get's *dtype, mojolearn_result_shape's *rank)
 *   j 3 .. 10 its eight extents (mojolearn_result_shape's; the unused ones 0; a zero-width field (rows, 0))
 *   j 11      the bytes a read AS STORED copies (mojolearn_result_get with dst_dtype -1: a TEXT field its NUL-ended
 *             values, else the element count times the element size)
 *   j 12      the ADDRESS of those bytes, row-major as stored (0 when there are none), readable until
 *             mojolearn_result_free: a caller copies them itself (memcpy) where it reads the field as stored, and reads
 *             any other form (another dtype, column-major, two planes) with mojolearn_result_get
 *   j 13      1 for a zero-width field (MOJOLEARN_COLS_ZERO_WIDTH), else 0
 *   j 14      (lane w8-core) THE TIME UNIT WORD of a MOJOLEARN_DTYPE_DATETIME / _TIMEDELTA field: its int64 ticks' unit,
 *             numpy's NPY_DATETIMEUNIT number (the mojolearn_strided `unit` words) in the low 8 bits and its multiplier
 *             (the `count` word, at least 1) above them (datetime64[10s]: 7 | 10 << 8); -1 for every other field. A
 *             language with a time type of that unit builds it from the ticks; one without reads the ticks as int64
 *             (mojolearn_result_get answers them as int64 for dst_dtype -1, I64 or the field's own code) and the unit
 *             word beside them
 * `names`: every public name NUL-ended back to back (mojolearn_result_form's word 3 bytes). *names_length (may be
 * NULL) is answered first, always; words and names both NULL ask it alone. n_fields below the public field count or
 * names_cap below the names' bytes is refused in words and nothing is written. The '@' form fields and the notices
 * are not listed (read them by name). Any thread (RESULT HANDLES). */
#define MOJOLEARN_RESULT_FIELD_WORDS 15
int64_t mojolearn_result_fields(int64_t result, int64_t *words, int64_t n_fields, char *names, int64_t names_cap,
                                int64_t *names_length);

/* ABI 15 (lane fields-form, 2026-12-11; same bump, an addition: ABI 15 has not shipped): A WHOLE RESULT IN ONE CALL,
 * so a small RESULT is read with ONE call after the call that minted it (was mojolearn_result_form, then
 * mojolearn_result_fields, then each '@' form field by name). form[MOJOLEARN_RESULT_READ_WORDS], always written:
 *   0 .. 3  mojolearn_result_form's four words (the answer form, the public field count P, 1 when nested, the public
 *           names' bytes)
 *   4       F, the count of the FORM FIELDS (every field whose name starts with '@': "@form", "@handles", "@names",
 *           "@nesting", "@nesting_forms", "@nesting_counts"; the notices are not listed: mojolearn_result_notice)
 *   5       the bytes of every listed name (public and form fields), each NUL-ended
 *   6       1 when the directory below was written (the read is whole), 0 when `n_fields` < P + F or `names_cap` <
 *           word 5: nothing else was written; call once more with words for P + F fields and word 5 name bytes
 *   7       0 (reserved)
 * `words` (MOJOLEARN_RESULT_FIELD_WORDS per field, as mojolearn_result_fields: name end, dtype, rank, eight extents,
 * the bytes a read as stored copies, their ADDRESS (readable until mojolearn_result_free), the zero-width mark) and
 * `names` hold fields 0 .. P-1, THE PUBLIC FIELDS in mojolearn_result_name's order, then P .. P+F-1, THE FORM FIELDS
 * in their stored order (an adapter finds "@nesting" among those by index range, never by filtering public names). A
 * caller passes a small capacity it keeps (say 16 fields and 1024 name bytes): a RESULT that fits is read whole in
 * this one call, a larger one in two. A short capacity is no refusal (return 0); NULL words or names with any capacity
 * ask the form words alone. Any thread (RESULT HANDLES); no copy of any field's bytes. */
#define MOJOLEARN_RESULT_READ_WORDS 8
int64_t mojolearn_result_read(int64_t result, int64_t *form, int64_t *words, int64_t n_fields, char *names,
                              int64_t names_cap);

/* ABI 15 (lane fields-form, 2026-12-11; same bump, additions): AN ANSWER AND ITS READ IN ONE CALL, for the two reads
 * whose answer is a small RESULT on every attribute or parameter read: mojolearn_estimator_present (an attribute's
 * whole answer) and mojolearn_estimator_get_params, each followed by mojolearn_result_read of the RESULT it wrote, so
 * a param attribute, a text attribute or get_params of a few parameters is ONE C call. Arguments: the entry's, then
 * mojolearn_result_read's (form NULL refused). A refused answer writes *result 0 and returns its refusal (nothing
 * read); an answer written: *result holds the RESULT (the caller frees it, also when the read's capacity was short:
 * form[6] 0, call mojolearn_result_read once more). Thread rules: the entry's. */
int64_t mojolearn_estimator_present_read(int64_t state, const char *name, int64_t *result, int64_t *form,
                                         int64_t *words, int64_t n_fields, char *names, int64_t names_cap);
int64_t mojolearn_estimator_get_params_read(int64_t state, int64_t deep, int64_t *result, int64_t *form,
                                            int64_t *words, int64_t n_fields, char *names, int64_t names_cap);

/* ABI 15 (thin-core audit of lane adapters-thin, its remainder 4; same bump, no signature changed): A C-ORDER COPY OF A
 * DESCRIBED ARRAY. The elements of the array `src` describes (data, dtype, rank 0 .. 8, extents, byte strides of any
 * sign) written to `dst` in C order, each element's bytes as stored (no conversion, no byte swap), the rows split
 * across the host's cores (core/array_contiguous.mojo). `dst_bytes` must hold the element count times the element size
 * of the dtype; a shorter dst, a NULL src / data / dst, a dtype with no element size or a rank outside 0 .. 8 is
 * refused in words and nothing is written. A language's own array type made from a column-major, strided or read-only
 * buffer (the Python Array.from_buffer without NumPy) calls it; no adapter walks strides. Any thread. */
int64_t mojolearn_array_contiguous(const mojolearn_strided *src, void *dst, int64_t dst_bytes);

/* ABI 15 (lane interchange, 2026-12-10; same bump, no signature changed: ABI 15 has not shipped): DLPACK AND THE
 * ARROW C DATA INTERFACE, IN AND OUT, NO COPY (core/dlpack_in.mojo, core/interchange_out.mojo, core/arrow_table_plan.mojo).
 * They are THE way a framework's array or a dataframe's columns cross the boundary; no second path is kept beside them.
 *
 * IN, DLPACK. mojolearn_dlpack_describe reads a `DLManagedTensor *` (flags 0: DLPack 0.x, the "dltensor" capsule) or a
 * `DLManagedTensorVersioned *` (MOJOLEARN_DLPACK_VERSIONED: DLPack 1.x, "dltensor_versioned"; a major version other
 * than 1 is refused) into the 22 int64 words at `descriptor`, which the caller passes where any array goes (x, y,
 * sample_weight, an array block, a function's array, a table's NUMBERS piece, a named value) with info[0] as its dtype
 * word: a HOST tensor (kDLCPU, kDLCUDAHost, kDLROCMHost) becomes a `mojolearn_strided` (info[0]
 * MOJOLEARN_LAYOUT_STRIDED: the one host admission then takes it by pointer when dense in a dtype the argument takes and
 * converts it once otherwise, the SAME BITS as the same values given as any strided array); a CUDA / ROCm tensor
 * (kDLCUDA, kDLCUDAManaged, kDLROCM) becomes a `mojolearn_device_array` (info[0] MOJOLEARN_LAYOUT_DEVICE | its dtype:
 * read device to device where a method takes device arrays, refused in words everywhere else: a device array is
 * never copied to the host by the core). info[1] is 1 when the tensor may be written in place (not READ_ONLY), info[2]
 * its rank. Refused in words: a rank above 8, a NULL shape, a negative extent, a vector type (lanes > 1), float8 /
 * float6 / float4 and opaque types, a NULL data pointer of a non-empty tensor, kDLMetal (an Apple GPU array is copied
 * to the host by its owner) and any other device. DLPack carries no byte order: elements are native. Strides count
 * elements (NULL: compact C order); the byte offset is added to data.
 * OWNERSHIP: the core NEVER takes ownership of a managed tensor; describing it and every call reading the descriptor
 * BORROW it for that call. The caller (the DLPack consumer) keeps it alive until the call returns, then calls its
 * deleter EXACTLY ONCE: itself, or through mojolearn_dlpack_free (for a language that cannot call a C function
 * pointer). Python never does: an unconsumed capsule's own destructor calls the deleter.
 *
 * IN, ARROW. An Arrow array goes as the table it is (`mojolearn_table` of MOJOLEARN_COLUMN_ARROW pieces, data the
 * `struct ArrowArray *`, aux the `struct ArrowSchema *`, one piece per chunk, MOJOLEARN_X_TABLE in the dtype word):
 * as X, y, sample_weight, an array block's entry, a function's array, a fit's keyword array. ONE null-free chunk of
 * one integer or floating column (no validity bitmap, or null_count 0) is read BY POINTER where the reader takes its
 * dtype (a one-column X of float32, int32 or int64: by the strided X rule); a FIXED-SIZE LIST "+w:N" of integers or floats (a matrix in one
 * buffer, one chunk, no null) is the rows x N strided matrix it is, by pointer where its dtype is taken. Any other
 * Arrow input is written ONCE as before (several chunks, a null: NaN in a floating column, refused in an integer or
 * boolean one; booleans, which are bits; several columns, whose buffers are apart). Strings and dictionaries: X of
 * GradientBoosting's cat_features (keys), refused in words elsewhere. Release: the core never calls `release` of a
 * table piece (borrowed for the call, as every descriptor); the caller releases each struct once after the call,
 * itself or through mojolearn_arrow_release.
 *
 * OUT. mojolearn_result_dlpack / _arrow hand a RESULT field out over its own bytes (no copy): the result's bytes stay
 * until mojolearn_result_free AND every export of it are released (the export holds the result; the handle stays
 * readable; a versioned DLPack export is READ_ONLY). mojolearn_dlpack_lend / _arrow_lend hand the caller's own array
 * (a `mojolearn_strided`) out the same way; `release` (a `void (*)(void *)`, given as a pointer) is called with
 * `context` EXACTLY ONCE, when the last export of it is released, never on a refusal (the caller still owns its array
 * then). DLPack out: kDLCPU, explicit element strides; TEXT, date-time and 4-byte logical arrays are refused (read
 * them with mojolearn_result_get). Arrow out: rank 0 / 1 a primitive array, rank 2 a fixed-size list "+w:<cols>" of
 * the rows; a TEXT field utf8 (large_utf8 past 2^31 - 1 bytes) over its own bytes; no validity bitmap; refused: rank
 * above 2, a strided lend, booleans (bits), complex, bfloat16, date-time. Every deleter / release may run on any
 * thread. No public RESULT field lives on a device: a Program run's device outputs are the caller's own device arrays,
 * written device to device.
 * LIFETIME AND THREADS (audit interchange): the holders of a result's bytes (its handle, each export) are counted with
 * one atomic word; an export takes its hold under the result store's lock, so a mojolearn_result_free on another
 * thread either comes after the hold (the bytes stay until the export's last release) or before it (the export is
 * refused: the handle is dead). Whichever holder goes last frees the bytes, once. An Arrow struct's release marks it
 * released (release NULL): releasing a released struct does nothing (the Arrow rule). A DLPack deleter frees its
 * managed tensor: DLPack lets a consumer call it exactly once, and a second call reads freed memory (as with any
 * producer). The deleters and releases are functions of this library: it must stay loaded while any export of it is
 * alive (Python never unloads it; a C caller that dlclose()s it first leaves the consumer a dangling callback). */
#define MOJOLEARN_DLPACK_VERSIONED 1
#define MOJOLEARN_DLPACK_READ_ONLY 2
#define MOJOLEARN_DLPACK_INFO_WORDS 4
int64_t mojolearn_dlpack_describe(const void *managed, int64_t flags, int64_t *descriptor, int64_t *info);
int64_t mojolearn_dlpack_free(void *managed, int64_t flags);
int64_t mojolearn_arrow_release(void *array, void *schema);
int64_t mojolearn_result_dlpack(int64_t result, const char *name, int64_t flags, int64_t *managed);
int64_t mojolearn_result_arrow(int64_t result, const char *name, void *array, void *schema);
int64_t mojolearn_dlpack_lend(const mojolearn_strided *descriptor, int64_t flags, void *release, void *context,
                              int64_t *managed);
int64_t mojolearn_arrow_lend(const mojolearn_strided *descriptor, void *release, void *context, void *array,
                             void *schema);

/* ABI 11 (THE ONE LIST row 2, audit-p3-f1b): the WARNINGS a RESULT carries (a function call's, a method's), in the
 * order Python raises them: notice `index` (0, 1, ...) into buf (UTF-8 with its NUL; the text buffer protocol: *length
 * first, always; a buffer too short refused, nothing written; buf NULL asks the length) and *category
 * (MOJOLEARN_NOTICE_CATEGORY_USER 1 UserWarning, _RUNTIME 2 RuntimeWarning, _UNDEFINED_METRIC 3 UndefinedMetricWarning;
 * the full list in mojolearn_estimators.h).
 * PAST THE END (index >= the notice count, or a RESULT with no warning) answers *category -1 and *length 0 and returns
 * 0: an adapter reads 0, 1, ... until *category is -1 and raises each as its language's warning. A negative index is
 * refused. It reads the RESULT's fields "notices" (TEXT, one value per warning) and "notice_categories" (int64); no
 * other field may carry those names. category, length may be NULL. A read: any thread (RESULT HANDLES). */
int64_t mojolearn_result_notice(int64_t result, int64_t index, int64_t *category, char *buf, int64_t cap,
                                int64_t *length);

/* Free a result; 0 and a result already freed are nothing to free (a freed handle is refused by every read). */
int64_t mojolearn_result_free(int64_t result);

/* ABI 12: THE DIGEST OF A RESULT (core/member_digest.mojo `result_digest_hex`): 64 lowercase hex digits over the RESULT's
 * fields in name order (byte order; the notice fields "notices" / "notice_categories" excepted), each its dtype word, its
 * extents and its bytes, under `name` (the function's path: "metrics.r2_score"), by the format of the fitted digest
 * (mojolearn_member_digest), into buf by the text buffer protocol (*length first; buf NULL asks the length; a short buffer
 * refused, nothing written). The core verify's function lanes take the same digest, with the call's visible SCALAR
 * outputs (handed back in `values`, not kept) as rank-0 float64 fields beside the RESULT's: for a function whose outputs
 * are all arrays, or whose result is a result object (its scalars are RESULT fields), the two are one digest. name may
 * NOT be NULL; length may be NULL. A read: any thread. */
int64_t mojolearn_result_digest(int64_t result, const char *name, char *buf, int64_t cap, int64_t *length);

/* ---- THE CORE VERIFY (ABI 12, lane CORE-VERIFY; core/core_verify.mojo) ------------------------------------------------
 *
 * The verify of this library's bits, INSIDE the core. ONE LANE per served estimator (its conformance case: the schema's
 * tiny fixture, made by name with the case's construct values and fitted exactly as capi/tests/capi_smoke.c replays it)
 * and one per public function with a succeeding conformance case (called with that case's values and arrays). Each
 * lane's digest is the CORE'S digest (mojolearn_member_digest's `digest_`; mojolearn_result_digest for a function), and is
 * compared with the lane's ONE recorded reference: in identical mode the same digest is expected on every column (CPU,
 * Metal, sm_80, sm_89, gfx942), never one per vendor. A lane with no reference is OWED, never a pass. The references are
 * compiled into the library (core/verify_table.mojo, written by tools/ops/gen_verify_table.py, recorded from the CPU
 * column's report by its --record). A fast library refuses the verify (fast promises no identical bits).
 *
 * IT CAN FAIL: MOJOLEARN_VERIFY_FLAG_TAMPER changes the lane's first input word by one unit in its last place (the raw
 * little-endian word + 1) and reports the lane DIFFERS unless its digest misses the change (compared with the reference,
 * or, while it is OWED, with this run's untampered digest).
 *
 * THREADS: the verify makes, fits and frees its own states and calls functions; hold the process-wide adapter lock for
 * mojolearn_verify_run (as for any call of a kind without MOJOLEARN_GIL_FREE). Inside, the lanes of GIL_FREE kinds run
 * over the host's cores and every other lane on the calling thread; on a GPU column the core's device lock serializes the
 * device work. mojolearn_verify_count / _name / _find / _coverage read tables built into the library: any thread. */
#define MOJOLEARN_VERIFY_ALL -1
#define MOJOLEARN_VERIFY_FLAG_TAMPER 1
#define MOJOLEARN_VERIFY_KIND_ESTIMATOR 0
#define MOJOLEARN_VERIFY_KIND_FUNCTION 1
#define MOJOLEARN_VERIFY_OUTCOME_MATCHED 0
#define MOJOLEARN_VERIFY_OUTCOME_DIFFERS 1
#define MOJOLEARN_VERIFY_OUTCOME_OWED 2
#define MOJOLEARN_VERIFY_OUTCOME_REFUSED 3
#define MOJOLEARN_VERIFY_OUTCOME_NOT_ON_COLUMN 4
/* two runs of the lane on this column gave two digests (a selected run's repeats: the verify_lanes function) */
#define MOJOLEARN_VERIFY_OUTCOME_UNSTABLE 5

/* The number of lanes (estimator lanes 0 .. e - 1 first, then function lanes). */
int64_t mojolearn_verify_count(void);

/* Lane `lane`'s name (an estimator's class name, a function's path) by the text buffer protocol (*length first; buf NULL
 * asks the length; a short buffer refused, nothing written) and its MOJOLEARN_VERIFY_KIND_* into *kind. A lane outside
 * 0 .. count - 1 is refused (return 2). buf, length, kind may be NULL. */
int64_t mojolearn_verify_name(int64_t lane, char *buf, int64_t cap, int64_t *length, int64_t *kind);

/* The lane named `name` into *lane; an unknown name is refused in words (return 1). name, lane may NOT be NULL. */
int64_t mojolearn_verify_find(const char *name, int64_t *lane);

/* RUN THE VERIFY: lane `lane` (MOJOLEARN_VERIFY_ALL: every lane) with `flags` 0 or MOJOLEARN_VERIFY_FLAG_TAMPER. The
 * report into *result, a RESULT handle (free it with mojolearn_result_free), ONE ROW PER LANE RUN, in lane order:
 *   "lane"      TEXT   the lane's name
 *   "kind"      int64  MOJOLEARN_VERIFY_KIND_*
 *   "outcome"   int64  MOJOLEARN_VERIFY_OUTCOME_*: MATCHED (the reference), DIFFERS (a FAIL), OWED (no reference yet),
 *                      REFUSED (the lane did not reach a digest: a FAIL, its words in "text"), NOT_ON_COLUMN (kernels on
 *                      a GPU column only, and this is the CPU)
 *   "digest"    TEXT   the digest the lane got ("" none)
 *   "expected"  TEXT   the reference ("" OWED; under a tamper with no reference, this run's untampered digest)
 *   "text"      TEXT   the refusal's or the note's words ("" none)
 * A lane's own refusal is its row (return 0); the run is refused (return 1) for a fast library, a verify table of another
 * schema than the library's, a lane outside 0 .. count - 1 or another flag. result may NOT be NULL. */
int64_t mojolearn_verify_run(int64_t lane, int64_t flags, int64_t *result);

/* THE COVERAGE LISTING into *result, a RESULT handle: one row per estimator and per function of the manifest:
 * "name" (TEXT), "kind" (MOJOLEARN_VERIFY_KIND_*), "lane", "fixture", "digest", "reference" (int64 1 / 0: it has a verify
 * lane, a conformance fixture or succeeding case, a defined digest, a recorded reference) and "why" (TEXT: why it has no
 * lane; "" when it has one). result may NOT be NULL. */
int64_t mojolearn_verify_coverage(int64_t *result);

/* ---- lane thin7-core (wave 6, appended) */

/* ASSIGN A FITTED ATTRIBUTE: `rows` x `cols` dense values of `dtype` (MOJOLEARN_DTYPE_F32 / _F64 / _I32 / _I64, row-major,
 * or-ed with MOJOLEARN_LAYOUT_COLUMN_MAJOR for column-major) at `src`, or `src` a mojolearn_strided descriptor with
 * MOJOLEARN_LAYOUT_STRIDED in `dtype` (rows, cols then read from it); the attribute's current shape, into the fitted
 * `state` (IncrementalPCA.components_, KernelPCA.eigenvectors_: the next call uses them). Only an attribute the
 * manifest marks "assignable"; any other is refused in AttributeError's words, a shape in ValueError's, a dtype in
 * TypeError's. The values are converted once and copied (src is not kept). estimator, attribute and src may NOT be
 * NULL. */
int64_t mojolearn_estimator_set_attribute(const char *estimator, int64_t state, const char *attribute, const void *src,
                                          int64_t rows, int64_t cols, int64_t dtype);

/* mojolearn_estimator_attribute_item with the item's PRESENTED SHAPE, decided by the core for every language: *rank -1
 * None (*dtype MOJOLEARN_DTYPE_NONE, nothing copied), 0 one integer, else its extents in extents[0 .. 7] (the rest 0):
 * the shape the manifest's "item_shapes_from" list holds for this item (a CNN's weights), else [cols] for a single-row
 * item and [rows, cols] otherwise (a TEXT item's NUL-ended values as stored). The elements are copied row-major. Every
 * other argument as mojolearn_estimator_attribute_item; rank and extents (8 int64) may NOT be NULL. */
int64_t mojolearn_estimator_attribute_item_shaped(const char *estimator, int64_t state, const char *attribute,
                                                  int64_t item, void *dst, int64_t dst_bytes, int64_t dst_dtype,
                                                  int64_t *rows, int64_t *cols, int64_t *dtype, int64_t *rank,
                                                  int64_t *extents);

/* THE SHAPE OF get_params()[key], decided by the core for every language: *rank 0 a scalar / text / estimator, 1 a
 * numbers / integers / texts value or a vector array (extents[0] its count), 2 a matrix array (extents[0..1] rows, cols;
 * its elements row-major as mojolearn_estimator_get_param_items gives them); *container 1 a tuple, 2 a list for a
 * sequence value (the parameter's stated type), 0 otherwise. extents holds 2 int64; no pointer may be NULL. */
int64_t mojolearn_estimator_get_param_shape(int64_t state, const char *key, int64_t *rank, int64_t *extents,
                                            int64_t *container);

/* get_params()[key] OF A NESTED VALUE (a param_grid, param groups: anything given as MOJOLEARN_VALUE_TREE; its
 * mojolearn_estimator_get_param kind is MOJOLEARN_VALUE_TREE), whole, in the TREE form a caller sends: *n_nodes n,
 * words[0 .. 2n) the node words, doubles[0 .. n) the node numbers, the n NUL-ended texts back to back into texts_buf
 * (*texts_length their bytes, NULs counted). words, doubles and texts_buf may be NULL to size first; a texts_buf
 * shorter than the texts is refused and nothing is written into it. A DICT value (lane core9) is answered in the same
 * form: a MOJOLEARN_TREE_DICT node of its entries, each a key node (TEXT; a whole numeric key an INT, else FLOAT) then
 * its value node (TEXT for a value given as text, else FLOAT), so no adapter tells a text value from a number by NaN.
 * Any other value is refused in words. */
int64_t mojolearn_estimator_get_param_tree(int64_t state, const char *key, int64_t *n_nodes, int64_t *words,
                                           double *doubles, char *texts_buf, int64_t texts_cap,
                                           int64_t *texts_length);

#ifdef __cplusplus
}
#endif

#include "mojolearn_estimators.h"

#endif /* MOJOLEARN_CORE_H */

# Scientific computations compose: the matrix, the one format, the mechanism, the work that follows

Lane w877, 2026-12-25 (OPEN_WORK_0.9.2.md section E0). Andrew: "lets do it in this release just do everything now ...
we should refactor to put things into the composition format so we do not have code bloat".

State of this document's code: **written, not compiled, not run.** Branch `lane/w877`. The tables beside it are in
`~/mojolearn-evidence/w877/` (`matrix.tsv`, `costs.tsv`, `units-to-build.txt`).

The goal. A researcher chains scientific functions with each other and with neural network operations (signal ->
Butterworth filter -> FFT -> power spectrum -> peaks -> curve fit -> statistics; a network whose loss is a
distribution's log density), the whole computation runs in compiled Mojo with no callback into a language, an
intermediate is reused without a copy between the nodes that can share it, the bits are those of the single calls,
every language reaches it through the same generated C interface, and it is saved from one language and run from
another.

## The seven requirements

**The seven requirements (Andrew, 2026-12-25: "What I would insist on now"). Every lane of this programme and every
later change is judged against them; a report says, for each, how the change meets it.**

1. One implementation of each mathematical operation.
2. Standalone functions and composed functions use the same underlying kernels.
3. Ordinary standalone calls incur no additional graph overhead.
4. Intermediate results remain on the device wherever possible.
5. Composition is available through the common C ABI.
6. Every future operation is designed to participate in composition from its introduction.
7. Remove redundant infrastructure as the migration progresses.

## (a) The capability matrix

One row per module, in `~/mojolearn-evidence/w877/matrix.tsv`, with the commands that produced each number.

**How all 4,491 functions were covered.** The generated index `src/core/function_schema_table.mojo` has one line
`comptime FUNCTION_INDEX_<PATH> = k` per public function; `rg -c` counts 4,491 of them, which is
`FUNCTION_SCHEMA_COUNT`. The rows partition those lines by their first word (112 words: 44 rows, and one last row for
the 68 small words that hold 102 functions). The other columns are counts of schema keys over the 463 files of
`src/core/schema/functions/` grouped by the file's module. Nothing was sampled by hand. Four columns are the same for
every row and were read from the code:

| question | answer for every function today |
|---|---|
| takes a resident handle? | No. `core/function_call.mojo` admits caller arrays (borrowed, strided, a table, sparse parts, a DLPack tensor). A device tensor is taken only by an array marked `device_write` (nn.init, clip_grad_norm_, an `out=`) and, since lane w880, `device_read` (the input of `mojolearn.fft`'s 30 transforms and shifts; its other 5 functions take no array). |
| what do two chained calls cost? | Call 1 allocates each output once and moves it into its RESULT. The adapter copies each field once into a language array (or holds it in place through DLPack / Arrow). Call 2 borrows that array, or casts it once when its entry takes another width. On a GPU library each call uploads what it reads and downloads what it answers. |
| differentiable? | No function is. The Session's own operations are (tape kernels). |
| result kinds | Arrays and scalars (1,451 float64 outputs, 513 float32, 269 int64, 92 uint8, 81 int32, 95 complex, 298 whose dtype the entry decides), 54 text outputs, 92 result objects (in 16 modules), 3 state outputs, sparse parts in 12 modules. |

The largest rows:

| module | functions | arrays given as float32 / float64 | where the body runs | answers |
|---|---|---|---|---|
| stats | 2,808 | 70 / 405 | the distributions (three shared entries) name a device body; most tests and estimators are host float64 | float64; 41 result objects |
| special | 322 | 216 / 67 | 14 of 15 schema files name a device body | the argument's width |
| signal | 234 | 59 / 121 | 11 of 12 | float32 signals, float64 designs, int64 peaks |
| linalg | 107 | 107 / 1 | 4 of 4 | float32 |
| interpolate | 101 | 0 / 124 | 9 of 10 | float64 |
| metrics | 100 | 180 / 2 | 2 of 4 | float64 scores |
| ndimage | 74 | 48 / 9 | host entry | the input's width, int64 labels |
| optimize | 67 | 82 / 21 | 6 of 9; 15 take a user program | float32 x, text messages |
| sparse | 61 | 27 / 0 | 4 of 5 | sparse parts |
| spatial | 53 | 26 / 21 | 6 of 7 | float64 distances |
| cluster, integrate, fft, utils, astro | 46, 40, 35, 29, 28 | see the table | see the table | see the table |

What the matrix says about the design: no function takes a handle, more than half of the outputs are float64 while a
session tensor is float32, and where a body runs is already told in one form of words (`core/host_ran.mojo`). So the
format has to carry a function's answer in the function's own width beside the tensor, must not add a second
admission to 4,491 entries, and must read where a call ran from the call.

## (b) The one format

**A function call is one operation of the existing Session, and so one node of the existing captured Program.**
`Session.function(function, arguments, *inputs)`:

```python
s = ml.ops.Session()
x = s.tensor(signal)
sos = s.function("signal.butter", {"N": 4, "Wn": 0.2, "output": "sos"})[0]
y = s.function("signal.sosfilt", {"sos": {"@input": 0}, "x": {"@input": 1}}, sos, x)[0]
spec = s.function("fft.rfft", {"x": {"@input": 0}}, y)[0]        # complex64: a float32 tensor (..., 2)
power = s.sum(s.square(spec), dim=-1)                            # the session's own operations
peaks = s.function("signal.find_peaks", {"x": {"@input": 0}}, power)[0]
```

Nothing new at the top level: the function is named by its reference's path, its arguments by their reference names,
a tensor argument by `{"@input": i}` (the marker form the single-cell workflow already uses for `{"@object": i}`), and
an argument that is an object of the library by `{"@make": "UserObjective", "program": path}`. Two more methods read
the node back: `function_value(h)` (the answer in the function's own width) and `function_report(fields=None)` (what
each node did).

How each requirement is met:

1. **How a function call becomes a node.** Operation code 310, `OPS_FUNCTION` (`src/autograd/function_node.mojo`),
   on the no-match path of the session's dispatch. Its integer words are the function's path and the JSON text of
   its arguments, with a key (FNV-1a, the custom operation's form). `OPS_FUNCTION_OUTPUT` (311) answers one more
   output of the same call. The session's log, `capture`, a Program's replay, `save` and `load_program` handle them
   as every operation: no second graph, no second saved form, no new record field (`PROGRAM_MAX_CODE` is 311).

2. **How a handle is admitted, once, for every function.** The node calls the function through the library's own C
   function, `mojolearn_function_call`, by the published entries of `core/verify_c.mojo` (the seam the single-cell
   workflow and the estimators' function forms use from inside a unit). So the admission is
   `core/function_call.mojo`'s, unchanged, for all 4,491 functions at once: there is no second admission and no
   entry was edited. What the node hands that admission is a VIEW: the address, dtype and extents of the input.
   An entry's `FnArray` is built from it exactly as from a caller's array.

3. **Widths, and a host and a device store under one handle.** The handle is the session's tensor handle. Beside a
   function's output tensor the session keeps the field of the call's RESULT it was made from
   (`core/result_store.mojo`, which already holds host fields of every dtype and device fields), for the life of the
   graph. A later function node given that tensor is lent the FIELD (float64, int64, complex128 as the function
   answered it: a view, no copy, no cast). A session operation given it reads the tensor: float32 words, int32 words
   for integers, and a last axis of 2 for complex values. `function_value(h)` reads the field back.

4. **How a RESULT stays resident and is named by the next node.** The RESULT's handle is held in the node's record
   (`FnRecord`), found from the tensor's slot and handle generation (`FnNodes.record_of`). A freed tensor's slot,
   taken by another tensor, does not find the old field (the generation differs). The RESULTs of a graph are released by
   Session.reset, when a program's next run begins, or when the session closes. A
   tensor that views a field never outlives it.

5. **Transfers, truthfully.** On a CPU library a float32, complex64 or int32 field IS the tensor's storage (a tape
   leaf over the field's bytes: no copy in either direction), and a host tensor's words are lent to a function by
   address. On a GPU library the same holds on the device for a function that reads its array there (its schema's
   `device_read`, lane w880; today `mojolearn.fft`): the tensor's words are lent where they lie, and the answer, a RESULT
   device field, IS the tensor's storage. Every other width, and a host answer on a GPU library, is a lazy leaf of the
   tape (`Tape.lazy_leaf`, lane w878): its one cast or upload is made when a session operation first reads it, and never
   when only functions do. A function that reads the host downloads a device tensor once per call. Each transfer is
   written in the node's record: per input `field`, `tensor` or `download`; per output `alias`, `upload`, `cast`, `field` (no operation has read it)
   or `none`; and `copies`, `uploads`, `downloads`. Nothing is silent. An answer of no element is a tensor of length
   0: numpy, function_value, shape and a later function take it, a session operation that reads values refuses it.

6. **A CPU-bodied node between device nodes.** The record's `ran` is `cpu` or `gpu`, read from the call itself: a CPU
   library runs every call on the CPU; a GPU library ran it on the GPU unless the function has no kernel on that
   column or the call raised the library's own "ran on the CPU for this GPU request" warning
   (`core/host_ran.mojo`), whose text is the record's `why`. `Session.function` also carries the function's warnings
   on its own answer, so a GPU request served on the CPU is never dropped. The one transfer is the download before
   the call and the upload after it, counted in the record.

7. **Ordinary single calls pay nothing.** `core/function_call.mojo`, every function entry, `free`, `backward` of a graph
   without a custom operation and every existing operation are unchanged. The two operation codes and the three method
   numbers sit after every existing test. The library's own C entries are published at the handshake, so a construction
   pays nothing. The public `Session.reset` and a backward over a custom operation pay one length test each, a
   materialized `permute` view one compare beside its copy launch. Per site: `~/mojolearn-evidence/w877/costs.tsv`,
   `~/mojolearn-evidence/w878/costs.tsv`.

8. **Identity.** The node is the single call, so its bits are the call's on every column. Proved by
   `src/capi/tests/member_cases_w877.json` (`w877_function_node_is_the_single_call`,
   `w877_function_node_keeps_float64`: `same_as` with tolerance 0 against a plain function call of the same array).

9. **The saved program and every language.** The node's words are the program's words, so a saved program carries
   function nodes, and any adapter that has `Session` and `Program` has them: the three methods are rows of
   `src/core/schema/nn_session.json`, generated into every language; no adapter has logic for them. An argument that
   is an object travels as its construction (`{"@make": ...}`), never as a handle.

10. **Backward.** A rule table keyed by the function's path (`src/autograd/function_rules.mojo`). A rule is the
    vector-Jacobian product written as a program of session operations, carried by the mechanism that differentiates
    a user's operation (the custom operation of `nn_cbw.mojo`): no new tape tag, no new rule set, no branch in any
    backward entry. In a recording session, when an input requires a gradient and the output holds float values, the
    output passes through one custom operation whose backward is the rule. Where the table has none the output is
    listed, and a backward whose loss depends on it through a differentiable input is refused, naming the function,
    before any gradient is written; a function used as a constant, or not used, refuses nothing. Rules today:
    `special.logsumexp` (axis None or one axis), and by lane w881 the elementwise special functions, softmax and
    log_softmax, and the six functions of every continuous distribution (part (d) T4), over arrays that broadcast. A
    further output of a function (airy's derivative, ellipj's cn) reaches the function's rule as its first does. A
    rule may serve some arguments only: a gradient with respect to another is refused, and the refusal lists the
    served ones. A rule's program may hold function nodes; Session.function_report lists those of the last rule run
    beside the graph's own, with where they ran.

    `special.logsumexp` (axis None or one axis), `stats.norm.logpdf` (x, loc, scale of one shape), and lane w882's
    three groups (linear algebra, the linear transforms and filters, the summary statistics: T4 below), written with
    `src/autograd/function_rule_kit.mojo`. A rule is asked for the output it differentiates (every output of `svd`,
    `slogdet`, `describe`) and for the inputs that need a gradient. A derivative that exists under a condition on the
    numbers has a GUARD: one value computed with the graph and read by a backward that needs the derivative, which is
    then refused in words before any gradient is written.

11. **The split units.** The session (unit nnrt) imports no function table and no entry of another unit: the call
    goes to the front's exported function, whose route reaches the function's unit through the existing resolver and
    seams. Two entries were added to the published table (`mojolearn_function_describe`, `_output`: what a node asks
    of its function once), and the front publishes the table at the handshake (`mojolearn_core_abi_version`), which
    every adapter calls first and a library opened beside another is asked.

Limits of the format as written, each a task of part (d): outside `mojolearn.fft` a device tensor is downloaded for a
function even when the function's body runs on the device, and its answer uploaded when an operation reads it (T2, groups
2 to 5). A saved program's shapes are fixed, so a replay whose function answers another number of elements than at
capture is refused in words; `run(dynamic_shapes=True)` serves it.

## (c) What the format makes unnecessary

Deleted in this lane:

- The single-cell workflow's private JSON-argument reader (`_json_value`, `_is_integer_token`, `_number` in
  `src/formats/single_cell_exec.mojo`): moved unchanged to `src/core/json_schema_value.mojo`, the one body both
  executors read their arguments with.
- Lane w884: the three builders of the C array block and the recipe runner's private argument reader (part (d), T8).

Not deleted, with the reason (nothing else was identified as removable without a measurement or Andrew's decision,
because the format adds a route and replaces no kernel):

| mechanism | why it is a candidate | what decides it |
|---|---|---|
| The Session's own `fft`, `ifft`, `rfft`, `irfft`, `logsumexp`, `lgamma`, `digamma` operations beside the functions of the same name | two public ways to the same mathematics | Two names, one body and one derivative (lane w886, part (e)): the forward kernels are shared, and the functions' rules run the tape's own adjoint kernels. Removing a public name is a product decision; nothing else is left to delete. |
| The adapters' own chaining of function results through language arrays | a copy per field per call | Nothing to delete in the core; the user guide points to `Session.function` once the mechanism has run (T10). |
| `usermodel/` (the evaluator of a UserObjective's program) | a second runner of captured programs | It evaluates one data point with forward derivatives on the optimizer's device, which the session's replay does not; it stays. It must refuse a program that holds a function node in words (T5). |

## (d) What follows: exact tasks

Each is sized for one lane, names its files, the one test that decides it and what it must not touch. Order: the
orchestrator's first compile of T1's result gates every other; T2 and T4 in parallel after it; the rest in any order.

**T1. Audit and fix of lane w877: done by lane w878 (2026-12-25), T3 and T6 with it; written, not compiled, not run.**
Findings: `~/mojolearn-evidence/w878/audit.tsv`. Decided by: the eight member cases `w877_*` and the thirteen verify
lanes `identity.w877.*` on the CPU column. What it settled, each from the code:
- The published entries' address cycles: the C root publishes them at the handshake, never inside an entry that is
  itself published.
- `inputs` as a tensor list with `"none": true` is a form the generator serves (`tensor_kind_texts`; five other rows
  use it); a call given no tensor hands None or an empty list, and both are read as no input.
- The host executor runs a launch before it returns and a device upload stages its source at once, so a RESULT may be
  released after its tape was reset with nothing to wait for.
- The device-work lock and the process lock are re-entrant on the owning thread, taken in the same order by a member
  call and by the function call inside it; the node takes no lock of its own.
- `find_peaks`, `sosfilt` (`sos`) and `watershed_ift` take a float32 array: a row that casts and names no `cast_from`
  casts from float32, float64, int32 and int64, and float32 to float64 is exact. An earlier function's float64 answer
  is lent as float64.
- A backward that needs a missing derivative is refused before it writes a gradient, for the first output and for the
  further ones (which were constants without a word when the first output was integers).
- A Program's int32 output (`find_peaks`' peaks, an int32 argmax) is answered, described and saved as int32.

**T2. Device residency (C2): a function reads a device tensor and answers a device field.** The shared half and group (1),
fft: **done by lane w880 (2026-12-25); written, not compiled, not run.** Groups (2) to (5) remain, one lane each, by the
recipe below. Decided by: `w877_function_report_column_facts` (a chain of two fft functions: no conversion, upload or
download on any library), `member_cases_w880.json` (each node's bits are the single call's), the verify tests
`identity.w880.device-chain`, `-device-chain-transfers`, `-device-reset`, and `device_out_check.mojo`
`test_a_lent_array_is_answered_where_it_lies`.

What the shared half is, each piece once:

| piece | where |
|---|---|
| the schema key `"device_read": ["F32", "C64"]`, the dtypes the entry reads in device memory | `tools/ops/gen_function_schema.py` (it refuses the key on an array the entry writes, without a `dtype_pack`, with a `finite_text`, or on a function with no gpu), `FunctionArraySpec.device_read` |
| the admission: the array's address stays device memory and its dtype word carries `DEVICE_ARRAY_BIT` | `src/core/function_call.mojo` `_device_views`, on the word test `device_write` already made |
| the session asks once per node, per array argument | `capi` `_function_reads_inside` (published to the session, no export), `core/verify_c.mojo` `verify_c_function_reads`, `FnPlan.device_reads` |
| the lend: a branch of the one way an input reaches a function, so a tensor, an item of a list and a part of a sparse matrix take it alike; the adoption of the answer (each output, each part of one), its release after the queue drained | `src/autograd/ops_api.mojo` `_function_lend`, `_function_tensor`, `src/autograd/function_lend.mojo`, `DeviceExec.adopt` / `disown`, `FnNodes._release` |
| the answer an entry makes in device memory, owned until the RESULT takes it | `src/core/device_result.mojo` `DeviceAnswer` |
| the one queue a lent array is read on | `src/core/session_context.mojo` `sequence_ctx` (moved from `sequence/`, so an entry in `core/` may import it) |

A caller's own CUDA / ROCm tensor takes the same way in (it was refused where a function only reads): the RESULT field
is then on the device, handed out by `mojolearn_result_dlpack`. The Python adapter still gives a function the host copy of
a framework's tensor and moves the answer back. On Apple no caller can lend an array, and a session's chain stays on the
GPU by the library's own lend (`DEVICE_ARRAY_OWN`). An array in a dtype outside `device_read` (an int32 tensor given to
`fft.fft`) is downloaded by the session, as before, and refused in words from a caller. Not exercised by group (1): a
float64 device answer read by a session operation, cast on the device (`cast_resident`), is judged by the native check
only until group (2) answers one.

THE RECIPE, per group. In this order, in the group's own files:

1. **Schema.** On each array the device body reads, add `"device_read": [...]` with the dtypes that body takes WITHOUT a
   cast (a subset of `dtypes`). An array without a `dtype_pack` gets one: the next free int of its entry's request (raise
   the entry's `*_INTS` and the schema's `"ints"` together). An array with a `finite_text` first moves that test into the
   entry: the host scan for a host array, and for a lent one the family's kernel raising a word read back with its wait.
   An array read on the host for a number or a shape (a scale, a knot count) is not marked.
   An ARRAY LIST carries each item's word in its table. A SPARSE array's list names the dtypes of its values and, beside
   them, the integer dtypes of its index parts; the entry finds the device bit in each part's own dtype word of the
   descriptor and reads every part by its word (a session lends each part by itself, so one may lie on the host).
2. **The entry's words.** Where the entry reads the array's dtype word, `on_device(word)` is the lent case and
   `word & ~DEVICE_ARRAY_BIT` the dtype (`core/device_write.mojo`). Read once, at admission.
3. **The context.** The device run takes its context from one place: `sequence_ctx()` when any array is lent, else the
   `process_ctx[...]` it has (`fft_program_ctx` is the model). Every buffer, table and pool of the run follows it: a
   cache keyed by `ctx_cache_key(ctx)` is right as it is; one that is not keyed by the context gets that key first.
4. **The input.** Where the run uploads the array, take a view of the lent words instead (`fft_input_words`): a
   non-owning `DeviceBuffer` on the run's context. No kernel changes. A run that WRITES its input buffer copies it on the
   device first; a session's tensor is never written.
5. **The answer.** When an array is lent and no `out` is given: `var answer = DeviceAnswer(ctx, nbytes)`, the last launch
   writes at `answer.address`, then on that queue the publishing pass for a float answer (`device_nan_words`, by its width,
   under `comptime if NAN_CANON_ON`), ONE `ctx.synchronize()`, then the field: `fields.fields.append(answer.field(name,
   dtype, shape))` for an `FnResult`, or appended to the list the entry mints. `nbytes` is the field's bytes rounded up to
   whole words. A second output is a second `DeviceAnswer`; a scalar output stays a host value. With `out` given,
   `land_words` serves a host and a device `out` as today. The buffers the launches read are named after the wait.
6. **The host column** compiles none of it: the lent branch sits under `comptime if DEVICE` (or `not
   MEMBER_ROUTE_COLUMN_HOST`). The host body, the host route and the kernels are not edited.
7. **Tests.** `src/core/schema/verify_lanes.d/composition_<lane>.json`: one lane chaining two functions of the group with
   the answer by hand, and one whose `function_report` text states `copies`, `uploads`, `downloads` (copy
   `identity.w880.device-chain-transfers`); `src/capi/tests/member_cases_<lane>.json`: the chain beside the plain calls,
   `same_as` (copy `w880_device_chain_is_the_single_calls`). Fault arms: `w880-nothing-lent` and `w880-lent-one-word-on`
   gain the new lanes in their row; a new arm only for a new kernel.
8. **Report** one cost row per changed function: a host array pays one bit test per array, once per call.

The groups, with what each touches:

- **(2) special and the distributions.** Schemas `special*.json`, `stats*.json` of the tables below; operands F32 and F64.
  `core/tails_request.mojo` `_bytes_up` gains the lent case (a view when the operand's word says so), which serves
  `core/special_tails_device.mojo` (`_device_special`, `device_dist_family`), `core/special_group_run.mojo`
  (`_device_run_group`), `core/special_elem_entry.mojo` (`_device_run`) and `core/stats_dist_device.mojo` (`_device_run`)
  at once; `core/special_fn_entry.mojo` `_run_device` has its own two copies up. The answers: `land_words` already writes
  device memory, so `r.alloc(k, shape)` becomes a `DeviceAnswer` where an operand is lent, and its address goes with
  `DEVICE_ARRAY_BIT` in the word `land_words` reads (it publishes too: no second pass). An operand given as one number
  stays a host word beside a lent one. An operand is read in whole 64-bit words: a lent float32 tensor of an odd count is
  read by its own count, never the rounded one. Entries: `mojolearn.special.functions.v1`, `.elementwise.v1`,
  `.tails.v1`, `.lse.v1` (`core/lse_fn_entry.mojo`), `mojolearn.stats.distributions.v1`
  (`core/stats_dist_entry.mojo`). `mojolearn.stats.objects.v1` (`core/dist_law_entry.mojo`) takes its state from the host
  and is marked only where its x goes to the same runs. Apple: a float64 operand is already words there. Test chain:
  `special.expit` then `special.logit` (gives x back), float32 and float64; and `stats.norm.cdf` then `stats.norm.ppf`,
  which also judges the float64 device answer read by a session operation (`copies` 1, `uploads` 0).
- **(3) signal.** `signal/fn_entry.mojo`, `extra_fn_entry.mojo`, `more_fn_entry.mojo`, `samples_fn_entry.mojo`,
  `systems_fn_entry.mojo`; the uploads are `signal/device/sig_device.mojo` line 713 (the one float32 upload helper) and
  the downloads the `transfer_download_f32_into[_SIG_POOL]` ends of its runs, the context line 719 (`sig_run_device`);
  `signal/device/spectral_entry_device.mojo` and `cross_entry_device.mojo` have their own context lines. The program words
  (`SigProgram`) carry the two device bits as `x_fft/fft_plan.mojo`'s do. The signal array only; the coefficients (`sos`,
  `b`, `a`, a window) are small host arrays the design code reads and stay on the host. `signal_cross.json` and
  `signal_spectral.json` have finite rules (step 1). Not marked: the designs (`signal_filters.json`) and `find_peaks`,
  whose bodies are the host's. Test chain: `signal.sosfilt` then `signal.sosfilt` on a moving average.
- **(4) linalg.** `gemm/linalg_fn_entry.mojo` reaches its device bodies through the route's companions;
  `gemm/linalg_dev_arrays.mojo` holds arrays on the device between two of them and is the place a lent matrix enters as
  one; `gemm/linalg_native.mojo` the context lines; `x_decomp/fn_entry.mojo`, `decomposition/matrix_fn_entry.mojo`,
  `structured_fn_entry.mojo`, `tridiag_fn_entry.mojo`, `eig_general_fn_entry.mojo`. Matrices are float32. A factorization
  that works in place copies the lent matrix on the device first (step 4). `check_finite` is a rule of the entry: for a
  lent matrix it is a kernel's raised word (step 1). An `overwrite_a` never overwrites a session's tensor. Test chain:
  `linalg.solve` then `linalg.matmul` with the matrix (gives b back).
- **(5) metrics and spatial distances.** `spatial/distance_fn_entry.mojo`: `_up` gains the lent case, `_dist_ctx` the
  context, and `land_words` at the end of its run writes the `DeviceAnswer`; `spatial/points_fn_entry.mojo` the same;
  `metrics/metrics_fn_entry.mojo` for the pairwise tables (`metrics_pairwise*.json`). The scores of `metrics.json` answer
  one number, which is a host value: their arrays are marked, and only the download goes. `metrics.json`,
  `spatial_kdtree.json` and `spatial_geometry.json` have finite rules (step 1). The operands are float32 words (`_up`), the
  distances float64. Test chain: `fft.dct` of a 2 x 2 matrix, whose float32 device answer is given to
  `spatial.distance.cdist` as both operands; a session operation then reads the float64 distances (`copies` 1, `uploads` 0,
  `downloads` 0).

Must not touch: a family's host body, or any entry of another group.

**T3. Widths in session operations (C1): done (lane w878).** The tensor of a function's answer is a lazy leaf
(`autograd/tape.mojo` `lazy_leaf`): one more pending node, so its one cast is made by the first operation that reads it
and no reader pays a test. Decided by: `identity.w877.composition-copies` (no conversion when only functions read) and
`identity.w877.composition-copy-at-first-read` (one, however many operations read).

**T4. Gradient rules (C3), one lane per group**, each adding its paths to `fn_rule_find` and its programs to
`fn_rule_programs` in `src/autograd/function_rules.mojo`, with one verify lane per rule whose gradient is derived by
hand: (r1) special elementwise (erf, erfc, gammaln, digamma, expit, logit, xlogy); (r2) the location-scale
distributions' logpdf, logcdf, cdf, pdf (one rule for the family, from the templates); (r3) linalg by adjoints
(solve, inv, det, slogdet, cholesky, eigh, svd, lstsq); (r4) the linear transforms (fft family, the linear filters:
lfilter, sosfilt, convolve, correlate); (r5) reductions of stats (mean-like statistics). Decided by: the lane's
`identity.<lane>.gradient-*` tests. Must not touch: any entry (a rule is session operations only).

*r1 and r2: done by lane w881 (2026-12-25); written, not compiled, not run.* A derivative is a line of text, not code:
`src/autograd/function_rules_special.mojo` holds one row a function (each argument's partial derivative as an
expression) and `src/autograd/function_rules_laws.mojo` one row a law (its log density, and the function of X and the
shapes its distribution function depends on). `src/autograd/function_rules_expr.mojo` turns a row into the backward
program: it parses the expression, differentiates where the row gives a density, keeps each node once, writes only the
nodes a gradient reads, and sums over broadcast axes. It uses session operations, and the library's own functions as
function nodes where the session has none (a Bessel function of the next order, a law's own pdf). The first rule of
`stats.norm.logpdf` (lane w877) is a row now and its code is deleted; `rule_node` and its kin moved to
`function_rules_build.mojo`.
- r1: 262 rows. Not served, each with its reason in the module's note: complex answers, orders
  and shape parameters, inverses in an order, elliprd and elliprj (0 / 0 at equal arguments), multigammaln (its number
  of terms is a value), functions of whole numbers, tables.
- r2: 109 laws, one rule. x, loc and scale in cdf, logcdf, sf and logsf of every law through the law's own density; in
  logpdf and pdf of the 101 whose density has a closed derivative. Shapes: the module's note says which are refused and why.
- Decided by: the 24 verify tests `identity.w881.gradient-*` (`verify_lanes.d/composition_w881_special.json`,
  `composition_w881_laws.json`), `identity.w877.composition-gradient-logpdf`, and the fault arms `w881-*` and
  `w877-rule-sign`.
- What a rule costs on a GPU library until T2 marks the special and distribution entries (T2 group 2): each function
  node inside a rule downloads its inputs and uploads its answer, counted in its record.
- Not in this task, because they are no location-scale laws: the discrete distributions' logpmf in their parameters
  (poisson.logpmf in mu). As a task: a row form without X in `function_rules_laws.mojo` (k is data; the parameters
  differentiate by the same `rule_diff`), decided by a hand-judged `identity.<lane>.gradient-law-mass`.


r3, r4 and r5: **done by lane w882 (2026-12-25); written, not compiled, not run.** Forty verify tests
`identity.w882.gradient-*`, four fault arms, costs in `~/mojolearn-evidence/w882/costs.tsv`.
- r3 (`function_rules_linalg.mojo`): solve, inv (every `assume_a`), det, slogdet, cholesky, eigh, eigvalsh, svd (each
  output), svdvals, lstsq (x, residues, s), norm (Frobenius, 2-norm, 'nuc', 2, -2, 1, -1, inf, -inf). A function that
  reads one triangle has the gradient of that triangle. Refused at the edge, by the guard: a singular matrix (det,
  slogdet), equal eigenvalues (the vectors of eigh), equal or zero singular values (U and Vh), a rank below full (lstsq),
  a norm of 0, a repeated or zero singular value, two tied sums. "Equal" is within max(M, N) times float32's epsilon
  times the largest value.
- r4 (`function_rules_linear.mojo`): the 28 transforms of fft and the two shifts; lfilter and sosfilt in the signal and
  in the coefficients; convolve, correlate, fftconvolve, oaconvolve in both inputs.
- r5 (`function_rules_stats.mojo`): tmean, tvar, tstd, tsem (with limits), sem, zscore, moment (several orders, a given
  center), skew and kurtosis (with the bias correction), variation, gmean, hmean, pmean, and describe's mean, variance,
  skewness and kurtosis.
- Refused by name because the function's words change its derivative and no rule reads them: eigh with `b`, or its vectors
  with a subset; eigvalsh by value; svd with `hermitian=True` or full bases of a matrix that is not square; vector norms
  other than the 2-norm; a filter given `zi`; complex inputs of a convolution; `nan_policy='omit'` and weights.
**T5. Solvers (C3): implicit and adjoint rules, and programs inside programs.** `optimize.root`, `minimize`,
`curve_fit`, `least_squares`, `integrate.solve_ivp`: the rule solves the linear system of the implicit function
theorem with the function's own Jacobian. Also `usermodel/lower.mojo`: a UserObjective over a program that holds a
function node is refused in words naming the node (it has no point form). Decided by: a verify lane fitting a line
through a function node and differentiating the fitted slope against the data, by hand.

**T6. Empty outputs: done (lane w878).** A function's answer of no element is a lazy leaf of length 0, served by numpy,
function_value, shape, a Program's output and a later function; an operation that reads values refuses it in words.
Decided by: `identity.w877.composition-empty-answer` and the member case `w877_function_node_empty_answer`.

**T7. Sparse, text and list arguments: done (lane w884, 2026-12-25); written, not compiled, not run.** The markers are in
`src/autograd/function_args.mojo`: `{"@input": [i, j, k]}` a list; `{"@sparse": "csr", "data": {"@input": i}, "indices":
{"@input": j}, "indptr": {"@input": k}, "shape": [r, c]}` a sparse matrix by its parts ("csc" the same, "coo" with data,
row and col; the shape may be an input too); `{"@text": [..]}` a text array; `{"@input": i, "@text": name}` the TEXT
output `name` of the call that made tensor i; and a list of any of these. Every part reaches the call the way every input
does (`_function_lend`: a kept field in its own width, or the tensor's words), so a sparse part costs what a dense input
costs. A sparse ANSWER is four outputs of its node, data, indices, indptr and shape; a list answer one output an item; each
is numbered so that a saved program names the same part in every run. A node with a sparse or a text argument has no
derivative rule: a backward that needs one is refused by name. Decided by: `identity.w884.composition-sparse-solve`,
`-sparse-chain` (a csgraph function fed by a function's sparse answer), `-sparse-copies`, `-sparse-program`,
`-array-list` and `-text`, and the member cases `w884_*`.

**T8. One array-block builder: done (lane w884, 2026-12-25); written, not compiled, not run.** `src/core/c_array_block.mojo`
(`CArrayBlock`, `c_sparse_words`). `FnBlock`, single_cell_exec's `_Block` and a third, core/verify_run.mojo's `_CBlock`,
are deleted. The argument readers: the recipe runner's (`_value_of`) reads through `core/json_schema_value.mojo`, and the
private copies of its two token readers in eight more files are deleted. The Mojo adapter's two builders are one since lane w886
(`src/mojo_api/capi_pack.mojo` `CArrays`, which stays apart from the core's: an adapter is over the C library and imports no
core module of it). Not folded, each for its reason: `core/member_array_block.mojo` and capi `_CallArrays` (they READ a caller's block),
`training/module_live_params.mojo` and the optimizer's all-reduce words (kept lists refilled in place at every step), and
the native checks' own fixtures (`parity_c_common.mojo` `Block`: it owns the bytes of a member call). Decided by: the
single-cell member cases unchanged.

**T9. Views in place of address words.** The node passes addresses to the C entry and takes tape storage from an
address (10 address words, `w878/costs.tsv`). Removing them needs `Exec.upload` / `download` and the C array block to take
spans. Listed with its cost for Andrew: it changes two interfaces used by every entry.

**T10. Docs and adapters.** After the first green run: a section "Scientific functions in a session" in
`docs-site/user_guide/autograd.md` (until then the three methods are not in the user guide: omit, never caveat);
the Python adapter's idiom for the arguments mapping (keywords and Tensor objects written as the markers by the
generator: value conversion only). Decided by: `tools/ops/adapter_forms.sh`.

**T11. Verify on every column (C5).** The thirteen lanes of w877 and the three of w880 on NVIDIA, AMD and Apple at the release's one verification; the
GPU expectations of `member_cases_w877.json` in the C replay's GPU part.

## (e) One body: what was folded, what stays two and why

Lane w886 (2026-12-25), written, not compiled, not run. Two bodies of one mathematics give two answers to one question and take
two repairs for one defect, so each piece has one body, called directly: nothing below runs as a node program. The table of
every finding, with both sites and the commit, is `~/mojolearn-evidence/w886/duplicates.tsv`; the cost of each site before and
after is `costs.tsv` beside it. Bits change, in every column alike.

**One derivative.** The rules of `fft.*`, `special.softmax`, `log_softmax` and `logsumexp` ran small programs of their own beside
the Session's backward kernels. They now emit the tape's own adjoint as one node: `autograd/spectral_api.mojo` `spx_adjoint`
(session codes 265 to 268) and `autograd/row_adjoint.mojo` (code 312); the elementwise special functions have one table of
derivatives, `function_rules_special.mojo`. `logsumexp` now has a gradient over several axes as well, and at an infinite line.

**One kernel.** Each is a leaf function of the core that the families call:

| mathematics | the body | who had a copy |
|---|---|---|
| small float64 Cholesky, its solves and inverse | `cholesky/chol_cell.mojo` | Cox, AFT (2), NLME (3), GBDT's linear systems, CSP, GEE, mixed models, interior point, MCMC, filter design; its row step in metric spaces, multivariate draws, statistics and structured systems |
| small float64 symmetric eigenproblem | `core/sym_jacobi64.mojo` | orientations of images, NLME, CSP, goodness-of-fit nulls |
| log(1 - e^-t), logaddexp, log binomial, log1p, expm1, expit | `core/special_d64.mojo` | five files of tests and distributions, the quadratures, p-value adjustment, AFT, the linear models, the propensity models, GEE, Platt scaling |
| Mills ratio, log beta | `core/tails_d64.mojo` | AFT, three families of distributions |
| softplus and tanh on a double | `core/tails64.mojo` | Platt scaling's sums (two columns); Cox behind its define |
| float32 expm1 and log1p | `core/special_scalar.mojo`, `identical_log1p` | single-cell counts, copulas |
| NumPy's percentile step, exact binomials, factorials, Kendall's tau-b | `core/d64_math.mojo` | outlier detection (2), spatial statistics, dummy models, MCMC diagnostics; splines, wavelets, rank tests, Kernel SHAP; copulas behind their define |
| softmax of a float64 line (`fast`) | `core/softmax64_line.mojo` | nearest centroid, probability calibration |
| the wavelets' transform | `signal/dft64.mojo` | the wavelets' own FFT |
| the Kaplan-Meier log step | `survival/km_words.mojo` | the Kaplan-Meier and Aalen-Johansen estimators |

**One builder, one table.** The Mojo adapter lays out a call's arrays with one packer (`mojo_api/capi_pack.mojo` `CArrays`);
`core/member_dtypes.mojo` holds the one table of dtype names (`member_dtype_name`) and the one of NumPy's dtype words
(`member_dtype_npy`), for nineteen copies. Two of the digests wrote an int8 array's word as `<i1`, two as NumPy's `|i1`: all
write `|i1` now.

**No cost inside a loop.** `costs.tsv` names, for each fold, the loop its sites sit in and what the old code did there. Where a
shared body tested an edge that a copy did not, the shared mathematics has a form without the test and the checked form
calls the same formula (`sd_expm1_core`, `sd_expit_core`, `sd_log1p_core`); `sd_log1mexp` and `sd_logaddexp` use those inside.
**Repairs that cost something.** The gradient of `logsumexp` was g softmax(a), which is NaN along a line of -inf (a masked line);
it is 0 there now, by the launch the Session's own forward makes, one thread a line; the same launch on a cell of 32 lanes is
the arm `MOJOLEARN_AG_FAST_LSE_ROW_CELL`. The log-beta of the order statistics and of kappa4's moments subtracted log-gammas of
one size: 2e-9 of the log density of the least of 10^6 draws, and about 1e-5 of kappa4's mean at h = 1e-9.

**What stays two, and why.**

- *It needs a time first* (`OPEN_WORK_0.9.2.md` section G; the old bodies are the default in every row): Phi in gelu
  (`MOJOLEARN_NN_FAST_GELU_NDTR`); the softmax gradient of a line of more than 4,096 values, a program of four launches where a
  shorter line takes the session operation's row launch (arm `MOJOLEARN_AG_FAST_LONG_LINE_VJP`); the float64 class softmaxes
  against the row fold (`MOJOLEARN_CORE_FAST_CLASS_SOFTMAX_LSE`); the boosting sigmoid in 64-bit integers against the double
  unit (`MOJOLEARN_GBDT_FAST_SIGMOID_UNIT`); the `fast` float32 expm1 of the power transforms against the copulas'
  (`MOJOLEARN_PREP_FAST_CENTER_EXPM1`); the ten small float32 Cholesky factors and the two float32 Jacobi rotations
  (`MOJOLEARN_CHOL_FAST_SMALL_ONE_FOLD`); the L-BFGS middle system's LU (`MOJOLEARN_OPTIMIZE_FAST_LU_ONE_BODY`). And three
  sites where the shared body does a little more arithmetic and repairs nothing, so the old body is the default beside its
  arm: the Cox model's l1 penalty (`MOJOLEARN_SURVIVAL_FAST_COX_ONE_SOFTPLUS`), the copulas' tau-b
  (`MOJOLEARN_MCRISK_FAST_TAU_B_ONE_BODY`), the Tukey lambda law's moments (`MOJOLEARN_CORE_FAST_TUKEY_LOG_BETA`).
- *Another algorithm for another regime*: a device kernel over a tensor's float32 values and a float64 body of a statistic
  (sort, mean, variance, Pearson's r, the Gauss-Jordan inverse); convolution over channels and along one long line; factors
  that stay inside a band and dense ones; Kernel SHAP's binomials in the double unit on a device and in whole numbers on the
  host; a binomial of whole numbers under a matrix's order and one of a real number; a session's metrics on tape storage
  inside a training step and the weighted ones over folds; the log-rank test of two samples (SciPy, a term a death) and of
  k weighted groups (lifelines).
- *One would add an operation at its site*: the tape's sigmoid derivative reuses y where the rule of `expit` keeps the digits
  of a large argument with a second exponential; the scaled `erfc` in the moments' integrals; the training loops' address
  lists, refilled in place at every step.
- *The reference's formula is the contract, and the formulas differ*: `scipy.stats.quantile` and `mstats` quantiles; golden
  section in Croston's method and in `optimize`; Nelder-Mead in exponential smoothing and in `optimize`; entropies of counts
  and of shares.
- *It is meant to be a second one*: the inverse the ARIMA check compares with, and the native checks' own C block.

Decided by: the column "decided by" of `duplicates.tsv` names each fold's test. New ones: the pairs of
`verify_lanes.d/composition_w886.json` (one gradient by the Session's operation and by the function) and `one_body_w886.json`
(one value of two functions), each `same_as` its twin at every bit; `one_body_judged_w886.json` (ten answers worked by hand);
`checks/native_tests/gbdt_leaf_nan_pivot_device.mojo` (a leaf system without a number for a pivot) and a case of
`admission_check.mojo` (the digest of an int8 array). Fault arms: `coverage_sabotage.tsv`, blocks `lane w886` and `lane w886a`,
and four rows of `native_faults.checks`; `one_body_native.mojo` judges the `fast` softmax of a float64 line and the l1 penalty of
the Cox model.

## The workflow of this lane, node by node

`identity.w877.composition-spectrum`, `-fit`, `-statistics`, `-program` (`src/core/schema/verify_lanes.d/composition_w877.json`):

| node | body | CPU library | GPU library |
|---|---|---|---|
| `signal.butter(1, 0.5, output='sos')` | `signal/fn_entry.mojo`, float64, a few numbers | cpu; `sos` float64: field kept, never cast (only sosfilt reads it) | no array of data (host_ran: no notice) |
| `signal.sosfilt(sos, x)` | the same entry, float32 | cpu; `sos` lent as the field, `x` lent as the tensor's words; `y` is the tensor's storage | `x` downloaded once; `y` not uploaded (only rfft reads it) |
| `fft.rfft(y)` | `x_fft/fn_entry.mojo`, complex64 | cpu; `y` lent as the field; the answer is a (5, 2) float32 tensor, no copy | the device body; one upload of the answer when `square` reads it (`y` is a host field: T2 group 3 lends it on the device, and nothing is uploaded) |
| power: `square`, `sum` | session operations | the session's executor | the device |
| `signal.find_peaks(power)` | `signal/more_fn_entry.mojo`, float64 | cpu; `power` lent as the tensor's words (the admission casts to float64); peaks int64: field kept, ids tensor by one cast | one download |
| `index_select`, `sub` | session operations | executor | device |
| `optimize.curve_fit(f, xdata, ydata)` | `optimize/lsq_fn_entry.mojo`, float32, the model a saved program | cpu | the model and its sums on the device (lane w749b) |
| `stats.ttest_1samp(power, 0)` | `x_prep/stats_entry.mojo`, float32 in, float64 out | cpu; statistic and pvalue float64: fields kept, tensors by one cast | one download |

The network: `identity.w877.composition-gradient-logpdf` (loss = mean of `stats.norm.logpdf(x, loc)`, loc requires a
gradient) and `-gradient-logsumexp`, with backward through the function node by its rule.

Fault arms (`tools/identity_lanes/coverage_sabotage.tsv`, block `lane w877`): `w877-stale-field` (a freed tensor's
field lent to the tensor that took its slot), `w877-silent-copy` (a float32 answer copied through the host instead
of lent), `w877-ran-device` (a node that ran on the CPU recorded on the device), `w877-rule-sign` (a rule with the
wrong sign). Block `lane w878`: `w878-copy-unreported` (the first read's conversion not counted), `w878-late-refusal` (a
missing derivative met inside the backward), `w878-empty-is-one` (an answer of no element given one).

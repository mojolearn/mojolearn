# Scientific computations compose: the matrix, the one format, the mechanism, the work that follows

Lane w877, 2026-12-25 (OPEN_WORK_0.9.2.md section E0). Andrew: "lets do it in this release just do everything now ...
we should refactor to put things into the composition format so we do not have code bloat".

State of this document's code (2026-12-25, night, `lane/w888` `68fa8b1b3c`): box round r46 compiled the lanes w877 to w882
and w884 for every target and ran their member cases on the CPU, 3 of 9,350 red; everything written after it is
**written, not compiled, not run**, and no verify test of composition has run. What each lane wrote and which are merged:
`OPEN_WORK_0.9.2.md` section E0, "Status board". The tables beside this document are in `~/mojolearn-evidence/w877/`
(`matrix.tsv`, `costs.tsv`, `units-to-build.txt`).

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
| takes a resident handle? | No. `core/function_call.mojo` admits caller arrays (borrowed, strided, a table, sparse parts, a DLPack tensor). A device tensor is taken only by an array marked `device_write` (nn.init, clip_grad_norm_, an `out=`) and, since lane w880, `device_read` (the input of `mojolearn.fft`'s 30 transforms and shifts; its other 5 functions take no array; since lane w889 the operands of `mojolearn.special` and of the distributions). |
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
| ndimage | 74 | 48 / 9 | the library's column (device bodies in `image/ndi_*device.mojo`) | the input's width, int64 labels |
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
The public form is the function under the name its reference gives it, on the session (lane w885, T12):

```python
s = ml.ops.Session()
x = s.tensor(signal)
sos = s.signal.butter(4, 0.2, output="sos")
y = s.signal.sosfilt(sos, x)
spec = s.fft.rfft(y)                                             # complex64: a float32 tensor (..., 2)
power = s.sum(s.square(spec), dim=-1)                            # the session's own operations
peaks, heights = s.signal.find_peaks(power, height=0.5)
```

Every language writes what its own functions already look like, and no language holds code of a function for it:

| language | form | why this one |
|---|---|---|
| Python, Julia, R, MATLAB | `s.fft.rfft(x)`, `s$fft$rfft(x)`, `s.fft.rfft(x, 'n', 8)` | an attribute can be a name read at run time |
| C++ | `s.fft().rfft(x)` | a generated class a module (`session_functions.hpp`), one line a function over its own params struct; its functions answer typed values, so the session's need members of their own |
| Rust | `fft::rfft(SessionTensor(x)).n(Some(8)).call_in(&s)?` | the function's builder ends in `call`; `call_in` is the other end, so nothing of it is written twice |
| Go | `FftRfft(s.TensorOf(x), nil)` | a function takes `Array`, an interface, and answers `Outputs`: a session's tensor is one, in and out |
| Lean | `Fft.rfft x` | a function takes `NDArray` and answers a `Value`: a session's tensor is both |
| Mojo, C | `s.function(function=FN_FFT_RFFT, ..)`; the method `function` | these two adapters have no function wrappers: a function is called by the constant of its path everywhere |

`ml.fft.rfft(x)` given a tensor is the same node in Python too. An ordinary call pays nothing for any of them: a tensor is
met where an argument that is no array was already refused (Python `_laid_out`, Go `givenViewOf`'s error, Lean's C reader
past its dense, table and sparse forms), and Rust's `call` sends a dtype the core refuses. Two more methods read the node
back: `function_value(h)` (the answer in the function's own width) and `function_report(fields=None)` (what each node
did).

How the arguments travel. An adapter passes the path, the arguments by position as one list and those by name as one
mapping, each ONE TREE value in which a tensor is a leaf of its own (`MOJOLEARN_TREE_TENSOR`) and an object of the
library its handle. The core binds them ONCE, for all 4,491 functions, by the function's signature
(`FunctionLayout.signature`, written by `gen_function_schema.py` from the schema row, read once per function per session
through an entry published to the session only): `src/autograd/function_bind.mojo`. No adapter knows a parameter, and no
function has code there. What it writes is the node's saved form, the C names with `{"@input": i}` for a tensor, `{"@value":
i}` for a tensor given where a value is taken, `{"@array": ..}` for numbers given where an array is taken and `{"@make":
"UserObjective", "program": path}` for an object; nobody writes these marks but a C caller who has only JSON text, whose
`{"@input": i}` names tensor i of `inputs`. The answer comes back as tensors with their names and how many of them the
reference's answer unpacks into; an adapter gives one tensor itself, several as its language's tuple with names.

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
   `device_read`; `mojolearn.fft`, lane w880, `mojolearn.special` and the distributions, lane w889): the tensor's words are lent where they lie, and the answer, a RESULT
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

Limits of the format as written, each a task of part (d): outside `mojolearn.fft`, `mojolearn.special`, the distributions,
58 functions of signal and 21 of linalg (lane w890) a device tensor is downloaded for a function even when the function's
body runs on the device, and its answer uploaded when an operation reads it (T2, groups 3 to 5). A saved program's shapes
are fixed, so a replay whose function answers another number of elements than at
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
fft: **done by lane w880 (2026-12-25); written, not compiled, not run.** Group (2), special and the distributions: done by
lane w889, below. Groups (3) and (4) by lane w890, what each left in its entry below; group (5) is one lane, by the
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
is then on the device, handed out by `mojolearn_result_dlpack`. Every adapter hands the tensor over as itself (lane w1452),
to a function and to an estimator's method, and the C root brings home, once and counted, one the operation reads on the
host (`_function_callers_home`, `_callers_placed`). On Apple no caller can lend an array, and a session's chain stays on the
GPU by the library's own lend (`DEVICE_ARRAY_OWN`). An array in a dtype outside `device_read` (an int32 tensor given to
`fft.fft`) is downloaded by the session, as before, and from a caller by the C root. Not exercised by group (1): a
float64 device answer read by a session operation, cast on the device (`cast_resident`): group (2) answers one
(`identity.w889.wide-answer-read-once`).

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
3. **The context: ONE way (lane w898, the integration of lanes w889, w890 and w891, which had each written one).** The
   family's slot name is defined in `core/session_queue.mojo`, taken from there by the family, and listed in
   `on_session_queue`: the slot's root context IS the session's, made so once at its first creation, so no run chooses a
   context and neither a lent call nor an ordinary one pays anything for it. Listed today: the core's slot, the special
   functions', logsumexp's, fft's, signal's, x_decomp's, the structured solves', the distances', the image functions',
   cumsum's, astro's; the x_prep slot is made the same way in `x_prep/store_slot.mojo`. Deleted for it: the choice at each
   run (`fft_program_ctx(resident)`, `lent_ctx`) and the lend of a slot for one call (`ctx_lend`, `XD_DEV_LEND`,
   `pool_exchange`). Every buffer, table and pool of the run is on that one context.
4. **The input.** Where the run uploads the array, take a view of the lent words instead: `core/device_lent.mojo`
   `device_view` (the one view: a non-owning `DeviceBuffer` on the run's context), or `lent_words`, which is the view or
   the one upload. No kernel changes. A run that WRITES its input buffer copies it on the device first; a session's tensor
   is never written.
5. **The answer.** When an array is lent and no `out` is given, the call's answers are ONE `LentAnswers`
   (`core/device_lent.mojo`): `alloc(fields, which, shape)` in the place of `FnResult.alloc` and `give(fields)` after the
   wait; or `make` / `give_into` for an entry that builds its field list by hand; or `alloc(nbytes)` / `field(k, ..)` for
   one that names its fields at the end. The last launch writes at the address, then on that queue the publishing pass
   for a float answer (`publish_words`, or `answer_land` / `device_answer_end`, or `land_words`, which publishes too) and
   ONE `ctx.synchronize()`. A scalar output stays a host value. With `out` given, `land_words` serves a host and a
   device `out` as today. The buffers the launches read are named after the wait.
6. **The host column** compiles none of it: the lent branch sits under `comptime if DEVICE` (or `not
   MEMBER_ROUTE_COLUMN_HOST`). The host body, the host route and the kernels are not edited.
7. **Tests.** `src/core/schema/verify_lanes.d/composition_<lane>.json`: one lane chaining two functions of the group with
   the answer by hand, and one whose `function_report` text states `copies`, `uploads`, `downloads` (copy
   `identity.w880.device-chain-transfers`); `src/capi/tests/member_cases_<lane>.json`: the chain beside the plain calls,
   `same_as` (copy `w880_device_chain_is_the_single_calls`). Fault arms: `w880-nothing-lent` and `w880-lent-one-word-on`
   gain the new lanes in their row; a new arm only for a new kernel.
8. **Report** one cost row per changed function: a host array pays one bit test per array, once per call.

The groups, with what each touches:

- **(2) special and the distributions: done by lane w889 (2026-12-25); written, not compiled, not run.** One body for the
  whole group, `core/lent_operand.mojo`: the LENT WORD of a call (a bit an operand slot, made once at admission; a second
  bit where the operand is of the other width and is brought to the call's by one launch on the device) and `operand_up` /
  `words_up` (the view where the word says so, else the upload as it was). Its queue, view and answers are every family's
  (steps 3 to 5; lane w898 folded its `lent_ctx`, `_lent_view` and `DeviceAnswers` into them). Used by the six entries `mojolearn.special.functions.v1`, `.elementwise.v1`, `.tails.v1`,
  `.lse.v1`, `mojolearn.stats.distributions.v1` and `mojolearn.stats.objects.v2`. A call with a lent operand answers every
  output on the device, by `land_words` (which publishes). In a schema file with "shared" or a template the mark is
  `"device_read": "given"`, and `"host_read"` names the arrays that keep none (`tools/ops/function_schema_file.py`).
  Since lane w1279 (2026-12-31) every array of a distribution's method is read there: an interval's `confidence`, a moment's
  `order` and the parameters of `rvs` are checked on the device by the host's rules (`core/dist_admit.mojo`), a fourth shape
  parameter and `poisson_binom`'s `p` are put behind the plan there (`core/tails_plan_up.mojo`).
  READ ON THE HOST, because the entry needs the numbers before it can run: `multigammaln`'s `d`,
  `factorialk`'s `k`, the numbers of a Gauss rule, of a table of zeros and of a sequence, `n` and `m` of the Legendre
  `_all` functions and of `lqn` / `lqmn`, a distribution object's law and what makes one, a `where` mask. The fits
  (`stats_*_fit.json`, `x_prep/stats_fit_entry.mojo`) are another table; since lane w1279 they read the sample and theta on the
  device, `nnlf` answers there, and a fit's few parameters are formed on the host from the sums. Decided by:
  `identity.w889.device-chain`, `-device-chain-transfers`, `-wide-answer-read-once`, `-widths-on-the-device`,
  `-rule-transfers`; `member_cases_w889.json`; `device_out_check.mojo` `test_a_float64_answer_made_on_the_device`; the
  fault arms `w889-*`.
- **(3) signal: 58 functions (lane w890).** A family whose runs ask for their context in many places does not thread one
  through them, and needs none: its slot, and the FFT family's whose passes it runs, are the session's queue (step 3; lane
  w890's lend of the slot for one call, `ctx_lend`, is deleted). Steps 2, 4 and 5 are `core/device_lent.mojo`:
  `on_device_array`, `device_view`, `LentAnswers` (lane w890's `core/device_fields.mojo` is folded into it).
  `signal/sig_plan.mojo`'s program
  word 0 carries the places (`SIG_ON_X` .. `SIG_ON_ANSWER`). Marked: the linear filters, convolutions, spectra, wavelet and
  short-time transforms, resampling, spline filters, waveforms, 2-D convolutions, `savgol_filter`,
  `online_changepoint_detection`; a float64 answer (a waveform, a spectrum's frequencies) is a float64 device field. Not
  marked, and why, function by function: `~/mojolearn-evidence/w890/functions.tsv`. Still to be converted: the peak
  functions, `deconvolve`, `whittaker_henderson`, `lsim` / `dlsim`; waiting for the shared half: the multitaper and
  Lomb-Scargle functions (their answers are kind `array`, allocated by the call before the entry runs, and they state
  `finite_text`) and the rank filters (`order_filter`, `medfilt`, `medfilt2d`: the image family's seam takes a host address).
- **(4) linalg: 21 functions (lane w890).** `solve`, `lstsq`, `inv`, `det`, `slogdet`, `cond`, `solve_triangular`,
  `cholesky`, `cho_factor`, `cho_solve`, `qr`, `eigh`, `eigvalsh`, `svd`, `svdvals`, `pinv`, `norm`, `polar`, `null_space`,
  `orth`, `orthogonal_procrustes`. The admission is the function's one admission (its finite scan on the device); then a
  `_*_lent` body in `gemm/linalg_fn_entry.mojo` or `x_decomp/fn_entry.mojo` takes the kit's operations on a matrix copied
  from where it lies (`LinKit.lend`, `DKit.lend`) and lands each answer in device memory (`land`). `core/lent_call.mojo`
  is the call's fields (a `LentAnswers`; one `LentCall` for every family since the residency join, lane w928: the finite
  test and the fill are `core/device_lent.mojo`'s); `x_decomp/resident_lent.mojo` the table's operations
  (`XD_DEV_FROM_LENT` .. `XD_DEV_QR_R`; the kit runs on the family's context, which is the session's queue: step 3). A rank, a status, a sign, a diagonal's zero test and a column order still come to the host, which decides
  by them; `det`, `slogdet` and `cond` answer host numbers. So the solutions of lane w882's linalg adjoint rules stay on
  the device; their products (`matmul`) wait for the shared half: an output of kind `array` has no device answer
  (`~/mojolearn-evidence/w890/needs.txt`), which also holds the bfloat16 / int8 / int15 products and codecs. Nothing of the
  family is left (lanes w910, w910a, w924, w924a, joined by lane w928): a sparse A or a matrix B of `expm_multiply`, whose
  series widens every word on the host, comes home once and is counted. Decided by: `identity.w890.*` and
  `src/capi/tests/member_cases_w890.json`.
- **(4b) the residency join (lanes w928 and w930, 2026-12-26; written, not compiled, not run).** Nine residency lanes
  are one tree with one lending mechanism (`core/device_lent.mojo`, `core/session_queue.mojo`, `core/lent_call.mojo`).
  Of `interpolate`, 142 of 202 functions read where the array lies (lane w912); left: the search's rows, and the data
  of the AAA fits, which the host filters and orders first. The curves of a lent score vector, the covariance
  functions' matrix, `kneighbors_graph` and `radius_neighbors_graph`, `k_means`, `dbscan`, `ward_tree`, `linkage_tree`
  and AlternatingLeastSquares' fit read and answer there (lane w928). The six kdtree functions
  read the points and the weights there and leave their answers there (lane w1024; their radii are host numbers). Left,
  brought home once and counted: a sparse connectivity of the agglomerative estimators (`linkage`'s named metrics form their
  distances on the device: lane w1011; the precomputed affinities and distances are read there: lane w1025 and its audit,
  SpectralClustering, SpectralEmbedding, AffinityPropagation and their functions, AgglomerativeClustering,
  FeatureAgglomeration, DBSCAN, OPTICS, on Metal too, where a member's queue copies the slot into a buffer of its own; the
  affinity a spectral or an AffinityPropagation fit builds or keeps stays there until `affinity_matrix_` is read; written,
  not compiled, not run). An array an entry brings home is one of the
  node's downloads in the session's record (`core/resident_upload_count.mojo` `handoff_crossings`, read around the
  call in `autograd/ops_api.mojo`), so a test that states zero transfers cannot pass over it. A fit and a partial_fit
  of an estimator node read a lent X where the class takes a hand-off (the scalers, the decompositions,
  SpectralEmbedding, SpectralClustering, KMeans, DBSCAN, AgglomerativeClustering, FeatureAgglomeration, MeanShift,
  AffinityPropagation, OPTICS); a y or the weights beside it are host arrays (lane w930a). A weighted MiniBatchKMeans fit
  reads them there too, its weights in a slot beside them (lane w1011); a supervised estimator's fit reads its rows on the host.
- **(5) metrics, spatial distances and every other family (985 functions): IN PART, lane w891 (2026-12-25); written, not
  compiled, not run.** 170 functions read a lent array, and an array answer stays on the device (one number or whole counts
  are host values): the pairwise distances, kernels, paired
  distances and two-vector distances of `spatial.distance` and `metrics` (55 with scipy.spatial's points, arcs, rectangles
  and matrix checks), `cumsum` and `cumprod` in every real dtype, the 28 functions of `astro`, ndimage's 29 window
  filters, nine of `interpolate`, the quantile family (6), 18 numerical utilities (`utils`, `utils.extmath`,
  `utils.sparsefuncs`, the reduced distances), and the regression (18) and label-ranking (5) scores. The first sparse arrays
  are marked: `utils`' CSR matrices lend their stored values, and the host checks the index parts. The table of all 985:
  `~/mojolearn-evidence/w891/functions.tsv`. Decided by: the verify tests `identity.w891.*`, `member_cases_w891.json`,
  `device_out_check.mojo` `test_lent_distances_and_sums_stay`, the five fault arms `w891-*` and the two of w880.
  - **Step 3 of the recipe is one line for these families.** The root process context of a slot named in
    `core/session_queue.mojo` IS the session's context, made so once at its first creation, so no run chooses one and an
    ordinary call pays nothing. The x_prep context (`x_prep/store_slot.mojo`: every x_prep and metric program) is on it
    too. A Metal copy into another context's buffer is refused, so two queues with a wait between them were no way.
  - **Steps 1, 4 and 5 are `core/device_lent.mojo`:** `lent_words`, `answer_words`, `answer_land`, `LentAnswers` (in the
    place of `FnResult.alloc`), `lent_marks` (an admission's finite or sign rule over a lent array) and `LentSlots` (a lent
    array as a slot of the resident store, for a run that takes a hand-off X or a metric program's kept input).
  - **A function that is an x_prep program** (`x_prep/fn_prog_run.mojo`: the utilities, the quantiles, the preprocessing
    functions, most of `stats`' tests) takes `x_prep/fn_prog_lent.mojo` `FnProgLent`: `source`, `answer`, `run`, `land`. **A
    score** takes `metrics/metric_lent.mojo` `MetricLent.side`.
  - **An entry's `ints` never grows alone.** A union form's `"words"` past `ints` are the float words, so every such number
    of the file moves by the words added (interpolate + 7, astro + 6, the regression scores + 3). Checked at the
    integration (lane w898) for the other two residency lanes: lane w889 raised one entry's `ints`
    (`stats_objects.json`, 59 to 65), whose only union names words 55 and 58, below the old count: nothing to move; lane
    w890 raised none.
  - The distances are float32 fields (the text here said float64); `ndimage` has device bodies (part (a) said host entry).

  **Group (5): what is left (815 functions).** Their arrays still reach the run through the host: a tensor is downloaded
  once and the record counts it. Not decided one by one: which of them take no array, which have a device body, and which
  run on the CPU inside a GPU library without the notice that makes the record say so (core/host_ran.mojo).
  Each line is one task, by the recipe:
  - `metrics.json`: the classification, probability, curve and clustering scores. y_true's labels are encoded on the host
    (`metrics/metrics_fn_labels.mojo`); y_score and X go by `MetricLent.side`, their `finite_text` moved into the entry.
    `sample_weight` of r2_score and regression_report has no dtype word, so it is downloaded.
  - `interpolate` (92): `InterpRun.load` / `take` take a lent array; each entry's checks of its points do not yet.
  - `ndimage` (45): the Fourier filters, moves, morphology, distance transforms and measurements (`image/ndi_*device.mojo`).
  - `sparse` (61): the solvers scale and transpose the matrix on the host before the first launch
    (`spectral/sparse_linalg_fn_entry.mojo` `_linear`); those steps move to the device first.
  - `utils.extmath.safe_sparse_dot`: two sparse operands go to a host reader (`decomposition/seam_sparse_product.mojo`).
  - `preprocessing` and `feature_selection`: x_prep programs whose entry makes its RESULT by hand; `FnProgLent` fits.
  - `optimize` (67), `integrate` (40, five of them in signal's entry), `cluster` (46), `spatial`'s hulls and trees (20,
    which have finite rules in the schema) and the small families: nothing read beyond where their entry runs.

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

Joined by lane w927 (2026-12-25; written, not compiled, not run), each group's numbers in the one ladder of
`function_rules.mojo` `_built`:
- The metrics and the distances: written by lane w918 (`metricsfn/rules_metrics.mojo`, `spatial/rules_distances.mojo`, 8886 .. 8899); the regression errors and scores, log_loss, brier_score_loss, their D^2 forms, hinge_loss, every distance that is not a count, the pairwise kernels; decided by `identity.w918.gradient-*`.
- The other signal functions (task R3): written by lane w917 (`signal/rules_signal2.mojo`, 8930 .. 8949): zero phase, 2-D, resampling, short-time, densities, chirp, smoothing, wavelets; decided by `identity.w917.gradient-*` and `identity.w917a.gradient-*`. The lengths they are built from are `core/signal_lengths.mojo`; signal's own four files import them from there.
- The other linear algebra functions (task R2): written by lane w916 and audited (`decomposition/rules_linalg2.mojo`, 8900 .. 8929; 27 functions of real arrays, complex arrays refused by name); decided by `identity.w916.gradient-*`.
- The continuous distributions' ppf, isf, mean, var, std and entropy: written by lane w915 and audited (`metricsfn/rules_quantiles.mojo`, 8950 .. 8955, moved by the join from 8930 .. 8935, which lane w917 holds); decided by `identity.w915.*`.
- The maps (task R5): written by lane w919 and audited (each beside its functions: `interpolate/rules_maps.mojo`, `image/rules_ndimage.mojo`, `astro/rules_astro.mojo`, `signal/rules_integrals.mojo`, `x_prep/rules_extmath.mojo`, `signal/rules_special_written.mojo`, `decomposition/rule_rows_logdet.mojo`, 8969 .. 8991): interpolate, ndimage, integrate over samples, astro, utils.extmath, special.zetac and voigt_profile; decided by `identity.w919.gradient-*` and `identity.w919a.*`.

*r1 and r2: done by lane w881 (2026-12-25); written, not compiled, not run.* A derivative is a line of text, not code:
`src/autograd/function_rules_special.mojo` holds one row a function (each argument's partial derivative as an
expression) and `src/metricsfn/rules_laws_table.mojo` one row a law (its log density, and the function of X and the
shapes its distribution function depends on). `src/autograd/function_rules_expr.mojo` turns a row into the backward
program: it parses the expression, differentiates where the row gives a density, keeps each node once, writes only the
nodes a gradient reads, and sums over broadcast axes. It uses session operations, and the library's own functions as
function nodes where the session has none (a Bessel function of the next order, a law's own pdf). The first rule of
`stats.norm.logpdf` (lane w877) is a row now and its code is deleted; `rule_node` and its kin moved to
`function_rules_build.mojo`.
- r1: every elementwise function of a real argument. Not served, each with its reason in the module's note: complex answers,
  orders and shape parameters, inverses in an order, elliprj, functions of whole numbers, tables. Every row was derived
  a second time by lane w893, with its edges: an infinite or one-sided derivative is answered as such, and the eight points where
  a finite value has none are refused in words (SPECIAL_GUARDS). An argument given as a plain number of the node (an
  order, loc, scale, a shape) is read as that number by the rule (`_argument`, lane w893's finding, joined by lane w898).
- r2: 109 laws, one rule. x, loc and scale in cdf, logcdf, sf and logsf of every law through the law's own density; in
  logpdf and pdf of the 104 whose density has a closed derivative. Shapes: the module's note says which are refused and why,
  and what the derivative is at an end, a pole or a corner of the support. Audited row by row by lane w894
  (`~/mojolearn-evidence/w894/audit.tsv`).
- The discrete laws' logpmf and pmf (lane w894): the second table of `metricsfn/rules_laws_table.mojo`, by the same rule, in every
  parameter that is not a whole number (15 of the 21 laws; poisson_binom's p in `function_rules_stats.mojo`); zipf and
  zipfian in a and nchypergeom_wallenius in odds have no closed derivative.
- Decided by: the 29 verify tests `identity.w881.gradient-*` and `identity.w893.gradient-*`
  (`verify_lanes.d/composition_w881_special.json`, `composition_w881_laws.json`, `composition_w893_special.json`),
  `identity.w894.gradient-law-*` (`composition_w894.json`), `identity.w898.gradient-law-numbers` and
  `identity.w898.gradient-softmax-long-line` (`composition_w898.json`), `identity.w877.composition-gradient-logpdf`, and the
  fault arms `w881-*`, `w893-*`, `w894-law-*`, `w898-law-number-lost` and `w877-rule-sign`.
- What a rule costs on a GPU library: a special function's or a distribution's node inside a rule reads its inputs and
  answers on the device (T2 group 2, lane w889): no download, no upload (`identity.w889.rule-transfers`, member case
  `w889_rule_nodes_cross_nothing`).


r3, r4 and r5: **done by lane w882 (2026-12-25); written, not compiled, not run.** Forty verify tests
`identity.w882.gradient-*`, four fault arms, costs in `~/mojolearn-evidence/w882/costs.tsv`.
- r3 (`decomposition/rules_linalg.mojo`): solve, inv (every `assume_a`), det, slogdet, cholesky, eigh, eigvalsh, svd (each
  output), svdvals, lstsq (x, residues, s), norm (of a matrix Frobenius, 'nuc', 2, -2, 1, -1, inf, -inf; of a vector every
  order but 0); eigh and eigvalsh with either subset, their vectors too. A function that
  reads one triangle has the gradient of that triangle. det is served at every matrix, singular ones
  included: its derivative is the matrix of cofactors (lane w921). Refused at the edge, by the guard: a singular matrix (both
  answers of slogdet), a cofactor float32 does not hold (det), equal eigenvalues (the vectors of eigh), equal or zero singular values (U and Vh), a rank below full
  (lstsq), a norm of 0, a repeated or zero singular value, two tied sums or entries. "Equal" is within max(M, N) times float32's epsilon
  times the largest value.
- r4 (`signal/rules_linear.mojo`): the 28 transforms of fft and the two shifts; lfilter and sosfilt in the signal and
  in the coefficients; convolve, correlate, fftconvolve, oaconvolve in both inputs.
- r5 (`function_rules_stats.mojo`): tmean, tvar, tstd, tsem (with limits), sem, zscore, moment (several orders, a given
  center), skew and kurtosis (with the bias correction), variation, gmean, hmean, pmean, and describe's minmax, mean,
  variance, skewness and kurtosis; `nan_policy='omit'` in all of them and the weights of the three weighted means, in the
  values and in the weights (lane w894, `identity.w894.gradient-*`).
- Refused by name because the function's words change its derivative and no rule reads them: eigh and eigvalsh
  with `b`; svd with `hermitian=True` or full bases of a matrix that is not square; the vector norm of order 0; a filter
  given `zi`; complex inputs of a convolution.
- r3 and r4 audited rule by rule by lane w895 (2026-12-25; written, not compiled, not run): each derivative derived again
  (`~/mojolearn-evidence/w895/audit.tsv`), the 29 tests of w882 for them read line by line (none was wrong), fourteen more
  tests `identity.w895.gradient-*` for the options, shapes and guards none reached, eight fault arms.
**T5. Solvers (C3): implicit and sensitivity rules, and programs inside programs: written by lane w883 (2026-12-25),
audited by lanes w896 and w896a; not compiled, not run.** The rules are `src/optimize/rules_solvers.mojo` (its note derives each), written
with the rule kit as the rules of linear algebra are (numbers 8880 to 8884 of `function_rules.mojo`). Decided by: the
52 verify lanes `identity.w883.*` and `identity.w896.*` (26 each;
`src/core/schema/verify_lanes.d/composition_w883.json`, every answer by hand) and their fault arms (`w883-*`, `w896-*` and
`w896a-*` of `tools/identity_lanes/coverage_sabotage.tsv`). What it is, each from the
code:
- **A rule's program holds function nodes.** A solver's rule asks the library itself, at the solution, through the
  public functions that answer it: the values and the exact Jacobian of a saved program at a point
  (`optimize.least_squares(fun, x0=point, max_nfev=1)`: `fun`, `jac`), the gradient and the exact Hessian of a
  one-valued program (`optimize.minimize(fun, x0=point, method='trust-exact', tol=1e30)`: `jac`, `hess`),
  and `linalg.inv`. No derivative is written a second time; the bits are those functions' single calls.
- **The implicit function theorem** (a converged solution, a nonsingular matrix): `optimize.root` (A = the
  functions' Jacobian in x), `optimize.minimize` (A = the Hessian in x), `optimize.least_squares` and
  `optimize.curve_fit` (A = J'J + sum r_i Hessian(r_i): the Gauss-Newton matrix alone is not the derivative of a fit
  that leaves residuals, so the second term is always asked for). The gradient goes to the tensor the solution
  depends on: `args` of root and least_squares (lent as numbers, below), `args_0`, `args_1` and `args_2` of minimize,
  the bounds (minimize, least_squares, curve_fit), the rows of `constraints`, `xdata`, `ydata` and `sigma` of curve_fit,
  one number, a vector or a covariance matrix (xdata's needs the model's derivatives in xdata, asked only when xdata
  requires a gradient). `x0` / `p0` get 0: a converged solution does not depend on them.
- **Bounds and constraints: the theorem on the active set.** A variable on a bound is taken out of the system
  (least_squares, curve_fit, minimize). minimize's constraints, ONE rule for every form (the linear `constraints`
  array, eq_constraint, ineq_constraint, a NonlinearConstraint(fun, lb, ub), and any of them together): the active
  rows' Jacobian borders the Lagrangian's Hessian (the Karush-Kuhn-Tucker system), the multipliers are those of the
  solution's own stationarity, and the system is singular exactly where the theorem does not hold (refused in
  words). Where the cost does not press an active bound or inequality (its multiplier is 0 to float32's precision)
  the active set is degenerate and the backward is refused in words by the rule's guard. A variable near a bound is
  held only when a Newton step of it alone uses half its distance to the bound; beside constraints too, only when its
  multiplier presses it, not by nearness alone. A bound or row the solve did not reach, and a system singular to
  float32's precision, are refused too. Every extent is the real
  one: a constraint's or residual program's count of values is read from its saved record at binding.
- **`integrate.solve_ivp`**: the derivative of the steps the solver took, replayed over the step sequence the node
  answered, one rule for any number of steps: the program is bound per shapes and step count, as every rule's is,
  and is a fixed list of operations (the same bits on every vendor). RK45, RK23 and DOP853, with the Jacobian of
  `fun` at each stage and the ONE tableau (`src/core/rk_tableau.mojo`, which the solver, the dense output, astro's
  propagator and this rule all read). Gradients of `y0`, `args`, `t_span` and `t_eval`, with and without t_eval (a
  step's start moves with t0, the last step's length is tf less its start: the derivative of the numbers answered, not
  of the differential equation's solution). It is the derivative at the step lengths the controller chose; their own
  dependence on the inputs, of the size of the tolerance's error, is left out. The steps' lengths are the solver's own,
  read from its steps with t_eval or dense_output=True and otherwise from the answered float64 times, so a start far
  from 0 costs no digit. **With t_eval** the call is made with dense_output=True, which answers the solver's own steps (`ts`,
  `interpolants`: nothing is added to solve_ivp, and a call that does not ask pays nothing); the states at the
  requested times are differentiated through each step's own interpolant (the tableau's dense rows; DOP853's
  three extra stages); the step count reaches the rule as an extent of the call
  (`fn_solver_extent`, part of the binding's signature). **Radau has its rule** (lane w1100, 2026-12-29,
  `optimize/rules_implicit_ivp.mojo`; written, not compiled, not run): each step by the implicit function theorem on
  its own stage equations, one linear solve of 3 n rows with the transpose of the step's matrix, the stages read off the
  step's interpolant, so the call is made with dense_output=True; the gradient is that of the stage equations' exact
  solution, which the solver's Newton iteration meets to its tolerance (to rounding where the right-hand side is linear
  in y); decided by `identity.w1100.gradient-solve-ivp-radau*`. Audit w1100a (2026-12-29; written, not compiled, not
  run): the stages are read off the steps the solve KEEPS for a recording node (its kept output), so dense_output is no
  longer asked; a step's matrix that is singular is met in the forward program and refused in words. **The continuous
  adjoint** (`optimize/rules_adjoint_ivp.mojo`) is the one mechanism for every other case: `adjoint='continuous'` with
  any method, the default of BDF and LSODA (whose steps have no discrete rule: their order is data, and a rule's
  program is fixed), and `integrate.odeint`. Its augmented right-hand side is the saved program's ADJOINT FORM
  (`usermodel/lower.mojo` `_adjoint_record`: the record differentiated in reverse into nodes of the same language), its
  backward one integration between two answered times by the same solver and tolerances, its accuracy that of those
  tolerances, its memory the answer alone. The discrete rules keep a row a step and have no checkpoint count (a
  restarted solve would choose other steps); the bound for a long integration is the continuous adjoint asked at
  t_eval, and past 8192 steps the discrete rules refuse in words that name it. Audit w1100b (2026-12-29; written, not
  compiled, not run): an event's times and states by the implicit function theorem on the event's value, over the same
  backward sweep (`ivp_event_rule`); odeint's adjoint integrated by solve_ivp's LSODA, which answers no state for a time
  it did not reach; a backward integration that stops names the function and forgets the graph's leaf gradients. **The
  linear time-steppers** (`pde/rules_linear_steps.mojo`, `signal/rules_system_input.mojo`): pde.heat, advection, wave, spectral_poisson,
  spectral_heat, signal.lsim, dlsim and system_output, whose transpose is the function itself on the incoming gradient.
  No rule, each with its words: a batch of states, solve_bvp (its programs take no numbers of the call), the stepper
  objects (a state each call changes), pde.shallow_water and spectral_burgers (a step's derivative needs the state it was
  taken at), pharmacometrics.simulate and NonlinearMixedEffects (the engine's sensitivities are no output).
- **Two derived forms of a saved program** (`usermodel/lower.mojo` `_derive_record`): the first input moved last
  (curve_fit's model as a function of its parameters) and the output contracted with one more input (the
  second-derivative term). A derived form is a typed value of the UserObjective's `program`, the list
  `[form, path]` (`um_record_value`), never a spelling of the path: no path can be misread as one.
- **What the format gained** (shared files, each a few lines, listed in `~/mojolearn-evidence/w883/costs.tsv`):
  `{"@value": i}` (a tensor lent as the NUMBERS of an argument the function takes as a value: SciPy's args of root
  and least_squares; read by the one reader of the markers, `autograd/function_args.mojo`: `fn_value_argument` the
  mark and `fn_view_value` the words, which lane w885's public form writes for find_peaks' height too; lane w888
  joined the two lanes' readers, and whole numbers are served as the single call serves them); a solver rule's
  conditions checked per call, the reason kept with the refusal (`FnRefusal.why`) and raised before a backward
  writes a gradient: a solve that did not converge, a singular matrix (met by the rule's forward program where the
  node runs).
- **`usermodel/lower.mojo`: REFUSED, by the function's name.** Decided by reading `usermodel/eval.mojo`: the point
  evaluator runs inside the solver's own launch, one problem a device thread, no launch, allocation or call out, and
  differentiates each instruction by a fixed sequence (value, tangent, adjoint); a public function is a whole call of
  the library and has no such form. SciPy's own composition evaluates a Python objective by finite differences,
  which no method here uses; the refusal names the function and says to write that part from the language or to
  apply the function to the solver's result.
- **An object made over a made object.** `{"@make": ...}` as an argument of another `{"@make": ...}` is made first
  (`autograd/member_node.mojo` `member_value`, the one maker for function and estimator nodes; the makers of lanes w883
  and w885 are deleted): a NonlinearConstraint over a UserObjective reaches a function node.
- **Refused in words, each for a stated reason:** a backward through solve_ivp's implicit methods (above);
  with t_eval, an integration with t0 = tf; t_eval without dense_output=True (the solve
  then keeps no steps: the words say to ask for them).
- **The seven requirements.** (1) One implementation: a rule asks the library's own functions, and the tableau has
  one home. (2) The same kernels: the questions are function nodes. (3) No overhead for a standalone call: no file
  of the call path is edited, and solve_ivp answers nothing it did not answer before. (4) On the device: a rule's
  questions chain as function nodes do; only an argument a function takes as numbers (`{"@value": i}`) is read on
  the host, through the one lending path. (5) The C interface: Session.function, no new entry. (6) A new solver
  takes part by one rule of this module. (7) Removed: the second tableau, the hand-rolled program builders, the
  path prefixes, the trapezoidal sensitivity of the implicit methods, the Schur form of the constraints.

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

**T10. Docs and adapters: done with T12 (lane w885).** The section "Scientific functions in a session" of
`docs-site/user_guide/autograd.md` and of `compose_any_language.md`.

**T12. Clean syntax: done (lane w885, 2026-12-25); written, not compiled, not run.** Part (b) states the form. What it
settled:
- A mapping given by any adapter was refused: `session_member.mojo` tested the arguments for a text, and nothing on a
  method call's path writes a TREE as one (`member_param_json_texts` runs for a construction and a function call only),
  so the first form of `Session.function` worked from JSON text alone. The TREE is read as it is now; the JSON document
  and its text, made at each call, are gone.
- An array a function writes in place (`out=`, `nn.init`'s tensor) was lent the tensor's own words, which every other
  operation reads: it is refused in words.
- An object of the library is given as itself; its construction is what the node saves. Its settings may hold objects.
- Numbers given for an array differentiate: they reach the rule as tensors that take no gradient
  (`OpsSession._function_numbers`), so `logpdf(x, 0.0, scale)` has the gradients `logpdf(x, loc, scale)` has.
- An object that stands for the array it holds (`hess=BFGS()`, a frozen distribution, `CensoredData`: the schema's
  "stands_for") is a record of the adapter's, so it travels as `{"@held": its array, ..}`, and the core puts it where the
  schema's "python_given" says (`hess_strategy`), with the values that go beside it. An array that is no tensor is an
  entry of the call's array block in every language, named by its place, and keeps its own type (`{"@array": ..,
  "@dtype": .., "@shape": ..}` in the saved form).
- Decided by: the six verify tests `identity.w885.syntax-*`, the member cases `w885_*`, the fault arms
  `w885-wrong-parameter` and `w885-keyword-dropped`, and `tools/ops/adapter_forms.sh`, whose typed cases
  (`expected_calls.json`) call every function case in a session too, in all nine languages, and check the one record.
- Against the seven requirements: 1 and 2, the node is the single call; 3, no ordinary call tests anything new; 4, the
  arguments are bound before the lend, which stays lane w880's (`_function_lend`); a tensor given for a VALUE is read on
  the host; 5, one C method; 6, a new function is in every language's session by its schema row; 7, the per-call JSON
  document, the public marker form and the path-as-text methods of C++, Go, Rust, Lean and MATLAB are gone.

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
The rules of fitted classifiers (part (f.c)) take the same node for the gradient of their class probabilities, and one body for
two classes (`autograd/member_rule_kit.mojo` `member_class_pull`, `member_pair_pull`; lane w888 folded four copies).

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
Lane w903 (the audit): the bodies called directly, `checks/native_tests/one_body_solvers.mojo`, and `one_body_judged_w903.json`
(four answers by hand); arms in `tools/identity_lanes/one_body.checks` and `coverage_sabotage.tsv`, block `lane w903`.
Lane w903a (its audit): `one_body_judged_w903a.json` (ten answers by hand: CSP's float64 decomposition, three Bernstein
derivatives, ComBat with a covariate, the matrix laws, the kernel density, the pole placement), block `lane w903a`. Two tests
that `duplicates.tsv` names in that column do not reach their fold: `identity.judged.csp` takes the float32 path (the float64
decomposition runs where float32 B has no factor), and `interpolate.bpoly-derivative.twice` does not reach `choose_exact`;
the tests of w903a stand in their place.

**The audit of this part** (lanes w903 and w903a, merged; written, not compiled, not run; `~/mojolearn-evidence/w903/audit.tsv`,
`w903a/audit.tsv`). Of 28 folds 8 were defective and are repaired: two could not compile (found by reading), and the others made a call once a row,
a value, a leaf or a coefficient where the old code held the statements; those bodies are inlined now. `chol_inverse64` solved
whole columns, n^3 products for n^3 / 3, and starts each column at its unit again. Copies the lane had missed take the shared
body too: ComBat's solve, the rotations of the rational approximation, of Gustafsson's filter and of the pole placement, and
the step r - l x of the matrix laws and the kernel density (one rounding for two: bits change on every column). The same step
is done in `simplex_body`, `bvp_cells` and `hull_tables` since; it is still in two roundings in `x_prep/stats_covariance.mojo` and
`signal/line_cells.mojo` (`~/mojolearn-evidence/w903a/needs.txt` part A, items 1 and 5).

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

## (f) Classical ML

Lane w887, 2026-12-25 (OPEN_WORK_0.9.2.md section E0, C8 and C9). Andrew: "Someone should ultimately be able to combine
filtering, PCA, clustering, neural networks, regression and statistical analysis in a single computational workflow."
State: **written, not compiled, not run.** Tables: `~/mojolearn-evidence/w887/` (`matrix.tsv`, `costs.tsv`,
`units-to-build.txt`, `constants.tsv`).

### (f.a) The matrix of the 602 estimators

**How every one was covered.** `src/capi/mojolearn_estimators.h` is generated from the schema and holds, per public
estimator, its family, devices, methods (inputs, answer) and fitted attributes: 601 `#define MOJOLEARN_EST_<X> "<Name>"`
lines, which is `SCHEMA_PUBLIC_ESTIMATOR_COUNT`; the 602nd is the internal splitter `_IterableCV`
(`src/core/schema/split.json`). `matrix.tsv` has one row for each. The methods, inputs, answers and attributes are read
from that file by a stream script; the differentiability class was assigned by name or by family, and no row is
unassigned. The class is a statement about the mathematics of the fitted map; it was not checked by a run.

- **Where the body runs.** All 601 state both devices. The library's own column runs the call (a CPU library on the CPU,
  a GPU library on its device, `device='cpu'` on the CPU library beside it). A part a GPU library computes on the CPU is
  a warning of the fit (`src/core/host_ran.mojo`); the node's report carries it.
- **Inputs.** Dense X (float32 rows, 3-D or 4-D where the class takes them), sparse X, labels (numeric or text), a
  table, texts, sample weights. All travel through a node.
- **Answers.** Arrays, numbers, several named arrays, a fitted state; an attribute or a method that answers an
  estimator (`best_estimator_`, `estimators_`, `named_steps`) answers a state.

| what backward does (the table's third column) | estimators |
|---|---|
| a rule for at least one method (187 methods, the classes' tables of (f.c)) | 124 |
| forward only, with the class's reason in words (`ensemble/rule_rows_reasons.mojo` MEMBER_REASONS) | 187 |
| forward only, with the general words: classes made from arrays or texts, user models, a generator, a matching | 18 |
| holds other estimators: refused as one node; its steps as nodes have each step's rule | 40 |
| a network: its own backward, or the session's operations | 142 |
| no map of an input (splitters, schedules, optimizers, containers, `_IterableCV`) | 85 |
| the composition itself (Session, Program, ...) | 5 |

The 187 reasons are of these kinds: the answer is an index, a count or a tree's constant; a random draw; a solution of
an iteration over all rows; an X that is text or has more than two axes; a map no attribute states; and the smooth maps
listed at T-f2 for which no rule is written. A rule serves the settings whose map it states; at any other setting the
backward is refused by name before a gradient is written.

After lane w899 (written on `lane/w899`, NOT merged; its audit w899a is running): 217 methods of 146 classes have a rule,
with the kernels' (`kernel_methods/rules_kernels.mojo`, `kernel_text.mojo`), the copulas' (`mcrisk/rule_rows_copulas.mojo`), the
spherical transforms' (`x_fft/rules_spheres.mojo`) and the variogram's (`geostat/rules_variogram.mojo`) beside the files of (f.c). The table's
other rows are counted again at its merge.

**How each composition estimator chains its inner steps today.**

| estimator | code | copies per hand-over | host transfers on a GPU library |
|---|---|---|---|
| Pipeline | `core/member_chain.mojo` (this lane) | none between device steps; one host block otherwise | none between device steps |
| FeatureUnion, ColumnTransformer | `ensemble/meta_union_run.mojo` `_entry_run`, `_union_device` | one column gather and one placement per entry | device entries: one upload of X for all, one download of the answer |
| TransformedTargetRegressor | `ensemble/meta_ttr_run.mojo` | the targets once each way | the predictions come home before the inverse |
| StackingClassifier / Regressor | `ensemble/ensemble_member.mojo` `_stack_meta`, `_predict_stack_rows` | the meta features: float64, then rounded once to float32 | every base's answer comes home; the meta features go up once |
| Voting | `xtrees/trees_meta_vote_run.mojo` `member_f32_block`, `_member_codes_into` | one block per member | one download per member |
| Bagging, AdaBoost | member sets; tree members fused | none when fused | one download per member when not fused |
| the searches, cross_validate | `model_selection/msel_search_run.mojo` over member sets | X pinned once per side | one response per candidate and fold |
| CalibratedClassifierCV | `xtrees/trees_calibrated_fit_run.mojo` | the scores once per fold | one response per fold |
| MultiOutput, OneVsRest, OneVsOne, OutputCode, chains | member sets; `_unit_answer` one unit at a time | one block per unit | one download per unit |
| RFE, RFECV, SequentialFeatureSelector, SelectFromModel | `x_prep/prep_select_run.mojo` | the kept columns per round | the importances per round |
| IterativeImputer | `x_prep/iterimp_run.mojo` | the gathered rows per feature step | per feature step |
| conformal wrappers | `conformal/conformal_member.mojo` | the predictions cast to float64 | one download per prediction |
| the causal learners | `causal/nuisance.mojo` | the coefficients | one export per nuisance model |
| partial_dependence, permutation_importance | `model_selection/inspection_run.mojo` | the filled grid, or the permuted column | one response per grid value or repeat |

### (f.b) The estimator node

It is the function node of part (b) with a member of a class as its target: the same operation code (310, 311), words,
plan, record, lending of inputs, outputs, report, saved form and rule table. `src/autograd/member_node.mojo` holds only
what a member's call has that a function's has not, a STATE.

| node | arguments | answers |
|---|---|---|
| `"PCA"` | `{"@new": {"n_components": 3}}` | `state` |
| `"PCA.fit"` | `{"@state": {"@input": 0}, "X": {"@input": 1}}` | `state` |
| `"PCA.fit_transform"` | the same | `transform`'s array, then `state` |
| `"PCA.transform"` | the same | the array |
| `"PCA.components_"` | `{"@state": {"@input": 0}}` | the fitted attribute |
| `"PCA"` | `{"@state": [n, w0, w1, ...]}` | `state`, from the words `Session.function_value(state)` answered |

- **The state is a value of the session**: a tensor of one int32 word (always 1), whose record owns the library's state.
  A method that changes the state takes it over; the older tensor is then refused in words. So a chain of fit and
  transform makes one construction and copies no state.
- **The call is the single call**: the C entries every adapter calls, so the class's admission, refusals, route, kernels
  and bits. What the method is and answers is asked once, when the node is planned.
- **Constructions take what the class takes**: numbers, texts, lists, a matrix, a nested mapping (`param_grid`,
  `class_weight`, ColumnTransformer's entries), another estimator (`{"@make": "Ridge", "alpha": 1.0}`), a list of them,
  and named steps, "drop" and "passthrough" included.
- **An estimator as an answer is a state.** `"GridSearchCV.best_estimator_"` answers one, `"VotingRegressor.estimators_"`
  one an item, `"Pipeline.named_steps"` one a step in the steps' order; a later node names it in `"@state"` like any other.
- **A table is an X.** `{"@table": {"age": {"@input": 1}, "height": {"@input": 2}}}` gives columns by name;
  `{"@table": ["age", "height"], "@input": 1}` names a matrix's columns. ColumnTransformer then takes columns by name.
- **Saved programs** carry the nodes, which make and fit the estimators again at a run, or a fitted state by value (lane
  w1098, 2026-12-29; written, not compiled, not run): `src/autograd/program_states.mojo` writes each state a node names once
  into the file's table (record version 4, `program_table.mojo`), an estimator of the caller's own that the program changes and
  a program an argument names by its path included, and a load makes each once and binds the nodes to it. No file holds a
  handle, and one that does is refused. A Program of the caller's own is a node too (`"Program.run"`; lane w1098a): it goes in
  by its saved state, four parts of the session member (`session_member.mojo` `_export_program`), its own table within it, and
  the loaded one runs in a session of its own. A state is freed with the last program of the session that uses it. A file of
  another release is refused, both versions named, before a state is made; a path of a data file, or of a UserStateSpace's
  programs, stays a path. `Program.save`, `save_training` and `save_control` share the table; `distribute` and
  `partition` carry the states as words. Decided by `identity.w1098.*`, `tests/native/program_states_check.mojo` and
  `checks/native_tests/program_table_check.mojo`. What each node kind referenced: `~/mojolearn-evidence/w1098/references.tsv`.
- **Every language**: no new entry or method; the three Session methods of part (b).

**What a language calls (the public form; lane w888 bound it, lane w897 generates it).** `Session.function` alone, with the
binder of every function (`autograd/function_bind.mojo` AN ESTIMATOR'S NODE); an adapter binds nothing:

| written | the one C method, `function(function, positional, arguments)` | answer |
|---|---|---|
| `s.PCA(n_components=3)` | `"PCA"`, none, `{"n_components": 3}` | `state` |
| `.fit(x)` | `"PCA.fit"`, `[state, x]`, none | `state` |
| `.fit_transform(x)` | `"PCA.fit_transform"`, `[state, x]`, none | the array, then `state` |
| `.transform(x)` | `"PCA.transform"`, `[state, x]`, none | the array |
| `.components_` | `"PCA.components_"`, `[state]`, none | the attribute |

The object holds the session, the class name and the NEWEST state tensor. The answer's `state` says which output
replaces it (Python's own object semantics); the first `leading` outputs are what the method returns, a call that answers
the state alone returns the object, and `classes` names the class of an output that is an estimator. The method's
arguments go by position in its reference's order or by name, the reference's (a vectorizer's `raw_documents`) or the
core's; the core binds them by the signature the schema's generator writes for each class and method. An estimator of the session given to
another, or to a function, goes as it is: by its settings while it is unfitted, else its state is lent to the call, its fit
with it (autograd/member_node.mojo AN ESTIMATOR GIVEN AS A VALUE; a fitted one of the caller's own goes by its saved words,
and one the library does not save is refused by its class's name). An answer of texts is no tensor's value: the node answers
beside it the output `<name>.@texts`, and Session.function_value answers them. Settings go by position too: `s.PCA(3)`.

**What it costs** (per site: `costs.tsv`). Beyond the single call: one descriptor per lent array; one word of four bytes
for an answered state; one question per state made (where it runs). A function node pays one compare. Not resolved by
this lane: a node's call goes through the C entry by name of its arguments, as any adapter's call does, so it costs what
that call costs; a node per row or per batch is the caller's choice, not the mechanism's.

### (f.c) Backward

One line a method, in the table of the class's family (lane w1110e: `<family>/rule_rows_<name>.mojo`, over
`src/autograd/member_family.mojo`, which holds the forms every family has; `src/autograd/rule_rows.mojo` lists the
families): `methods|form|attribute|parameters|link`. A rule is a program of
session operations over the fitted attributes, read once per binding. The forms: `over`, `times`, `matrix`, `same`,
`curve` (scalers, selections, elementwise maps); `project`, `expand`, `solve` (decompositions); `linear` with a link;
`kernel` (rbf, linear, polynomial, sigmoid; ridge, machines, Gaussian process mean, Nystroem, label propagation);
`normal`, `density`, `quadratic` (log densities, class probabilities, distances of a covariance); `centres`;
`polynomial`, `splines`, `layers` (a multilayer perceptron). The kit: `src/autograd/member_family.mojo`,
`member_rule_kit.mojo`, `member_rules_score.mojo`, `member_rules_series_kit.mojo`.

`net`: a network layer, whose rule is ONE node, the class's own `backward` over the same state and the incoming gradient
(`sequence/rules_layers.mojo`): LayerNorm, the convolutions, the pools, the batch norms, Dropout2d, BasicBlock, GCNConv,
SAGEConv, MoEBlock, the Mamba blocks and TransformerBlock. A layer keeps its last forward only: a backward through an
older one is refused by name, and so is a `backward` node with no forward before it in its graph. An embedding's input has
no gradient; `Embedding.backward` is the table's. `Sequential.loss_and_grads(X, y, input_grad=True)` answers the gradient
of its input, and is differentiable as a node.

**Through a fit** (`glm/rules_closed_fits.mojo`; PCA's `decomposition/rules_components.mojo`), to the X and y the state was fitted on: StandardScaler.transform,
PCA.transform (kept eigenvalues well separated from the others: a guard refuses a tie), Ridge.predict and
LinearRegression.predict (a guard refuses a singular scatter). Any other rule over a state fitted on a tensor that
requires a gradient is refused by name: "fit any other on detached tensors".

**Through a fit that solves a stationarity condition** (`glm/rules_implicit_fit.mojo`, the kernels' `kernel_methods/rules_kernel_fits.mojo`, lane w1100, 2026-12-29; written, not
compiled, not run): the implicit function theorem at the fitted coefficients, one linear solve with the fit's own Hessian
(`linalg.solve` as a node; a rule's program holds no loop, so no conjugate gradients), never the fit's iterations.
LogisticRegression (two classes, an L2 penalty or none), PoissonRegressor, GammaRegressor, TweedieRegressor, Ridge and
LinearRegression with sample weights, Lasso and ElasticNet on their active set; to the fit's X, y and sample_weight;
through predict, decision_function, predict_proba, predict_log_proba, and through `coef_` and `intercept_`, which are
nodes with a rule now (a fitted attribute is differentiable through its fit alone). A classifier's labels and the sample
weights stay beside X as what the state was fitted on (`ops_api.mojo` `_member_take`, `MemberHeld.fitted_ids`). The guard
refuses a fit that is not at its stationary point, a singular Hessian and a lasso coefficient at the edge of its active
set. More than two classes have the softmax Hessian with its gauge held at the fit's own sum of 0 (`_class_rule`, audit
w1100b), and the penalty's strength given as a tensor its gradient. Not served, each for its reason in the module's
note: more than two classes with an L1 share, several targets. KernelRidge.predict
has its rule through the closed dual fit (the same file, `_kernel_ridge`: one solve with K + alpha I, the kernel's own
pull on both sides of K(F, F)), for the linear, rbf, poly and sigmoid kernels. SVC.decision_function (two classes) and
SVR.predict have theirs on the free support vectors (`_machine_rule`, audit w1100b), with a guard at the edge of the
support set. A Gaussian process's fit has none: its hyper-parameters move with the data by the likelihood's second
derivatives, which need the kernels' own, and no kernel answers those; the refusal says so. Decided by
`identity.w1100.gradient-fit-*` (`verify_lanes.d/composition_w1100.json`) and the fault arms `w1100-fit-*`.

A method without a line refuses `backward`, before any gradient is written, naming the method and its class's reason.

### (f.d) The refactor list (C9)

**Rule used to decide.** A fold is made where one whole step hands its block to the next. Where the member call already
sits in a loop over candidates, folds, units, rounds or features, it is already one direct native call through a resolved
entry (`member_call(plan.member, ...)`); replacing it by a node would add work in the loop, so it stays, and only a
duplicate helper around it is folded.

**Done by this lane: Pipeline.** Its steps are resolved once, when the state is made (`PipeNodes`, `MemberChain`); the
private chaining (`meta_through_block`, `_through`, `_next_step`, `_no_column`, `_pipe_on_device`, `pipe_first_step`,
`_take_notices`, `pipe_free_states`) is deleted. Bits: unchanged by reading (the same calls in the same order on every
column).

**F1 to F4 are done by lane w892 (2026-12-25; written, not compiled, not run), one row of F2 excepted.** The tables below
say what each site was and became; the cost rows are `~/mojolearn-evidence/w892/costs.tsv`. Bits: unchanged by reading.

| fold | state | verify test beside its one test; fault arm |
|---|---|---|
| F1 | done, five sites; `member_step_block` is inlined too, so no site gained a call | `identity.w892.composed-target-and-union`; `w892-target-wrong-entry` |
| F2 | done, three sites of four; `vote_codes_into` is inlined, not called | `identity.w892.composed-stacking`; `w892-stack-stale-member` |
| F2, `member_f32_block`'s rounding loop | **not folded**: `member_convert` adds, per float64 member, a call, one small allocation (its verdict words), the dtype tests and the task count, which the loop does not pay; whether splitting the pass over the cores wins that back is a measurement (OPEN_WORK_0.9.2.md section G) | none |
| F3 | done; Ridge answers float32, so `identity.judged.regressor-chain` does not enter the branch: the new test does | `identity.w892.composed-chain`; `w892-unit-answer-skipped` |
| F4 | done, both sites | `identity.w892.composed-nuisances`; `w892-propensity-export-skipped` |

Each new test (`verify_lanes.d/composition_w892.json`) reads back the composed estimator less its steps called one after
another, 0 in every place. It is one test and not a `same_as` pair: a digest names its class and method, so the digests of
two classes never agree (`tools/ops/gen_verify_table.py` `check_same_as`).

**The four lanes below were re-read against that rule (lane w887, follow-up). Each is mechanical: do what the table says
and nothing else.** For all four: paths are under `src/`; the edited function keeps its name, arguments and callers
unless the table deletes it; every refusal keeps its words; every `_ = len(...)` that keeps a buffer alive stays after
the last call that reads the buffer. The report repeats the table with, per site, what the code now does. A site whose
code no longer reads as "today" says is reported, not guessed. The folds this list had before and that the rule
forbids are named under "Read again and retired".

**Lane F1: unions and targets.** Files: `core/member_chain.mojo`, `ensemble/meta_union_run.mojo`,
`ensemble/meta_ttr_run.mojo`.

| site | loop it sits in | today | do | cost after |
|---|---|---|---|---|
| `member_chain.mojo` `member_step_through`, the line `var k = max(member_outputs_of(plan, asked, operation), 0)` | steps of one call | the width written in place | new `@always_inline def member_step_width(plan: MemberPlan, mut asked: MemberCall, operation: Int) raises -> Int` holding that expression and its comment; called here | the same question |
| `meta_union_run.mojo` `_entry_width` (calls in `union_transform`, `_union_device`, the two width sums) | entries, once per call | the same expression | delete it; its callers call `member_step_width(plan, asked, MEMBER_OP_TRANSFORM)` | the same question |
| `meta_ttr_run.mojo` `_through`, the line of `k` | none | the same expression | `member_step_width(plan, asked, operation)`; its refusal of 0 columns stays | the same question |
| `meta_ttr_run.mojo` `_take` (two calls in `ttr_fit`) | none | a copy of `member_step_notices` | delete it; call `member_step_notices(plans[u], state, u, out.owner, out.notices)` | the same |
| `meta_ttr_run.mojo` `ttr_predict`, from `var pred` to `_ = len(pred)` | none | an 8-byte block for any dtype, a call, a second block, a pass that converts | `var pred32 = List[Float32]()`, then `member_step_block(plans[0], reg, MEMBER_OP_PREDICT, n, k, dtype, pred32)` | a float32 regressor: one block and one pass fewer; another dtype: the same |

The one test: `identity.judged.transformed-target-regressor`. Do not touch: `_entry_run` (it is one staged call into the
entry's own dtype, inside a task per entry), `_union_device`'s calls, the placements, `union_sparse_decided`,
`_not_inverse`. Bits: unchanged (the same calls; the same single rounding).

**Lane F2: stacking and voting.** Files: `xtrees/trees_meta_vote_run.mojo`, `ensemble/ensemble_member.mojo`.

| site | loop it sits in | today | do | cost after |
|---|---|---|---|---|
| `trees_meta_vote_run.mojo` `_member_codes_into` (two calls there, two in `xtrees/agnostic_values_run.mojo`) | members | builds the call, narrows int64 codes once, catches | its body inside the `try` becomes `def vote_codes_into(plan: MemberPlan, state: Int, operation: Int, dtype: Int, rows: VoteRows, dst: Int) raises`; `_member_codes_into` is that call under its `try` | one direct call to a body in the same file |
| `ensemble_member.mojo` `_codes_into` (calls in `_label_block` and four predict and score bodies) | members, or none | the same body | its body becomes `vote_codes_into(slot[].plans[u], state, MEMBER_OP_PREDICT, slot[].pred_dtype[u], rows, dst)`; the plan is passed by reference, never copied | the same; the int64 block is no longer filled with zeros first |
| `trees_meta_vote_run.mojo` `member_f32_block`, the loop `words[i] = wide[i].cast` | members, once per float64 member | a serial pass over rows x columns | `member_convert(Int(wide.unsafe_ptr()), MEMBER_F64, m.cols, Int(words.unsafe_ptr()), MEMBER_F32, rows.n, m.cols, False)` | the same pass, split over the cores |
| `ensemble_member.mojo` `_take_notices` (five callers) | fitted units | a copy of `member_step_notices` | delete it; each caller calls `member_step_notices(plan, state, u, slot[].notice_owner, slot[].notice_words)` with the arguments it has | the same |

The one test: `identity.trees-stacking-clf`. Do not touch: `stack_place_run`, `_stack_meta`, `_predict_stack_rows`, the
fused forest vote, `vote_rows_point` and the pins, `_forward_best`. Bits: unchanged (one rounding of each word, as now).

**Lane F3: one unit's answer.** File: `ensemble/ensemble_member.mojo`, `_unit_answer` only.

| site | loop it sits in | today | do | cost after |
|---|---|---|---|---|
| `_unit_answer` (seven callers: the chains' fit and predict, one-vs-one, the threshold tuner) | units: chain links, class pairs, folds | an 8-byte block, the call, a second block, a pass that converts | in the branch that exists (`elif said == MEMBER_F64:`), in place of `dtype = MEMBER_F64`: allocate `answer` (float64, `max(n * cols, 1)`), stage the call, point `call.dst` at `answer`, call, return `cols`; every other line stays | float64 units: one block and one pass fewer; the others: unchanged, no compare added |

The one test: `identity.judged.regressor-chain`. Do not touch: the callers, the row gathers, `_merge_rows`,
`_class_rows`. Bits: unchanged.

**Lane F4: one reader of an export.** File: `causal/nuisance.mojo` only.

| site | loop it sits in | today | do | cost after |
|---|---|---|---|---|
| `logit_fit` and `linear_fit`, each from `call.block = ...` to its `unsafe_memcpy` | nuisance models: arms x folds | EXPORT, a check of the count and dtype, a copy of the words | one `@always_inline def _exported(plan: MemberPlan, mut call: MemberCall, block: Int, count: Int, who: StaticString, noun: StaticString, dst: F32P) raises`, with the literals "LogisticRegression", "weights" and "linear", "coefficients" (no string is built unless it raises) | the same calls and the same copy |
| the same two, the read of MEMBER_BLOCK_SCALARS | the same | EXPORT, the first float64 word if given | one `@always_inline def _exported_scalar(plan: MemberPlan, mut call: MemberCall, absent: Float64) raises -> Float64` | the same |

The one test: `identity.fn-causal-uplift.xlearner-propensity`. Do not touch: `logit_proba`, `linear_predict`, the order of
the two exports, the `finally` that frees the state. Bits: unchanged.

**Read again and retired**, each because the rule forbids it (read a second time at the code by lane w892: agreed, all
four):

- `_entry_run` and `_union_device` onto `member_step_through`: it asks a step's width itself, and a union has asked it
  already to size its answer: one question more per entry.
- `_predict_stack_rows` in float32: the placement (`XT_SCATTER`) writes float64, and `transform` answers it; a float32
  placement is a second kernel of one operation (requirement 1).
- The nested regressor's OUTPUTS question: RANSAC, its only holder, fits once and predicts once per trial, so keeping
  the width at the fit moves the question and removes none.
- The conformal wrappers' fold predictions called directly: the named call casts X, checks the state, packs the call's
  words and writes the one NaN word. A direct call for one case leaves the named call beside it: a second path.

**Already direct, no fold:** `_forward_best`; the searches' `_offered`, `_member_score`, `_respond` (candidates x folds;
they carry the pins); `rfe_member_importances`; `trees_ada_fit_run.mojo` `_member_fit`, `_member_predict` (rounds); the
AutoARIMA search; the graph and spectral entries' inner k-means and neighbours; `member_set_run.mojo` itself.

**For lane w886 (one body): mathematics seen twice.** Not folded here.

| what | where |
|---|---|
| the composed score (accuracy, R2 of a predict) | `ensemble/meta_pipeline_run.mojo` `meta_score_composed`, `core/member_host_door.mojo` `_score_composed`, against `metrics.accuracy_score`, `r2_score` |
| the logistic sigmoid and softmax | `glm/estimators_impl.mojo` `qn_sigmoid_kernel`, `qn_softmax_kernel`, against `special.expit`, `special.softmax` |
| the log of a probability block | `meta_log_in_place` against the class's own `predict_log_proba` |

### (f.e) What follows

- **T-f1.** Lanes F1 to F4 above: written by lane w892, not compiled, not run; one row of F2 waits for its measurement.
- **T-f2 to T-f6: written by lane w887 (2026-12-25), not compiled, not run.** Verify tests:
  `verify_lanes.d/composition_w887b.json` (seven, every answer by hand) beside the ten of `composition_w887.json`; the
  native check `tests/native/session_member_device_check.mojo`; fault arms `w887-map-factors`, `w887-fit-means`,
  `w887-answered-first`, `w887-table-columns`, `w887-lent-zeros`.
- **T-f2, more rules.** (f.c). Smooth maps that still have no rule, because none is written and not because the
  mathematics forbids it: the five copulas' densities, a kernel object called alone, the spherical transforms,
  PolynomialCountSketch, a Gaussian process whose kernel is an object, KernelDensity with a kernel other than the
  Gaussian, the kernels laplacian, cosine and chi2, a periodic SplineTransformer. Lane w899 wrote these rules (merged):
  after it only VariogramModel, MinMaxKernel, CompoundKernel and the vector spherical transforms in the "schmidt" norm
  were without one. Lane w1097 (2026-12-29; not compiled, not run) wrote these four, `spatial.geometric_slerp` and
  `special.sph_harm_y`, and the gradient in a kernel's free numbers: `clone_with_theta(theta)` of a tensor, by the
  kernel's own `eval_gradient`. Verify tests: `verify_lanes.d/composition_w1097.json`.
- **A setting that is a tensor (lane w1097).** `{"@new": {"psill": {"@value": 0}}}` (autograd/member_node.mojo). Rules read
  VariogramModel's psill, range and nugget and a kernel's theta; a backward that needs any other setting, or the settings
  of a model that was then fitted, is refused by name. A kernel's theta and its rows may move together: the rule is bound
  once, each free number read at its place in theta (audit w1097a).
- **Derivatives under another name (audit w1097a, 2026-12-29; not compiled, not run).** Refused though the library had them:
  the laws' median, support, interval and stats; a layer's function whose `_backward` stands beside it; the options and their
  Greeks; `optimize.rosen`; running sums and products; the functions and `fit_transform` that scale rows by themselves; two
  covariances, an area, a divergence; a kernel's `diag`. Each in its family (training/rules_forwards.mojo, mcrisk/rules_options.mojo,
  optimize/rules_rosenbrock.mojo, signal/rules_running.mojo, x_prep/rules_scales.mojo, covariance/rules_empirical.mojo,
  metricsfn/rules_areas.mojo) and lines in the tables of metricsfn/rules_quantiles.mojo and the estimators' rules; verify tests `verify_lanes.d/composition_w1097a.json`. What stays
  refused, by the mechanism each group needs: `special` and complex pairs, the matrix functions of `linalg`, filters'
  designs, order statistics (the forward has to say which element it picked), solvers at an active set, forecasts.
- **Rules by formula (lane w1106, 2026-12-29; not compiled, not run).** A rule states its function's formula and
  autograd/function_rule_state.mojo writes the backward and its guard. Families, each with its functions (the list is
  autograd/rule_rows.mojo's): fits and likelihoods of the laws, discrete laws, samples, laws of matrices, filters as
  numbers, rotations, special functions with more axes, matrix functions, interpolate's fits, constrained problems, ndimage's
  extremes and ranks, functions of a table of rows. A method by its own formula: the form `stated` of autograd/member_family.mojo. An
  estimator's score: autograd/member_rules_score.mojo. An estimator over others is run as its members' nodes when its rows
  require a gradient: autograd/member_compose.mojo. Survival models, spatial filters, inverse maps, predictive deviations and
  treatment effects in X, from the answer and the fitted numbers: survival/rules_hazards.mojo, signal/rule_rows_transforms.mojo,
  x_prep/rules_transformers.mojo, decomposition/rules_components.mojo, causal/rules_effects.mojo. Answers made after a
  discrete choice that is held: sparse codes (decomposition/rules_codes.mojo), tails (mcrisk/rules_tails.mojo), rankings
  (metricsfn/rules_scores.mojo), patches (image/rules_patches.mojo), conformal intervals (conformal/rules_intervals.mojo);
  a hierarchy's heights: hierarchy/rules_heights.mojo; hyperrectangles: spatial/rules_points.mojo. Tests:
  `verify_lanes.d/composition_w1106*.json`. Open: forecasts, the other `fit_transform`, and names left in most of the groups
  above.
- **Networks, sequences and programs (lane w1106i, 2026-12-29; not compiled, not run).** A recurrent estimator and
  CNNClassifier are run as the session's own operations (autograd/member_compose_nets.mojo); a block fed token by token as its
  forward of the whole sequence (member_compose_blocks.mojo); a captured or imported program as the operations it holds, a loop
  as many rounds as the call went (member_compose_programs.mojo). `Sequential.backward(X, grad_out, of=)` is the gradient of a
  model's forward, predict or predict_proba by the fit's own rules, and the rule of those nodes. The losses and the backwards of
  `training` and `neuralops`: training/rules_backwards.mojo and neuralops/rules_networks.mojo. Open: `Sequential.sliding_window_inference`, and `lengths`,
  `graph` and float16 of a model's predict.
- **Sparse matrices, graphs, portfolios (lane w1106e, 2026-12-30; not compiled, not run).** A rule reads a sparse argument by its
  three parts (autograd/function_rule_parts.mojo; autograd/ops_api.mojo `_function_parts`) and differentiates its STORED VALUES, the
  pattern fixed, as PyTorch does. `sparse.linalg`: a solver's backward is one solve with the transpose, the same three arrays read
  the other way (function_rules_sparse.mojo). The constructions of `sparse` ask the function itself for the place of each number
  (function_rules_sparse_make.mojo). A path's length moves with the edges of the route found (function_rules_graphs.mojo). Columns
  and rows, sums of shards: function_rules_columns.mojo. Portfolios by their optimality conditions, nca, bioequivalence, t-test
  scores: portfolio/rules_portfolio.mojo, pharmadev/rules_studies.mojo, x_prep/rules_marker_genes.mojo. New rows placed by NMF, LatentDirichletAllocation, Isomap, LocallyLinearEmbedding, ComBat:
  decomposition/rules_placed.mojo, combat/rules_sites.mojo.
- **What a condition or a formula names (lane w1106g, 2026-12-30; not compiled, not run).** An answer that solves something moves by
  the condition it meets, its iterations unread: roots and minima by the program's own derivatives at the point
  (optimize/rules_finders.mojo), penalized paths (x_linear/rules_paths.mojo), CVaR portfolios (portfolio/rules_cvar.mojo) and
  dose-response fits (pharmadev/rules_doses.mojo), embeddings,
  factorizations (decomposition/rules_embeddings.mojo) and orbits (astro/rules_orbits.mojo). By their formulas: simulated paths and prices for the draws made
  (mcrisk/rules_paths.mojo), images and steps of a field (image/rules_fields.mojo, pde/rules_field_steps.mojo), trees, intervals, scores and drawn rows
  (hierarchy/rules_trees.mojo, conformal/rules_intervals.mojo, bayes/rules_chains.mojo, survival/rules_survival.mojo,
  resample/rules_drawn.mojo). `lsqr` and `lsmr`: one more solve of the kind with the transpose. A tensor given for a VALUE of a
  function whose rule reads it (a strike, a rate) is an array of the rule. Causal effects go through the models the learner fitted,
  which its attributes `models_`, `models_final_` and `featurizer_` show, for any treatments (`categories_`), and an inverse
  probability or a matching estimate moves with the outcomes: member_compose.mojo. Refused in words: an answer that did not converge,
  two eigenvalues that are one, a program with several solutions, alternating dictionaries, registrations.
- **The session's silent zeros (lane w1097's inventory).** No function or estimator node had one; eleven operations of the
  Session did. The parameters of `gamma_sample` and `poisson_sample` now refuse at the backward that needs them; the
  counts of the three count likelihoods and the weights of the losses refuse at the call, as PyTorch's losses do.
- **T-f3, through a fit.** Four closed solutions. Any other fit on a tensor that requires a gradient is refused by name.
- **Through a fit an optimizer ended (lane w1106d, 2026-12-30; not compiled, not run).** Where a fit minimised an objective
  that is a recursion over the data, its second derivatives are not written by hand: the class states its objective and its
  answer as session operations, and the deriver of autograd/function_rule_state.mojo is applied to the objective and then
  once more to what it wrote (every adjoint it writes is a form it accepts; `linalg.solve` of two matrices is now one of its
  steps). The gradient is the answer's own less the fitted parameters' part, by the implicit function theorem.
  tsa/rules_series.mojo: `predict` of the theta models and of ETS in the series of `fit(y)` (a fit given y alone
  is a kind of its own). kernel_methods/rules_process.mojo: `GaussianProcessRegressor.predict` in the training rows and
  targets, the kernel's fitted numbers included, for kernels made of RBF, RationalQuadratic, DotProduct, ConstantKernel and
  WhiteKernel. The guard is computed from the statement itself: the Newton decrement of the stated objective at the fitted
  numbers (a fit that stopped early, a number on a bound, a model the settings do not name), the Hessian's singular values,
  and the stated answer against the answer given; so a statement that is not what the fit minimised refuses and never gives
  a wrong gradient. Tests: `verify_lanes.d/composition_w1106d_*.json`.
- **More of them (lane w1106h, 2026-12-30; not compiled, not run).** ARIMA and AutoARIMA (the exact Kalman likelihood,
  its stationary start by one solve; AutoARIMA by the order its search chose), GARCH, UnobservedComponents (the exact
  diffuse filter of a level, a trend and an irregular component), `forecast(y, h)` in one call, the bounds of the
  intervals (a bound is the forecast plus a quantile times a deviation made of the fitted numbers), and a model a search
  chose (the rule is of the model kept, which is part of what it is bound with: rule parameters that read a fitted
  attribute's whole numbers or texts). A parameter the optimizer left on a bound is told by the bound's own number, bit
  for bit, never by a tolerance, and is held there where the objective rises into the box; the implicit function theorem
  is taken in the others (GARCH, ETS, a Gaussian process' kernel, whose fixed numbers are constants). A fit whose gradient
  is a forward difference stops half a step from the stationary point, which the guard allows for. Each class is a module
  beside `tsa/rules_series.mojo` over `autograd/member_rules_series_kit.mojo`. Tests: `verify_lanes.d/composition_w1106h_*.json`.
  Open, each on an output its engine does not give yet: cuML's Holt-Winters (the fitted initial states) and the
  Prophet-style forecaster (exact zeros of the changepoints' slopes; its features as numbers).
- **Integrals, steps, forms and fits (lane w1248, 2026-12-31; not compiled, not run).** The 73 names of integrate, interpolate, linalg,
  ndimage and spatial the capability audit found owed. The derivative of an integral, or of a filter by a user's program, is the
  same function over a program that answers the derivative (`optimize/program_slopes.mojo`, the user-model language's own adjoint
  form cut to what is asked), so no quadrature rule is written twice: `optimize/rules_quadrature.mojo`, `optimize/rules_program_windows.mojo`.
  `solve_bvp` moves by the implicit function theorem on its own collocation (`optimize/rules_bvp.mojo`). A step of a solver object
  is the flow of the equation over the step taken (`optimize/rules_steppers.mojo`): its workspace and its step lengths are held, their
  gradient 0 by that convention, and the state carries the derivative from step to step. Schur, QZ, Hessenberg, LDL and
  cosine-sine forms move by the equations that define them (`decomposition/rules_forms.mojo`), hulls and diagrams with the points
  that made each facet or vertex (`spatial/rules_hulls.mojo`), parametric and scattered fits with their knots
  (`interpolate/rules_fits.mojo`). Tests: `verify_lanes.d/{linalg_forms,spatial,ndimage,integrate,interpolate}_w1248.json`.
- **T-f4, estimators as answers. T-f5, tables.** (f.b).
- **T-f6, the device hand-off.** A session tensor on the device is copied once, on the device, into a hand-off slot that
  the member reads (`XP_DEV_LENT`). Who reads it: `predict` and the other prediction methods of every member whose
  kind-exact mask has MEMBER_DEVICE_X_PREDICT (41 member files name it), and `transform` of the kernel samplers and of
  the clusterers. Who does not: every fit (its admission reads the host), `score`, the scalers and decompositions called
  alone (they read a slot only inside a Pipeline or a union), a precomputed kernel, a member fitted over several
  devices, and most members on Metal (a Metal queue copies another context's finished buffer into one of its own, never the
  other way: the spectral, hierarchy, density and clustering members do so, audit w1025a; not run). An answer always comes home once: a
  member writes a host result. The copy on the device is not avoided: a slot is a buffer of the store that owns it.

**The seven requirements, for this part.** 1 and 2: a node calls the C entry of the single call, so there is one body;
a derivative rule is the one gradient of its map and uses session operations. 3: a single call pays nothing (no line
of its path changed, but the slot of a lent X, tested where a hand-off was already tested). 4: met for predictions on
CUDA and HIP; not met for fits, for scalers and decompositions alone, and for answers, as T-f6 says. 5: three Session
methods, no new C entry. 6: a new estimator is a node by its schema row; a rule is one text row. 7: Pipeline's private
chaining is deleted; F1 to F4 deleted the copies of its parts.

### The workflow, node by node

`identity.w887.composition-workflow`: `signal.sosfilt` (a function node), `StandardScaler.fit_transform`,
`PCA.fit_transform`, `KMeans.fit_predict` (forward only), a regression on the scores recorded with the session's
operations, `stats.ttest_ind` between two clusters' residuals. Beside it: `-gradient-pca-ridge`, `-gradient-scalers`,
`-gradient-logistic` (backward to the input), `-tree-forward-only` (a tree in the middle: forward runs, backward refused
by name), `-two-states`, `-nested-arguments`, `-estimator-program`, `-node-is-the-single-call`, `-pipeline-node`. Fault
arms: `w887-state-stale`, `w887-zero-gradient`, `w887-rule-factors`, and the recut `pipe-skip`.

### Owed rules of the searches, tables, steps and shuffles (lane w1250, 2026-12-31; written, not compiled, not run)

What the engine gained for them, beside the rules themselves (each in its family's own file):

- **A fit whose tensors are named** (`autograd/rule_door.mojo` RULE_FIT_NAMED): the arrays a state was fitted on reach a statement as
  `@fit:<argument>` (survival's weights, a conformal classifier's rows).
- **The settings a state was made with as tensors** (`autograd/member_family.mojo` `reads_settings`, `@set:<name>`): one step of an optimizer
  moves with its rate. `step_functional` is the step as a function; its output `state_before` holds the state the step started from.
- **A search written again step by step** (`optimize/rules_searches.mojo`): the call's record counts its evaluations (`RuleCall.extent`), and
  the chain is run again for that many with its decisions standing.
- **Shares asked of the training itself** (`x_cluster/rules_som.mojo`): the rows with 2^-60 I beside them, fitted once more.
- **Functions over an estimator taken apart** (`autograd/member_compose.mojo`, `shuffled` and `crossed`): permutation_importance and
  permutation_test_score as nodes of the estimator's own predictions, fits and metrics, at the function's own shuffles.

- **What an answer steps with is refused, never answered 0** (`autograd/function_rule_rows.mojo` `wants_only`): a statement names the
  arguments its answer moves with; a gradient in another (the scores of an uplift curve, the times of a survival curve, the gradients of
  Lion) is refused in the family's words. `perfect_uplift_curve`, `perfect_qini_curve`, `uplift_auc_score` and `qini_auc_score` take
  outcomes of 0 and 1 alone and have a reason instead of a rule (`core/schema/gradient_reasons.tsv`).
- **HistGradientBoosting's pair** joins the boosters' stages (`gbdt/rules_stages.mojo`); its leaves are read by `leaf_nodes`, which Python does
  not show.

Tests: `identity.w1250.*` and `identity.w1250a.*` (a value worked by hand and a central difference for every name); fault arms `w1250-*`,
`w1250a-*`.

## (g) A solver takes a program that calls the library (lane w1245, 2026-12-31; written, not compiled, not run)

The gap of part (c)'s last row: `usermodel/` refused every program that holds a function node, so no optimizer, root
finder or integrator could take an objective that uses the library. What was read first: every solver evaluates its
program inside its own kernel (131 call sites in 30 files); none hands a point out between two launches.

The mechanism, one for every solver: a solve is deterministic, so it is RUN AGAIN WITH THE ANSWERS IT WAS GIVEN.
- The asking evaluator (`usermodel/asked.mojo`) is the second implementation of what a solver's body asks of a program:
  it reads the answer of its k-th evaluation from the problem's tape, keeps the first point the tape has no answer for,
  and answers zeros from there on. It is a compile-time parameter of the body (`ASKS`), so the kernel every existing
  caller runs holds no statement of it, and each algorithm keeps its one body.
- The rounds (`optimize/asked_run.mojo`) run the operation, replay the program at each pending point through a Session
  (`usermodel/replay.mojo`: `Program.run`, and `Program.vjp_if` for the gradient: the program's own backward), add the
  answer to the tape and run the operation again, until no problem is pending.
- A row is checked when it is read (its kind and the bits of its point); a run that asks another point is refused.

Served: `optimize.minimize` with `method='L-BFGS-B'` and `'Nelder-Mead'`; the finders over one number and the initial-value
solvers (lane w1253, below); the functions of many points (lane w1256, below); since lane w1255 (2026-12-31, not compiled, not run)
the vector functions: `least_squares`, `leastsq`, `curve_fit`, `root`, `fsolve`, `fixed_point` and the solvers named after root's
methods, with the Jacobian of a vector program as one service (`usermodel/jacobian.mojo`: a pull a row). Every other
method and solver refuses in words that name those. The design, the cost and the call sites of every other family: `~/mojolearn-evidence/w1245/design.md`,
Served (none compiled or run yet): `optimize.minimize` by every method, its objective and its constraints (lane w1245: L-BFGS-B
and Nelder-Mead; lane w1254: the others, `optimize/asked_search.mojo`, one to three programs a problem, a Hessian's product by a
difference of two gradients); the finders over one number and the initial-value solvers (lane w1253, below); the vector
functions (lane w1255): `least_squares`, `leastsq`, `curve_fit`, `root`, `fsolve`, `fixed_point` and the solvers named after
root's methods, with the Jacobian of a vector program as one service (`usermodel/jacobian.mojo`: a pull a row); and the solvers
of many points a launch (lane w1256, below). Every other solver refuses in words that name those. The design, the cost and
the call sites of every other family: `~/mojolearn-evidence/w1245/design.md`,
`left.txt`.

THE REPLAY ON SLOTS (lane w1252, 2026-12-31; written, not compiled, not run). The point and its answer no longer pass
through host memory, on any column.
- A Program's `run` and `vjp_if` take THE LIBRARY'S OWN LEND (`core/device_array_rule.mojo` DEVICE_ARRAY_OWN, the record a
  function node is lent by; word 4 says how many words of the lender's buffer stand before the array) for inputs,
  seeds and destinations: `autograd/program_slots.mojo`, one body generic over the executor, so NVIDIA, AMD, Apple and
  the CPU library run the same statements. An input's leaf is the lent words (the executor names the lender's buffer
  for the call); a program that may write an operand in place is given a device copy; an answer is copied once, on the
  device, into its destination. A caller's device tensor keeps its own route (`program_device_execution.mojo`,
  unchanged, Apple refused there: DLPack hands out no Metal address).
- `vjp_if` given the program as its own condition and otherwise runs no decision: one recorded replay, the function
  nodes' rules bound on its tape (`autograd/ops_api.mojo` `_function_graph`).
- The tape keeps itself (`usermodel/asked.mojo`): the cell that asks writes the row's head; the replay reads the point
  in the row and writes the answer into it. The rounds (`optimize/asked_run.mojo`) lend the operation everything it
  reads and writes, once, and bring home the info rows alone.
- THE ONE INTERFACE a solver family calls is `usermodel/replay.mojo` (`ProgramReplay`: `variables_are`, `evaluate_slots`,
  `pull_slots`, `crossed`, `close`). A program of several values has its derivative there too: `pull_slots` answers products with
  J^T, a cotangent each, of one replay. The operation's request goes up once a solve, not once a round. Its contract is that file's first note. Records: `~/mojolearn-evidence/w1252/`.

MANY POINTS IN ONE LAUNCH (lane w1256, 2026-12-31; written, not compiled, not run). `optimize.elementwise`, the quadratures, `differentiate`
and `odr` evaluate a program at many points a launch and keep their state between launches, so nothing is run again: a launch's body
is run twice, EV_ASK then EV_TAKE (`optimize/points_asked_cells.mojo`; the plain body, EV_PLAN, holds no statement of it), and the points
its units asked are replayed between (`optimize/points_asked_run.mojo`): together in one replay where the program is elementwise in its
points, else one replay a point; decided once a program. Which evaluator a call takes is decided at admission
(`optimize/points_asked_plan.mojo`). Records: `~/mojolearn-evidence/w1256/`.

THE FINDERS OVER ONE NUMBER AND THE INITIAL-VALUE SOLVERS (lane w1253, 2026-12-31; written, not compiled, not run).
- `minimize_scalar`, `fminbound`, `brent`, `golden`, `bracket`, `root_scalar`, `brentq`, `brenth`, `bisect`, `ridder`,
  `toms748`, `newton` (`optimize/asked_one.mojo`): the chain of points runs on the host on every column, so an evaluation is
  a replay where the point is chosen and nothing is run again.
- `solve_ivp`, `odeint`, the solver classes, `ode` (`optimize/asked_ivp.mojo`), `sdeint` (`sde/asked_run.mojo`) and `solve_dde`
  (`dde/solve_body.mojo` `dd_asked`): ONE STEP is run again (`optimize/asked_step_cells.mojo`). The workspace is kept before a
  step and put back where the step asked what its tape does not answer; the tapes stand behind the call's float block, where
  the kernel and the session both reach them, and grow when a step asks more than they hold.
- Records: `~/mojolearn-evidence/w1253/`.

THE DERIVATIVES A SOLVER READS (audit w1253a, 2026-12-31; written, not compiled, not run): the door pulls (`pull_slots`: m products
with J^T of one replay), so a program of several values has its Jacobian there, a row a value, written where the tape lies.
- An implicit method without `jac` asks f's rows (`STEP_ASK_SLOPES`); `solve_bvp` without `fun_jac` or `bc_jac`, `check_gradient` of
  several values and `odr`'s responses ask theirs in their own launches (`pa_gradient`); `sdeint` by `milstein` reads g's.
- `solve_dae` and `consistent_initial_conditions` (`dae/system.mojo`, ASKS): one pull an equation has both dF/dy and dF/dy'; a mass
  matrix's program is pulled with y' laid as the cotangent in the row's own point.
- `noise_type='additive'` of such a g is checked by asking it at three states: its instructions do not say what a function reads.
- J v has no entry (a session has no push): `krylov` and `tr_solver='lsmr'` multiply by the rows of one Jacobian a model.
- THE GRADIENTS OF THESE SOLVES (lane w1265, 2026-12-31; written, not compiled, not run). `sdeint`, `solve_dde`, `solve_dae` and
  `consistent_initial_conditions`: the backward pass in rounds, one pull a reverse sweep (`STEP_ASK_PULLS`, `optimize/asked_stepper.mojo` THE
  BACKWARD PASS). `solve_ivp`, `odeint`: the discrete rules ask the saved program's Jacobian as they did; the continuous adjoint by `BDF`,
  `LSODA` and `Radau` takes its Newton matrix from the pulls of f alone. `solve_bvp`: a question a place (`ProgramQuestion`). The
  quadratures: the program's slopes as a form of it, one pull a node (`optimize/points_form.mojo`). `find_minimum`, `differentiate`, `odr`:
  second derivatives as differences of two pulls, step 0.0049 max(1, |x|), about four digits.
- Not served: the gradient of `differentiate.hessian`, a third derivative: refused in words. Records: `~/mojolearn-evidence/w1265/`.

THE GLOBAL SEARCHES AND THE LAST HELPERS OF `optimize` (lane w1264, 2026-12-31; written, not compiled, not run), by the two forms above.
- `differential_evolution`, `brute`, `direct`, `shgo`'s sample, `approx_fprime`, `check_grad`: a launch asks, one replay of its points, a
  launch takes (`optimize/many_asked_cells.mojo`, `many_asked.mojo`, over `points_asked_run.mojo`). The constraint of the first and of `shgo` too.
- `line_search`, `basinhopping`, `dual_annealing`: rounds (`optimize/asked_search.mojo`). A walk's whole local search is ONE ASK of a kind
  of its own, answered by `minimize` (`optimize/asked_walk.mojo`), so no local method is instantiated in the walk's kernel again.
- `minimize`'s `return_all`: the iterates are read from the steps the rounds save.
- Records: `~/mojolearn-evidence/w1264/`.

# Cross-language device interoperability, and what Python still does (2026-12-22)

Andrew, 2026-12-22, on a source audit he pasted (run against integration commit 4c395907c2): "add it to a planning
document and implement it at appropriate time. i do not want to lose this plan". This file is that plan. The audit's
text is kept whole in the appendix; nothing in it is dropped. It was a source-level audit: no code was changed and
no installed-package or GPU test was run, so every finding below is to be confirmed by reading and by a run before
it is fixed. This plan sits under AGENTS.md part 2 ("The core is Mojo only", "The interface hierarchy", "No
duplicates") and beside `REFERENCE_ALIGNMENT_2026-12-21.md`.

## What is already right (keep)

- The common C interface is the architecture, and it stays. Single-cell workflow planning, reading `.h5ad`, model
  import and `run_torch` are exposed through it in all ten languages (Python, C, C++, Rust, Go, Julia, MATLAB, R,
  Mojo, Lean). That is API exposure; run-time parity across the languages is NOT yet shown (item 4).
- The C interface already carries DLPack and caller-owned NVIDIA and AMD device buffers.
- Building pandas, AnnData and framework objects is the adapter's own work and stays in each adapter. MAX's explicit
  `to_array()` copy to the host stays: the caller asked for a host array.

## The four items

### 1. Complete cross-language GPU buffer interoperability (the biggest gap)

Today only Python does, for the user: determine the output shapes, allocate framework-native GPU output tensors,
synchronize the framework, pass input and output buffers together, return framework-native tensors. C++'s
`run_torch` forwards the tensor collection it is given, and a caller using device memory must supply the output
buffers. The same method name is not the same capability.
- Target: one shared, language-independent DEVICE EXECUTION interface in the core, behind the C interface: typed
  output descriptors (shape, dtype, device, bytes) asked once per program or model, core-allocated or
  caller-allocated device outputs by one rule, the synchronization the core needs done by the core, DLPack capsules
  in and out. Each language's adapter then wraps device tensors in its own idiom (Rust and C++ owners with
  destructors, Go explicit Close, Julia / MATLAB GPU arrays, R external pointers), generated from the one schema.
- One body: the Python path moves ONTO this interface in the same change (it must not keep a private second path).
- Care: descriptors are resolved once per model or program, never per call; nothing is added to a host-array call.

### 2. Move the remaining reusable data transformations out of Python

| Finding (file) | What to do | Weight |
|---|---|---|
| AnnData converts masks with NumPy (`python_capi/mojolearn_capi/adapters/anndata.py` :219-367) | the conversion moves into the core | medium |
| AnnData turns indexes into Python string lists (same) | do not materialize lists: pass the string column natively (Arrow-style offsets + bytes) | HIGH: millions of observation names |
| AnnData selects and rearranges result values (same) | reusable selections and reorderings move into the core (`src/formats/single_cell_plan.mojo` holds the shared single-cell logic) | medium |
| MuData materializes observation names as Python lists (`adapters/mudata.py` :108-126) | the same native string interchange | HIGH |
| The Torch front-end parses output shape metadata from JSON (`_runtime.py` :4041-4174) | typed native output descriptors (item 1 gives them) | low cost, but it is logic in Python |
| The Torch front-end synchronizes the whole CUDA device before execution | stream-specific synchronization, after a measurement (item 3) | measure |

A cheap NumPy view (a transpose) is not the problem; materializing Python objects per row is. Each move is "the core
does it, every language gets it", never a Python-only speedup.

### 3. Device copies and synchronization, with measurements

- The MAX adapter is described as copy-free; the Mojo implementation makes GPU-to-GPU input and output copies
  (`src/autograd/session_member.mojo` from :1469, `src/autograd/program_device_execution.mojo`). It avoids the host,
  which is valuable, but the documentation overstates it. FIRST: correct the public text to what is true (no host
  round trip; one device copy in, one out). THEN: measure whether the copies can be removed (borrowed device
  buffers for the duration of the call) and whether whole-device synchronization costs anything against
  stream-specific synchronization. No copy or synchronization is removed on reasoning: it is a GPU A/B on the same
  box (AGENTS.md part 3), which needs Andrew's word for the GPU time when we get there.
- PyTorch model import goes through ONNX: the adapter's qualification exports the PyTorch model to ONNX and imports
  that. The public text must say "exported PyTorch models (ONNX)" and not "any PyTorch model"; importing a
  `torch.nn.Module` directly is not claimed. (Consistent with the decision of 2026-12-21: real torch.nn objects stay
  within the whole-model adapter.)

### 4. Test equivalent framework workflows in every supported language

For each of the four workflows above (single-cell plan, read `.h5ad`, import a model, run it with device tensors): one
shared conformance case run by every language's suite from the installed package, host buffers and device buffers,
judged against the same answers; and a verify lane with a fault arm for the device execution interface. Exposure is
not parity until these pass.

### 5. The single-cell workflow runs in the core; a native AnnData-compatible container (added 2026-12-22)

Andrew, 2026-12-22, on a second note he pasted ("lets add this stuff, these refinements, to our plan"). Its table:

| What remains in Python | Assessment |
|---|---|
| Accessing Python AnnData objects | appropriate (stays in the adapter) |
| Constructing pandas DataFrames | appropriate (stays) |
| Assigning results to Python object attributes | appropriate (stays) |
| Converting indexes into Python string lists | should improve |
| Converting masks with NumPy | should move |
| Rearranging and selecting numerical outputs | review and migrate |
| Interpreting and executing the workflow plan | should move further into Mojo |
| Writing `.h5ad` files | MISSING: there is no shared native writer |

The architectural issue. Today, simplified: the Python AnnData adapter asks the core (through the C interface) to
CREATE the workflow plan; PYTHON INTERPRETS the plan; Python calls the core again to execute each estimator; Python
packages the results. So the workflow's execution logic lives in one adapter, and every other language would have to
write it again. The target:

    Python / R / Julia / Rust / Go / C++ / MATLAB
        -> C interface
        -> the core PLANS AND EXECUTES the workflow
        -> the core PREPARES the results
        -> language-specific object packaging only

That removes duplicated workflow execution across languages (one body: "No duplicates"; "The core is Mojo only").

What is added: a native, language-independent ANNDATA-COMPATIBLE CONTAINER in the core, behind the C interface:
- `read_h5ad` (exists) and `write_h5ad` (new: the shared native writer, written by our own HDF5 code as the reader
  is; files that AnnData and Scanpy read back, and that we read back to the same bytes of data);
- the fields `X`, `obs`, `var`, `obsm`, `varm`, `layers`, `uns`, `obsp`;
- sparse (CSR / CSC) and dense matrices;
- the shared single-cell operations, taking and returning the container;
- borrowed buffers where possible (no copy of `X` to wrap it; a caller's buffer stays the caller's).
A researcher can then run a complete AnnData workflow in Rust, Go, Julia, MATLAB or C++ without installing Python.
Python keeps its native AnnData integration for existing users: the Python adapter wraps a real `anndata.AnnData`
onto the same core container (borrowing its arrays) and packages results back into it; it holds no workflow logic.

Lanes (after item 2's string and mask moves, on files no other lane owns):
- L7 the container: the member / handle, its fields, borrowed and owned buffers, its schema rows, every language's
  generated wrapper; verify lanes for construction and field access.
- L8 `write_h5ad`: the native writer; judged by reading the file back (our reader) and by a pinned reference file's
  bytes of data; a fixture written once offline by AnnData is read by us, and a file we write is checked offline to
  load in AnnData (the reference never runs in a test); fault arms.
- L9 the workflow executed in the core: the plan is interpreted by the core (one entry: plan + container in, container
  out); the Python adapter's interpretation code is deleted; the same workflow case runs in every language.
- L10 the single-cell operations on the container in every language (generated), with the cross-language workflow
  conformance cases of item 4.

## Lane w603 (2026-12-22): what was fixed, the designs, and the lane tasks

The inventory is `cross_language_parity_2026-12-22.tsv` (26 rows: file:line on every side, one class each). Only
Python (`python_capi/mojolearn_capi/adapters/`) and R (`r/mojolearn/R/single_cell.R`) have a single-cell front-end;
the other eight languages expose the five `adapters.single_cell` functions and `read_h5ad` only, so today a C++, Rust,
Go, Julia or MATLAB user who wants Scanpy's workflow must write the plan interpreter themselves (row P06).

FIXED in lane w603 (each a source change; the orchestrator regenerates and builds):
- P01 the mask: `name_positions` takes a boolean mask (`src/core/schema/functions/single_cell.json` mask dtypes U8,
  BOOL; `src/formats/single_cell_entry.mojo` `_name_positions` reads MEMBER_BOOL as the same bytes); Python's uint8
  view (`adapters/anndata.py` `_read`) and R's `as.raw` (`single_cell.R` `.sce_read`) deleted. Verify lane
  `identity.extras-name-positions.bool-mask`.
- P02 the autocorr frame's columns are named by the core in order (`src/formats/single_cell_plan.mojo` `_pack`
  "columns"); both front-ends' drop / prefix filters deleted. Verify lane
  `identity.extras-single-cell-plan.spatial-autocorr`.
- P03 R wrote an empty optional statistic into rowData where Python writes nothing: R now writes nothing.
- P22 the public texts (MAX "without a copy", "a whole PyTorch model", MPS "host staging"): corrected at their
  sources (`docs-site/user_guide/framework_adapters.md`, `adapters/max.py`, `adapters/__init__.py`). The schema's
  run_torch doc (`nn_session.json`) already says what is true and was not touched (lanes w600a / w601a own it).
- FIXED by its audit lane w603a: R's `.sce_write` made every sparse assay dense (`t(as.matrix(item))`; row P30) and
  wrote a CSR record answered as the call's result as a bare list (P31); the MPS sentence of
  `framework_adapters.md` says what the code does (the core refuses a DLPack Metal tensor naming `.cpu()`); the three
  G23 lanes judge hand-worked answers; fault arms `formats-name-positions-bool-mask` and
  `formats-autocorr-frame-columns` (written and checked to apply, held at `~/mojolearn-evidence/w603a/arms/` until
  the verify index is regenerated with the two new verify tests: the push fence refuses an arm naming a test the
  generated index lacks; then `src/formats/sabotage/` and two rows of `tools/identity_lanes/coverage_sabotage.tsv`). Rows P27-P34 added (the mask conversion reclassified
  LOGIC; R's codes arithmetic, assay transposes, function suffix search and column stacking; the NUL-in-TEXTS
  divergence), each with its task. L9 also takes P27 (`src/core/schema/prep.json:1450` highly_variable_ served as
  bool), P28, P32 and P33; L7 takes P29; L2 takes P34.
- NOT implemented here, by ownership: the typed output descriptors of item 1. The program's io query is
  `src/core/schema/nn_session.json` (ImportedProgram `io`, query 2020) answered in `src/autograd/session_member.mojo`;
  both are owned by lanes w600a / w601a. L3 starts when they merge.

### Design 1: the device execution interface (L3, L4, L5, L6)

What stays (it is right): `mojolearn_dlpack_describe` / `mojolearn_dlpack_free` (a framework tensor in, host or
device); the `mojolearn_device_array` descriptor and MOJOLEARN_LAYOUT_DEVICE in an array block; a Program's run
(member_call_named, family NN_SESSION, query 2000) on a block of n_in device inputs then n_out device outputs, which
the core reads and writes device to device (`src/autograd/session_member.mojo` `_program_device_run`,
`src/autograd/program_device_execution.mojo` `program_device_execute`: one device copy per input into the program's
slot, one per output into the caller's array, nothing through the host); `mojolearn_result_dlpack` for host results.

What is added, three things, one rule each:
1. TYPED DESCRIPTORS, asked once per program. A Program method `io_layout` (schema row beside `io` in
   `nn_session.json`, answered in `session_member.mojo` from the OpsProgram's `in_shapes` / `out_shapes` / kinds it
   already holds): RESULT fields `inputs` and `outputs`, int64 (n, 12): rank, extents 0..7, MOJOLEARN_DTYPE_* code,
   the element size, the byte count; and `input_names` / `output_names` as TEXT. It is a schema method, so every
   language's accessor is generated (no C written, no JSON parsed anywhere). A language keeps the answer on its
   program object (a program's layout never changes after import). Python's `_program_output_specs`
   (`_runtime.py:4041-4051`) reads it; the `io` JSON method is deleted with its last reader (the Python
   `inputs` / `outputs` attributes are built from the typed fields). Care: once per program, nothing per call.
2. OUTPUTS BY ONE RULE, SAID BY AN EXPLICIT WORD (corrected by the audit lane w603a: the first draft let the block's
   COUNT of arrays decide, a rule that changes behaviour on an argument count, which a caller's off-by-one turns into
   the other behaviour without a word). The run takes PyTorch's own `out` argument: the caller's output arrays are
   given as the named arrays `out.<k>` of the call (keyed as a named array list is today, one per program output, in
   output order), and a positional block holds the n_in inputs only. Today's C contract
   (`src/capi/mojolearn_core.h.in:850-873`: "the program's inputs, then ONE DEVICE ARRAY PER PROGRAM OUTPUT") is the
   count rule and is replaced by it in the same change (no second form: there are no users to carry); a positional
   block of any count other than n_in, or an `out` of a count other than n_out, is refused in words naming both counts.
   With `out`: the core writes the caller's outputs (a caller reusing its own buffers). Without: the core allocates each output
   on the inputs' device (the library's DeviceContext, the same allocator its kernels use) and answers a RESULT whose
   output fields live on that device; `mojolearn_result_dlpack` exports such a field as a kDLCUDA / kDLROCM
   DLManagedTensor (the header's "No public RESULT field lives on a device" is widened for exactly these fields;
   the result's bytes stay until mojolearn_result_free and every export are released, the existing rule). Each
   language wraps the export in its framework (`torch.from_dlpack`, MAX `Buffer.from_dlpack`, CuPy, CUDA.jl). This
   deletes Python's `_device_run` allocation, `_torch_empty`, `_max_empty` (`_runtime.py:4054-4079`,
   `adapters/max.py:71-72`) and gives the other nine languages the same capability (rows P15, P16).
3. SYNCHRONIZATION BY THE CORE: descriptor word 5 (`stream`) is today refused unless 0, so every adapter must
   synchronize its framework first (Python's whole-device `torch.cuda.synchronize`, `_runtime.py:4082-4084`). The
   core instead makes its queue wait on the caller's stream before reading (an event recorded on the caller's stream,
   waited on by the library's queue) and records an event the caller's stream waits on after writing; stream 0
   keeps today's meaning. CHECKED (audit lane w603a): Mojo's DeviceContext gives no event to record or wait on and no
   way to wrap or wait on a stream it did not create (our own records: `src/xtrees/tree_import_device.mojo:469`
   "DeviceContext has no create_event", `src/gbdt/gpu_lib/gpu_base.mojo:134` `stream()` raising on Metal; no use of a
   foreign stream anywhere in `src/`). So the core CANNOT wait on the caller's stream today: the adapter keeps the
   synchronization it does now (Python's `_torch_synchronize`, MAX's `_max_synchronize`), word 5 stays "0, the caller
   synchronized", and every other language's wrapper (L4) synchronizes its framework the same way before the call.
   This is an ask for Modular ("Wait for Mojo and Modular"), written as a local file:
   `~/mojolearn-evidence/w603/MODULAR_ASK_stream_wait.md` (nothing is sent). L3 implements items 1 and 2 only; item 3
   waits for Modular's support, and L6 measures whole-device against stream synchronization at the first GPU run
   Andrew approves (stream synchronization in an adapter, `torch.cuda.current_stream().synchronize()`, needs no
   Modular support and is what L6 times against `torch.cuda.synchronize`).

Each language's wrapper (generated by L4 from the templates, `tools/ops/adapter_templates/<lang>_template.py`):
Python `run_torch` / `max.run` = describe each input (already), call with n_in, wrap each output field's DLPack
export; C++ `Input::dlpack` (exists, `cpp/include/mojolearn/mojolearn.hpp:1547`) plus `Outputs::dlpack(name)` returning
a `std::unique_ptr<DLManagedTensor, deleter>`; Rust a `DeviceTensor` owning the managed tensor, `Drop` calling
`mojolearn_dlpack_free`; Go a `DeviceTensor` with `Close()`; Julia a DLPack-wrapped `CuArray` / `ROCArray` with a
finalizer; R an external pointer with a finalizer; Mojo a struct whose `__del__` frees; Lean an opaque handle; MATLAB:
UNKNOWN whether MATLAB's documented GPU C interface (the mxGPUArray functions of the Parallel Computing Toolbox) can
wrap device memory it did not allocate as a gpuArray; the audit lane w603a found no MATLAB installation or header on
this machine to read it from, so nothing is claimed. L4 reads the documented mxGPUArray interface first: if it can
only allocate (MATLAB's own memory), MATLAB's wrapper passes MATLAB-allocated outputs through `out` (rule 2) and wraps
nothing; if it cannot lend a gpuArray's device pointer either, MATLAB refuses device arrays in words naming
`gather`.

### Design 2: native string columns both ways (L2)

Today a TEXTS argument (index, names: `single_cell.json` note) is the items' UTF-8 joined by NUL (or chr(31)) with
a count, built by every adapter; Python builds it from a list of str (`anndata.py:225`, `:229`, `mudata.py:116`,
then `_runtime.py:2685-2693` loops over the items for a NUL check). Into the core: a TEXTS value also accepted as an
ARROW STRING ARRAY (utf8 / large_utf8: int32 / int64 offsets + bytes, one chunk, no nulls; the Arrow C data
interface the core already reads for tables, `mojolearn_arrow_lend` / the table pieces) and as offsets + bytes in a
MOJOLEARN_COLUMN_CELLS piece. Python lends a pandas Arrow-backed Index's buffers (no str object made) and, for an
object Index, one `"\0".join(index)` with no list. Out of the core: TEXT result fields (read_h5ad's names, category
names) are already exportable as Arrow utf8 (`mojolearn_result_arrow`); the Python reader builds the pandas Index from
that array (pandas' Arrow strings: no per-row Python object). Files: `src/capi/mojolearn_core.h.in` (the TEXTS
value's Arrow form), `src/core/function_call.mojo` (the texts param reader), `src/core/fn_entry_kit.mojo`
(`fn_text` / the names reader), `src/formats/single_cell_names.mojo` `names_keys` (keys from offsets + bytes),
`python_capi/mojolearn_capi/_runtime.py` `_texts_value`, the AnnData / MuData front-ends, R's glue (its character
vectors already hold their bytes: one copy into the buffer, as now). Verify lanes: name_positions, category_codes and
intersect_names with an Arrow names argument, beside their texts lanes, same answers.

### Design 3: the workflow executed in the core (L9) on a native container (L7), with write_h5ad (L8)

Where the workflow is interpreted today (row P06): Python `adapters/anndata.py` `_run` 406-434 (plan, reads,
the ONE call, packs, writes), `_read` 192-232, `_resolve` 235-245, `_input` 248-256, `_pack` 315-370, `_write`
373-390; R `single_cell.R` `sce_run` 317-341 and `.sce_read` / `.sce_resolve` / `.sce_call` / `.sce_pack` /
`.sce_write` (a second interpreter of the same plan). Re-checked at the audit (w603a), each piece with its line:
Python `adapters/anndata.py` `_api` 398-403 (the name to call), `_run` 406-434, `_read` 192-232, `_resolve` 235-245,
`_input` 248-258, `_pack` 315-370, `_write` 373-390, and `adapters/mudata.py` `_on_modality` 64-70 / `intersect_obs`
108-128; R `r/mojolearn/R/single_cell.R` `sce_run` 322-346, `.sce_read` 132-169, `.sce_resolve` 171-178, `.sce_pack`
201-248, `.sce_write` 250-288, `.sce_call` 290-320 (its suffix search for a function, :300). The two interpreters
DIVERGE today (rows P28, P32, P33: a missing category code is -1 in Python and NA in R; the function is found by two
rules; R stacks a covariate matrix that Python lends column by column), which L9 removes by having one. The core entry
that replaces them: `adapters.single_cell.run(function, arguments, container)` (below), whose body is
`formats/single_cell_exec.mojo` over the plan of `single_cell_plan.mojo` `single_cell_plan` (:960). `src/formats/single_cell_plan.mojo` already decides every
default, inherited parameter, rule, input choice, refusal, output slot, key and uns reset; what it does not do is
READ the container, CALL the estimator or function, or WRITE the result.

THE CONTAINER (L7): a core member (a handle, one schema family, generated in every language), AnnData-compatible:
- fields: `X` (dense rank 2 in its dtype, or CSR / CSC: data, indices, indptr, shape); `obs` / `var` (a frame: an
  index of names as a string column, columns as numbers, bool, categorical codes + categories, strings, nullable with
  a mask); `obsm` / `varm` (name -> dense rank 2 or sparse); `obsp` / `varp` (name -> CSR); `layers` (name -> a
  matrix like X); `uns` (a tree of scalars, strings and arrays: the core's TREE value form); `raw` (X and var).
- buffers BORROWED or OWNED, per field: set from a caller's array it is borrowed (pointer and descriptor, with a
  release called exactly once when the container lets it go, the `mojolearn_dlpack_lend` rule; never copied to wrap
  it); made by the core (read_h5ad, an operation's output) it is owned. A field read out is a RESULT field exportable
  through `mojolearn_result_dlpack` / `_arrow` (no copy).
- C entries: the member's generated methods (no hand-written C): construct; `set` (slot, key, array | sparse | text
  column | categorical); `get` (slot, key) -> RESULT; `keys` (slot); `describe` (the `contents` the plan reads, made
  by the core: no adapter writes that JSON any more); `read_h5ad` and `write_h5ad`.
- WHAT THE READER GIVES TODAY (checked by the audit lane w603a, `src/formats/h5ad_read.mojo` module note): every
  element of the file, generically, by its path (`keys` None: every root member; or the keys asked): so X, obs, var,
  obsm, varm, obsp, varp, layers, uns and raw all come today, each as RESULT fields named by its key (dense arrays in
  their natural word; csr / csc as KEY.data / .indices / .indptr / .shape; categorical as KEY.codes (-1 missing) /
  .categories / .ordered; nullable kinds as KEY + KEY.mask; a dataframe as KEY.index, KEY.columns and one element per
  column; dicts by member). Two facts the container must handle: a bool dataset is read as uint8 (the container keeps a
  bool column bool, so a read-then-write gives the file back with its dtype), and nothing is borrowed (every field is
  owned by the RESULT, decoded once in parallel). So L7 does not need a second reader: it builds the container from
  this RESULT (moving the fields, no copy).
- NO SECOND HDF5 IMPLEMENTATION (checked by w603a: `rg -i hdf5 src`): the only HDF5 code is the reader
  (`formats/hdf5_file.mojo`, `hdf5_read.mojo`, `hdf5_data.mojo`, `hdf5_heap.mojo`; MINC2 and NetCDF-4 read through
  it). No writer exists anywhere (`formats/formats_write.mojo` writes NIfTI / Analyze / MGH only), so L8's
  `hdf5_write.mojo` is the first and shares the reader's datatype / dataspace / message layout codes.
- THE ONE-NAME QUESTION, FOR ANDREW, before L7 merges ("No duplicates": one public name per operation). Option A:
  `read_h5ad` keeps its form (a RESULT of fields by element path, as today) and the container gets a constructor from
  that RESULT (`SingleCellData.from_h5ad(path)` reads through the same body). Consequences: no public change to
  `read_h5ad` in any language (Python, R, C++, Rust, Go, Julia, MATLAB, Mojo, Lean callers keep their field reads);
  two names reach one body (the function and the constructor), which the rule allows only with a written reason (a
  different output form); `write_h5ad` takes a container, so a caller who read with `read_h5ad` must build a container
  to write. Option B: `read_h5ad` returns the container (its fields read by slot and key, `get` / `keys`) and the
  RESULT form is removed. Consequences: one name, read and write symmetric (`read_h5ad` -> container ->
  `write_h5ad`); every language's existing `read_h5ad` callers change from field names ("obsm/X_pca",
  "X.indptr") to the container's `get(slot, key)` (a MIGRATION_0.9.2 row and a CHANGELOG line; the generated
  accessors change in all ten languages in the same change); Python's AnnData adapter builds an `anndata.AnnData`
  from the container instead of from fields. The lane recommends nothing: it is Andrew's API decision.
- each language's wrapper: generated class (Python, R, Julia, Rust `Drop`, Go `Close`, C++ RAII, MATLAB handle class,
  Mojo struct, Lean opaque); Python's AnnData adapter borrows an `anndata.AnnData`'s arrays into one (no copy of X)
  and packages written fields back into the AnnData slots (CSR -> SciPy, codes -> pandas Categorical); R's does the
  same for a SingleCellExperiment.

THE ENTRY (L9): `adapters.single_cell.run(function, arguments, container)` -> the same container with the outputs
written (and the list of (slot, key) written). Inside: the plan (unchanged), each READ resolved against the
container's fields, the ONE call made through the core's own estimator / function call path (the bodies verify
already runs), each output prepared in the container's layout (the packs that are layout: attr_T, mask, labels,
csr_*, the autocorr columns, long frames, rank_genes' rows) and written into the container's owned fields. The
adapters keep object packaging only. Deleted in the same change: Python `_run` / `_read` / `_resolve` / `_input` /
`_pack`'s layout kinds / `_write`, R `sce_run`'s interpreter; the `objects` markers stay only for caller values that
are not arrays (a random generator: refused in words where the core cannot take it).

WRITE_H5AD (L8): no HDF5 writer exists (`src/formats/hdf5_file.mojo`, `hdf5_read.mojo`, `hdf5_data.mojo`,
`hdf5_heap.mojo` read only; `formats_write.mojo` writes NIfTI / Analyze / MGH and has the gzip deflate,
`mi_gzip`). Add `src/formats/hdf5_write.mojo` (superblock, object headers, groups, contiguous and chunked datasets,
attributes, variable-length UTF-8 strings; it SHARES the datatype / dataspace codes and message layouts with
`hdf5_file.mojo` / `hdf5_data.mojo`: no second implementation of the format) and `src/formats/h5ad_write.mojo`
(AnnData's encoding-type / encoding-version attributes: array, csr_matrix, csc_matrix, dataframe with `_index` and
`column-order`, categorical, string-array, dict). Judged by reading back with our reader (the same bytes of data), by
a fixture written once offline by anndata and read by us, and by a file we write loaded offline in anndata (the
reference never runs in a test); fault arms under the formats sabotage folder.

### The lane tasks, in order (each with its separate audit-and-fix lane)

- L2 native string columns (Design 2). Files: `src/capi/mojolearn_core.h.in`, `src/core/function_call.mojo`,
  `src/core/fn_entry_kit.mojo`, `src/formats/single_cell_names.mojo`, `src/core/schema/functions/single_cell.json`
  (the texts params' Arrow form), `python_capi/mojolearn_capi/_runtime.py` `_texts_value` (only that function),
  `python_capi/mojolearn_capi/adapters/anndata.py` `_read` positions, `adapters/mudata.py` `intersect_obs`, every
  template's texts packing (`tools/ops/adapter_templates/*_template.py`). Verify: Arrow-names twins of the
  name_positions / category_codes / intersect_names lanes (`src/core/schema/verify_lanes.d/G23.json`).
  WRITTEN by lane w663 (2026-12-23): THE WIRE FORM is one value kind, `MOJOLEARN_VALUE_TEXT_COLUMN` 19 (ABI 16: 15
  shipped with 0.9.1): integers[i] the count, texts[i] the bytes, tuples[i] the count + 1 offsets, numbers[i] their
  width 4 / 8: Arrow's utf8 / large_utf8 buffers by pointer (no ArrowArray struct, so every language can lay it out;
  a pyarrow array is lent by its own buffers). Admitted once (core/text_column.mojo, one parallel pass: offsets, UTF-8,
  each value on a character; refused in words, never repaired). Read in place by the three name functions (schema
  texts "offsets", FunctionTextSpec.offsets_slot; formats/single_cell_names.mojo names_column_keys; names_keys
  deleted); every other list-of-str parameter gets the TEXTS items it read before. A C caller's TEXTS stays accepted
  (packed once for a column reader). All ten adapters send it; verify enters C with it (core/verify_c.mojo), the C
  replay keeps TEXTS, so both forms reach the core. OUT of the core: TEXT RESULT fields stay NUL-ended and exportable as
  Arrow utf8 (`mojolearn_result_arrow`), the design's out form; the container stores a borrowed Arrow column as given.
  Verify identity.extras-name-positions.text-column; fault arms text-column-offsets-shifted, text-column-last-dropped.
  WRITTEN by lane w669 (2026-12-23): (A) THE CONTAINER. `SingleCellData.set(slot, key, data)` takes each language's
  list of str as `data` (and as a categorical's `categories`): the array block's TEXT entry (schema dtypes "TEXT" on
  those two arrays), the form every adapter already sends its list of str in where an array goes (Python's list, C++'s
  std::vector<std::string>, Go's Labels, Rust's PackedText (now an ArrayRef), Julia's Vector{String}, R's character
  vector, MATLAB's cell, Lean's NDArray.ofStrings, Mojo's text_labels), so no template gained a mechanism and no
  numeric path changed (formats/single_cell_data.mojo `_text_list`: one serial pass to the values' end, one UTF-8
  check, one parallel copy; ALWAYS copied, copy=False too, into the container's own TEXT form, the form read_h5ad holds
  a file's string column in: one element to get, describe and write_h5ad). `get` answers a text part as the TEXT
  RESULT field every language already reads in one pass (Python: one decode and one split, C-level; the compiled
  languages a native split): Design 2's Arrow export was NOT wired into the readers, because it would add a C call, an
  offsets allocation and a release to every existing TEXT answer (get_feature_names_out, classes_) for no pass saved
  (core/interchange_out.mojo builds those offsets by the same NUL scan); and since a TEXT field ends a value at its
  NUL, a value holding a NUL is refused at the set in words (both forms) rather than carried. Verdicts: member cases
  capi/tests/member_cases_w669_text_list.json (set, get byte for byte incl. an empty and multi-byte values,
  write_h5ad / read_h5ad round trip; the NUL value and a list of another kind refused), verify test
  identity.single-cell-data.text-list with fault arm formats/sabotage/scd_text_list_byte.patch. (B) THE TEXT DIGEST:
  `digest` takes a list of str as a TEXT array (schema dtypes "TEXT"), hashed exactly as Python hashes the same list
  (core/runtime_digest_value.mojo `runtime_digest_texts`: numpy's str array of it under `value_`: its count, each
  value's length by its padding, its code points), so ['a', 'bb'] and ['ab', 'b'] differ and every language agrees; the
  cross-language state case carries the text element var['gene_name'] (six str; an obs column would hold n_obs = 1
  value) in all ten runners, its answer line "TEXT" and "6x1" (tools/ops/cross_language_verdict.py rule 5b).
  AUDITED by lane w669a (2026-12-23): every language packs a list of str as NUL-ended values back to back, n (L + 1)
  bytes, no padding (C++ TextLabels, Rust PackedText, Go packText, Julia _text_labels_arg, R ml_text, MATLAB
  ml_pack_texts, Lean NDArray.ofStrings, Mojo text_labels, Python _text_in), so that form stays the transport (the
  Arrow form would add 4 or 8 (n + 1) bytes of offsets and a second buffer for the one serial read it saves);
  `_text_list` reads it in ONE pass (end and UTF-8 together, core/text_utf8.mojo `text_utf8_values_end`) and names
  the slot and key in its refusals; the uint8 and Arrow forms of a text column are now UTF-8 checked too (they were
  not); the text digest is one body with the structure walk's list of str (`_str_list_member`) and checks nothing a
  second time; digest's schema word is "text". Every get reader is one compiled split (C++ find, Rust split, Go byte
  loop, Julia split, R strlen, MATLAB loop, Lean / Mojo loops; Python one C-level decode and split). A NUL inside a
  value read from a file: docs/plans/OPEN_WORK_0.9.2.md section H.
- L3 the device execution interface (Design 1, items 1 to 3), after w600a / w601a merge. Files:
  `src/core/schema/nn_session.json` (`io_layout`; run's outputs rule), `src/autograd/session_member.mojo`
  (`_program_device_run`: n_in form, the allocation), `src/autograd/program_device_execution.mojo` (outputs into
  core-allocated device buffers; the stream wait), `src/core/interchange_out.mojo` (device DLPack export),
  `src/capi/mojolearn_core.h.in` (the widened rules), `python_capi/mojolearn_capi/_runtime.py`
  `_program_output_specs` / `_device_run` / `_torch_empty` / `_torch_synchronize` and `adapters/max.py` `_max_empty` /
  `_max_synchronize` (moved onto the core's form and deleted).
  WRITTEN by lane w683 (2026-12-23), Design 1 items 1 and 2 (item 3 waits for Modular, as the design says). C
  interface version 17. (1) TYPED DESCRIPTORS: `io_layout` (query 2022, nn_session.json, on Program and
  ImportedProgram; autograd/session_member.mojo SESSION_Q_PROGRAM_IO_LAYOUT): RESULT fields `inputs` / `outputs`
  int64 (n, 12) rows [rank, extents 0..7, MOJOLEARN_DTYPE_* (0 float32, 2 int32), element bytes 4, byte count] and
  `input_names` / `output_names` TEXT (a Program's input0 ... / output0 ...); member case
  capi/tests/member_cases_catalog_import.json (MNIST-12's rows worked by hand; audit w683a folded lane w683's own case
  file into it and DELETED `ImportedProgram.io`, the JSON duplicate, in every language: Python's `inputs` / `outputs`
  are built from io_layout, docs/TOMBSTONES.md). (2) OUTPUTS BY AN EXPLICIT WORD, the
  array block form unchanged (no struct layout changed): a device run's block is the n_in inputs; a caller's own
  outputs follow, EACH MARKED MOJOLEARN_ARRAY_INOUT (the existing "the core writes this array" bit) beside
  MOJOLEARN_LAYOUT_DEVICE in its dtype word (`_out_tail`: one bit test when there are none); none given: the core
  ALLOCATES each output on the inputs' device (program_device_execution.mojo `_device_output_alloc`: an owning
  DeviceBuffer on the session's DeviceContext held in one heap block) and answers RESULT DEVICE FIELDS output0 ...
  (core/result_array.mojo `result_device_field`: MOJOLEARN_LAYOUT_DEVICE in the field's dtype word, its `data` a
  six-word header [device address, DLPack device, id, owner, free callback, element bytes], so ResultArray's layout
  and every store holding it are unchanged; the result store slot moved to MojolearnFunctionResultsV8 for the changed
  meaning of a drop). `mojolearn_result_dlpack` exports such a field as kDLCUDA (2) / kDLROCM (10) with its device id,
  C strides, NOT read-only, holding the RESULT; a host read, an Arrow export and `mojolearn_result_digest` of it are
  refused in words; the RESULT's LAST holder (mojolearn_result_free or the export's deleter, any thread) calls the
  header's free (`program_device_output_free`, under the device-work lock) EXACTLY ONCE. The ABI 15 count rule is
  replaced; counts other than n_in inputs and 0 / n_out outputs are refused naming both. An input device array stays
  borrowed for the call (the existing `mojolearn_dlpack_describe` / `_free` rule: the consumer calls the deleter once,
  the core never). PER VENDOR: NVIDIA and AMD read and write device to device (one device copy in, one out; their
  removal is L6's measurement), zero-copy views over the caller's addresses (`DeviceBuffer(..., owning=False)`); Apple
  is refused in words naming `.cpu()`, the ask for Modular is docs/plans/MODULAR_ASK_METAL_EXTERNAL_BUFFER_2026-12-23.md.
  SYNCHRONIZATION: the adapter synchronizes its framework ONCE per call before it (stream word 0; Modular ask
  `~/mojolearn-evidence/w603/MODULAR_ASK_stream_wait.md`); the core synchronizes its own queue once after the last
  copy, never per launch. PYTHON: `_device_run` lends the inputs, synchronizes, calls with n_in and wraps each output
  (`_device_output`: one mojolearn_result_dlpack export as a "dltensor" capsule) with the input's framework
  `_FROM_DLPACK` (torch.from_dlpack, MAX Buffer.from_dlpack); deleted `_program_output_specs`, `_torch_empty`,
  `_max_empty` and MAX's DType check. Verdict on the CPU: checks/native_tests/interchange_check.mojo
  `test_a_device_field_out_as_dlpack_and_freed_once` (made-up device words: export words, refusals, the free once in
  either release order). Not written here: a GPU verify test of the device run and its fault arms (L5's row: the C
  runner has no device memory to start from; the arms need that test).
  AUDITED AND FIXED by lane w683a (2026-12-23): the DLPack entry is now judged by verify on EVERY column without a
  device (core/verify_types.mojo VERIFY_ARRAY_DLPACK, "dlpack": true on a function lane's array: a kDLCPU
  DLManagedTensor over the lane's bytes with byte_offset 8, described through mojolearn_dlpack_describe, the verify's
  24th C entry; lane identity.dlpack-in.array-astype.f64-to-i32 in core/schema/verify_lanes.d/dlpack_in.json, same_as
  the plain array's lane; fault arm coverage-dlpack-byte-offset-dropped). The RESULT directory (mojolearn_result_fields
  / _read) answers a device field's byte count and address 0, so every language's generic reader falls back to the
  by-name read the core refuses in words (one place); a core-allocated run with no RESULT asked is refused before any
  allocation. The device copies stay (the executor's buffer registry and pool refuse a foreign slot, not the API:
  autograd/program_device_execution.mojo, the note above `_OwnedBytes`); L6 measures them.
  FOR L4, per language, the struct each fills and the calls it makes: INPUT: the framework's DLPack export
  (`DLManagedTensor *`, or `DLManagedTensorVersioned *` with MOJOLEARN_DLPACK_VERSIONED) -> `mojolearn_dlpack_describe`
  into 22 int64 words + 4 info words -> those words' address in the array block with info[0] (LAYOUT_DEVICE | dtype)
  as its dtype word -> after the call the language calls the deleter once (`mojolearn_dlpack_free`). Without a DLPack
  export (Julia's raw CuArray, Rust's / Go's raw pointers) the language fills `mojolearn_device_array` itself (22
  words: data, dtype, rank, vendor 2 / 3, ordinal 0, stream 0, extents, BYTE strides). OUTPUT: the call's RESULT field
  `output<k>` (dtype word with MOJOLEARN_LAYOUT_DEVICE: mojolearn_result_fields / _read) -> `mojolearn_result_dlpack`
  (flags 0) -> the language's owner of the `DLManagedTensor *` whose destructor calls `mojolearn_dlpack_free(managed,
  0)` once (C++ `std::unique_ptr<DLManagedTensor, deleter>`, Rust `DeviceTensor` with `Drop`, Go `DeviceTensor.Close`,
  Julia a finalizer over a DLPack.jl-wrapped CuArray / ROCArray, R an external pointer with a finalizer, Mojo a struct
  whose `__del__` frees, Lean an opaque handle); `mojolearn_result_free` may come before or after. A caller keeping its
  own outputs: `io_layout`'s `outputs` rows size them; each goes after the inputs with MOJOLEARN_ARRAY_INOUT |
  MOJOLEARN_LAYOUT_DEVICE | dtype. Synchronize the framework once before the call. MATLAB: still to be read from the
  mxGPUArray interface (Design 1's paragraph).
- L4 the nine other languages' device wrappers, generated: `tools/ops/adapter_templates/{cpp,rust,go,julia,matlab,r,
  mojo,lean}_template.py` and their hand-written runtimes (`cpp/include/mojolearn/mojolearn.hpp`,
  `rust/mojolearn/src/lib.rs`, `go/mojolearn/*.go` runtime, `julia/Mojolearn.jl/src/*.jl` runtime, `r/mojolearn/R/model.R`),
  forms-test cases in `tools/ops/adapter_forms.sh`'s per-language tests.
  AMENDED L3 (lane w687, 2026-12-23, Andrew's two instructions: "the device hand-over is done through the C ABI and
  MANAGED INSIDE THE MOJO CORE"; "the core can wait on a foreign framework's stream itself"), ABI 17 unchanged in
  number (not shipped). (1) THE DIRECT FORM: a member call's array, X, y and sample_weight may be the `DLManagedTensor *`
  itself, dtype word MOJOLEARN_LAYOUT_DLPACK 32768 (| MOJOLEARN_DLPACK_VERSIONED 1 | MOJOLEARN_ARRAY_INOUT 512), rank 0,
  shape NULL: a new value of the existing dtype word, no struct changed. The receiving C entry (mojolearn_member_fit /
  _call / _call_named, _call_form / _call_form_named / _output_form_x, mojolearn_estimator_new_with_block: capi root
  `_CallArrays`) lowers it ONCE before any reader (core/dlpack_in.mojo `dlpack_lower_block` / `dlpack_lower_one`: one
  compare per array for a call with none; the description owned by the call and freed when it returns, on every
  path); the caller-filled `mojolearn_device_array` left the header (a caller's MOJOLEARN_LAYOUT_DEVICE word is refused
  in words). `mojolearn_dlpack_describe` stays for ONE need, said here: a FUNCTION's array, whose outputs every adapter
  sizes before the call from ranks and extents (`mojolearn_function_call_form` takes no array address), and Python's
  host-tensor admission, which builds its records from the description; it now describes HOST tensors only (a device
  tensor is refused there in words naming the direct form), and a function given the direct form refuses it in words
  (core/dlpack_in.mojo `dlpack_function_refused`). Owed (OPEN_WORK D): the sizing call given the arrays' addresses, then
  the export deleted. Verify's lane identity.dlpack-in.array-astype.f64-to-i32 enters a FUNCTION (array_astype), so it
  keeps the described host form, unchanged. Python's `_device_run` passes the capsule's managed pointer with the layout
  word (`_DeviceArray(managed, flags, keep)`); the C runner's smoke_device_array.h builds DLManagedTensors. (2) THE
  CALLER'S STREAM: the run's `stream` keyword (Program.run parameter 2, ImportedProgram.run / run_torch parameter 0;
  nn_session.json), an integer CUstream / hipStream_t; autograd/program_device_execution.mojo `program_device_execute`
  wraps it ONCE per call (`ctx.create_external_stream`), records one event on it (`caller.record_event`) and makes the
  library's default stream wait on it (`ctx.stream().enqueue_wait_for`) before the first input copy; 0 keeps ABI 15's
  rule (the caller synchronized). The end-of-call `sync()` REMAINS on every device run: DeviceExec releases a call's
  input copies and temporaries only at a sync (sequence/exec_device.mojo `free`), so after it the outputs are complete
  and the caller's stream needs no event of ours (AUDIT w687a: settled, not owed; the condition that would require a
  second event, removing that sync, is written beside it). Stream 0 means "synchronized by the caller", never "the
  legacy default stream" (no implicit order is assumed); a stream given with host arrays is refused in words; every
  refused run drains the queue before it returns; the wrapper and the event are held to the end of the call.
  Python passes PyTorch's
  current stream (`_torch_stream`; the legacy default stream, handle 0, is synchronized as a stream, not the device);
  `_torch_synchronize` deleted; MAX gives no handle, so `_max_synchronize` stays and passes 0. The wrong note at
  xtrees/tree_import_device.mojo ("DeviceContext has no create_event") corrected. NEVER RUN ON A GPU: RUN OWED at the
  first GPU round (L5).
  WRITTEN by lane w687 (2026-12-23), L4, per language (the type taken; the owner returned; the release idiom; refused):
  C++: `mojolearn::DLPackTensor` (move-only, over `mojolearn::dl::DLManagedTensor[Versioned]`, the standard's layout
  declared in the header) given by `Input::dlpack(owner, out)` in the direct form; a run's device outputs
  `Outputs::take_dlpack("output<k>")`; destructor (RAII) frees once, `release()` disarms; `Input::dlpack(managed,
  versioned)` stays the described host form for functions. Rust: `DlpackTensor::from_raw(*mut c_void, versioned)`
  (no crate dependency; dlpark / tch users pass their raw pointer), `as_array()` / `as_output()` / `View::from(&t)`;
  outputs `FunctionOutput::Device` + `Outputs::take_dlpack`; `Drop` frees once, `into_raw()` disarms. Go:
  `OwnDLPack(unsafe.Pointer, versioned)` (cgo users); a device output is a `*DLPackTensor` in `Output.Array`; `Close()`
  + finalizer, `Release()`, `AsOutput()`. Julia: `DLPackOwner(::Ptr{Cvoid})` (raw pointer: CUDA.jl / AMDGPU.jl arrays
  through DLPack.jl, whose API was not read here, so no package extension is written), `dlpack_out`; outputs
  `DLPackOwner`; finalizer + `close`, `release!`. R: `dlpack_tensor(externalptr)` (raw externalptr form; torch for R:
  not verified), `dlpack_out`, `dlpack_free`, `dlpack_release`; outputs a "mojolearn_dlpack" externalptr with a C
  finalizer (glue template). MATLAB: REFUSED IN WORDS naming `gather(x)` (mojolearn_mex.c `ml_gpu_words` at every class
  refusal): no DLPack export, and whether mxGPUArray can wrap foreign device memory could not be read here (no MATLAB
  installation): a language limit, not a core gap. Lean: `DLPackTensor.own (address : UInt64)` (raw pointer through
  the C shim; an external object with a finalizer), `NDArray.ofDLPack` / `dlpackOut` (Buffer.dlpack: taken by a block
  entry and X, refused in words as a named value or function array); outputs Buffer.dlpack NDArrays
  (`NDArray.dlpackTensor?`); `DLPackTensor.free` / `release`. Mojo: `DLPackTensor(managed, versioned)` (a MAX driver
  buffer's DLPack export, or any address), `view()` / `output_view()` in the direct form; outputs
  `capi_pack.result_dlpack(result, "output<k>")` (the generated typed run reads host outputs; a device field is
  refused there in the core's words); `__del__` frees once, `release()`. DESIGN: a runtime-level owner and view per
  language; NO generated signature changed except the run's new `stream` keyword (schema) and Python's run_torch lambda
  (python_template). HOST-PATH COST: one class / type / tag test per array where the language's packer already
  branches on the array's kind, and one bit test per RESULT field in the generic reader; nothing per element.
  SYNCHRONIZATION per language: pass the producer's stream as `stream`, or synchronize first and pass 0. `io_layout`
  is read through each language's generic RESULT reader (no special case); only Python has `inputs` / `outputs`.
  Forms tests: C++, Rust, Go, Julia send a CPU DLPack tensor and see "layout=dlpack" in the stand-in's record (the
  stand-in describes the direct form as the core does), C++, Rust and Julia count the deleter once; R, Lean, Mojo test
  what they can without a C producer (refusals, forms, words); MATLAB names the omission. The cross-language runner
  element (a CPU DLPack tensor in, the host array's answer line) is NOT added: R, MATLAB and Lean cannot make a
  DLManagedTensor without a C producer, and the case-runner parts are lane w620's; listed in OPEN_WORK D.
  DONE BY LANE w691 (2026-12-23; ABI 17 unchanged in number, unreleased), the three OPEN_WORK D items: (1) ONE WAY IN:
  mojolearn_function_call_form takes `arrays` (after array_keys; the one signature change), lowers the block
  (core/dlpack_in.mojo `dlpack_lower_sizing`: a direct-form tensor's rank and extents read from it, a strided
  descriptor's element dtype from its word 1; one compare per array for a dense block) and mojolearn_function_call
  lowers its block as a member call's (`dlpack_function_refused` deleted). Every runtime's sizing call passes its
  block's addresses and its own copy of the dtype words ("THE SIZING CALL'S DTYPE WORDS": Go, Rust, C++, Julia, Python,
  the R glue template, MATLAB) is deleted; the described types (C++ `Input::dlpack(managed, versioned)`, Rust
  `Dlpack`, Go `DLPack` / `DescribeDLPack`, Julia `DLPackTensor`, Python `_dlpack_described`) are deleted; Python's
  admitted host tensor goes in the direct form where the core takes one and as NumPy's view (numpy.from_dlpack) where a
  value is copied (a named value, an assigned attribute). mojolearn_dlpack_describe, MOJOLEARN_DLPACK_INFO_WORDS, the
  verify C slot's entry 23 (slot names V5) and the stand-in's export are deleted. (The brief said the entry never
  shipped; it did: ABI 15, 0.9.1, lane interchange. Its removal is a row of docs/MIGRATION_0.9.2.md and, audit lane
  w691a, a section of docs/TOMBSTONES.md with the device record's (AGENTS.md "No duplicates": a removed name goes
  with its tombstone; precedent ImportedProgram.io), no patch: not an experiment.) Verify's lane identity.dlpack-in.array-astype.f64-to-i32 hands its kDLCPU tensor to
  mojolearn_function_call in the direct form (core/verify_run.mojo `_dlpack_in`); its arm
  coverage-dlpack-byte-offset-dropped still patches core/dlpack_in.mojo `dlpack_describe`, now reached through the
  call's lowering. (2) THE LEND IN EVERY LANGUAGE: C++ `mojolearn::dlpack_lend(Input)`, Rust `DlpackTensor::lend`, Go
  `LendDLPack`, Julia `dlpack_lend`, R `dlpack_lend` (glue template `ml_dlpack_lend`, the owner keeps x), Lean
  `DLPackTensor.lend` (the C shim's owner holds the NDArray), Mojo `dlpack_lend` with `FunctionArray.dlpack`; MATLAB's
  omission named in its forms test; R, Lean and Mojo forms tests send a lent tensor to a function as itself and count
  the deleter once (stub.lends). (3) THE CROSS-LANGUAGE ELEMENT: the case `cumulative_trapezoid_dlpack` (kind dlpack:
  cumulative_trapezoid's two float64 arrays lent and given as themselves), declared not applicable for MATLAB and
  Python (kind not_applicable; audit lane w691a: Python's declaration dropped, its runner lends with
  `mojolearn.dlpack_lend`, the lend Python lacked; MATLAB alone declares it); the verdict's rules 5c (NOT APPLICABLE listed, never agreement, an undeclared omission
  fails) and 5d (a dlpack case answers its target's digests). What is left: OPEN_WORK D's w691 entry.
- L5 the cross-language workflow cases (item 4): verify lanes at the C interface, which every language's verify entry
  runs from its installed package: the single-cell plan (exists: `identity.extras-single-cell-plan.*`, G23.json, plus
  the spatial-autocorr lane added by w603), import and run a model (exists: `identity.sequence-onnx-import.*`), read
  .h5ad (owed: no lane, no fixture file; the self-contained case is L8's write-then-read lane), and the device run
  (owed to the first GPU run: a lane whose inputs the core verify places in device arrays it lends to the program's
  run, n_in and n_in + n_out forms, same digest as the host run; its fault arm a sabotage of
  `program_device_execution.mojo`'s output copy).
  EXACTLY WHAT L5 ADDS FOR THE DEVICE RUN (written by audit lane w683a, 2026-12-23; the CPU half, the DLPack entry, is
  done: verify lane identity.dlpack-in.array-astype.f64-to-i32 and arm coverage-dlpack-byte-offset-dropped):
  (a) core/verify_types.mojo: a VerifyArray form VERIFY_ARRAY_DEVICE (-12) and its generator word ("device": true,
  tools/ops/gen_verify_table.py `array_line`, beside "dlpack"); core/verify_run.mojo: for such an array on a GPU column,
  the bytes uploaded ONCE into a buffer of the library's own device context (the verify's, not the program's), lent to
  the run as a kDLCUDA / kDLROCM DLManagedTensor over that buffer in the direct form (MOJOLEARN_LAYOUT_DLPACK, rank 0,
  shape NULL: (e) below; corrected by audit lane w691a: the caller-filled `mojolearn_device_array` left the header with
  lane w687 and a caller's MOJOLEARN_LAYOUT_DEVICE word is refused); on the CPU and Apple columns the lane reads SKIPPED in
  the listing's words (a device form there is refused by design: device_input's "CPU library" and Metal refusals).
  (b) two lanes per program, both `same_as` the host run of the same packaged model (identity.models-catalog.mnist-12-
  run's inputs): `identity.device-run.mnist-12.core-outputs` (no output arrays: the RESULT's device field exported by
  mojolearn_result_dlpack, its bytes downloaded once for the digest by the verify, the export's deleter called, then
  mojolearn_result_free: the free counted once) and `identity.device-run.mnist-12.inout` (one MOJOLEARN_ARRAY_INOUT |
  MOJOLEARN_LAYOUT_DLPACK output tensor per program output, sized from io_layout's `outputs` rows).
  (c) arms in tools/identity_lanes/coverage_sabotage.tsv, side gpu: `coverage-device-run-output-copy-skipped`
  (autograd/program_device_execution.mojo: the output enqueue_copy dropped: both lanes MOVED) and
  `coverage-device-field-free-skipped` (core/result_store.mojo result_drop: the header callback not called; caught by
  a device-memory count the core-outputs lane reads before and after its free, the one check a digest cannot make).
  (d) the C replay is unchanged (no device memory to start from); each language's device wrapper (L4) is tested by its
  forms test over the stand-in library, never on a device.
  (e) ADDED by lane w687 (2026-12-23): the device-run lanes' arrays are lent as DLManagedTensors in the direct form
  (MOJOLEARN_LAYOUT_DLPACK; verify builds the kDLCUDA / kDLROCM tensor over its own device buffer, no caller-filled
  record), and one more lane, `identity.device-run.mnist-12.foreign-stream`: the inputs written by a kernel the verify
  queues on a SECOND stream it creates, no synchronize, that stream's handle given as the run's `stream`; the digest
  must equal the host run's (the read saw the producer's values); its fault arm drops the event wait in
  program_device_execution.mojo (`coverage-device-run-stream-wait-skipped`, side gpu: the lane MOVED or is flaky by
  design: the arm must make it read stale words deterministically, a delay kernel on the second stream before the
  write). RUN OWED at the first GPU round; it is where the stream wait is judged.
  (f) ADDED by audit lane w687a (2026-12-23), so the next agent task can start: (f1) the stream-0 lane
  `identity.device-run.mnist-12.default-stream`: the inputs written by a kernel on the verify's own stream, that stream
  SYNCHRONIZED by the verify, then the run given 0: same digest as the host run (the "caller synchronized" rule; the
  Python form of it, PyTorch's legacy default stream synchronized by `_torch_stream`, is its adapter's forms test);
  (f2) the refusals at the C entry, CPU column too (no device memory read): a caller's MOJOLEARN_LAYOUT_DEVICE record,
  a NULL tensor in the direct form (both in src/capi/tests/smoke_device_array.h now), and `stream` given with host
  arrays (`identity.device-run.host-stream-refused`, a refusal case: "waits on a CUDA / HIP stream before reading");
  (f3) a refused device run drains the queue: the core-outputs lane with an output count the program does not declare,
  then a device-memory count before and after (no leak, no write after return); (f4) the arms, side gpu, in
  tools/identity_lanes/coverage_sabotage.tsv: `coverage-device-run-stream-wait-skipped` (above) and
  `coverage-device-run-refusal-drain-skipped` (the error-path sync in program_device_execution.mojo removed: (f3)
  MOVED). Each lane a VerifyArray "device" form of (a); all RUN OWED at the first GPU round, never on the laptop.
  (g) Triton (lane w687a): triton/src/mojolearn_backend.cc lends Triton's CUDA buffers as DLPack tensors in the direct
  form and its outputs after the inputs with MOJOLEARN_ARRAY_INOUT (it still filled the removed record under the count
  rule); RUN OWED with the backend's own test at the first GPU round.
  (a) to (f) WRITTEN by lane w1043 (2026-12-28), never compiled nor run on a GPU: src/core/schema/verify_lanes.d/
  device_run_w1043.json, `identity.device-run.mnist-12.` core-outputs, inout, foreign-stream, default-stream, refused-run, and
  `identity.device-run.host-stream-refused` (every column). Where it differs from the text above:
  - an array of a Program's run has words of its own, "device": "input" | "kernel" | "stream" | "output" (core
    VERIFY_ARRAY_PROGRAM_*); "device": true (-12) stays a method's array that a host array may stand for. The listing's word
    where no array can be lent is NOT_ON_COLUMN, on the CPU and Apple libraries alike, and the tests are held to the host
    run's own reference, so no record from GPU columns is owed for them;
  - the second stream is made through the GPU driver's C functions (sequence/verify_late_writer.mojo), because the toolchain's
    documented DeviceStream answers no native handle; its delay lasts a measured time on the GPU at hand, the stream is one
    seen to run independently of the library's own, and a served run is asked whether the write it waits for was made
    before it returned (audit w1043a). A process with no such driver library or function: REFUSED in words, never a pass;
  - the device path is proven taken: outputs the core allocates must be device fields of the RESULT, the caller's own must
    be written on the device with none in the RESULT (core/verify_run.mojo `_device_answer`);
  - an output count the program does not declare is refused before anything is queued, so the drain is judged by an output of
    another shape, whose refusal comes after the inputs' copies are queued;
  - the memory counts: the RESULT's device bytes at its free (core/verify_run.mojo `_counted_free`), and the session's held
    bytes before and after the refusals (Session.execution_profile_end), with one more arm,
    `coverage-device-run-refused-input-kept`. The output-copy arm names the two tests that give their own output: memory the
    core allocates may already hold an earlier run's right answer.
- L6 the measurements of item 3 (device copies; whole-device against stream synchronization) at the first GPU run
  Andrew approves.
- L7 the container (Design 3). Files: new `src/formats/single_cell_data.mojo` (the member), a new schema family file
  `src/core/schema/single_cell_data.json`, `src/formats/h5ad_read.mojo` (reading into the container),
  `src/formats/single_cell_plan.mojo` (`describe` made by the core), the templates (generated wrappers). Verify: lanes
  for construction, borrowed and owned fields, get / keys / describe.
- L8 write_h5ad (Design 3). Files: new `src/formats/hdf5_write.mojo`, `src/formats/h5ad_write.mojo`,
  `src/core/schema/functions/h5ad.json` (or the container's method), `src/formats/h5ad_entry.mojo`. Verify: the
  write-then-read lane (also L5's read .h5ad case), the pinned-fixture read, fault arms.
  WRITTEN by lane w631 (2026-12-23): the writer (superblock 2, version 2 headers, compact groups, contiguous and
  deflate-chunked datasets through a version 1 B-tree, variable-length UTF-8 strings, attributes; the reader's lookup3
  and codes), AnnData 0.14's encodings, `adapters.h5ad.write_h5ad` (anndata.io.write_h5ad's parameters) on the
  container (AUDITED by lane w631a, 2026-12-23: read IN PLACE through L7's ScdState, `member_state_find` +
  `scd_state_of` + `h5ad_elements_of`, never through `get`, which copies every part; the verify tests and member
  cases in L7's `set` form; every structure settled against the specification and libhdf5's own writer in
  hdf5_write.mojo's module note; the B-tree's siblings linked; the system zlib kept: it is the reader's and
  `mi_deflate`'s, the tree's one deflate, and no digest judges a gzip file's bytes); judged by
  checks/native_tests/h5ad_write_check.mojo (round trip through our reader, bytes pinned from the specification,
  values worked by hand), verify identity.h5ad-write.{source,round-trip,gzip}, capi/tests/member_cases_h5ad_write.json
  and the offline tools/oracle/oracle_h5ad.py (our files opened by h5py and anndata against AnnData's own file; its
  fixture file is written once by the orchestrator; its `fixture` part overlaps L7's tests/native/fixtures/h5ad
  generator and becomes one generator at the merge).
- L9 the workflow in the core (Design 3). Files: new `src/formats/single_cell_exec.mojo`,
  `src/formats/single_cell_plan.mojo` (reads as container lookups), `src/core/schema/functions/single_cell.json`
  (`run`), `python_capi/mojolearn_capi/adapters/anndata.py` / `mudata.py` (packaging only), `r/mojolearn/R/single_cell.R`
  (packaging only). Verify: one `run` lane per input form on a container built from the light fixture.
  THE DESCRIPTION MOVES WITH L9, NOT BEFORE (decided by the audit lane w630a, 2026-12-23, against the code at
  lane/w630-container): L9 deletes Python `python_capi/mojolearn_capi/adapters/anndata.py` `_describe` (:150-167) and
  `_uns_entry` (:133-147) with their one caller in `_run` (:416, `contents = _describe(...)`), and R
  `r/mojolearn/R/single_cell.R` `.sce_describe` (:99-117) and `.sce_meta_entry` (:83-96) with their one caller in
  `sce_run` (:335; a MuData's modalities, `adapters/mudata.py` through `_run(joint=True)`, go as `describe`'s
  `modalities`); the plan's `contents` text argument (`single_cell_plan`'s, `src/core/schema/functions/single_cell.json`)
  is then made by the core inside the run entry from the container it is given (`formats/single_cell_data.mojo`
  `scd_describe`, the same body the container's public `describe` answers), so no description crosses the C interface.
  Why not in L7: `_run` / `sce_run` take the caller's live AnnData / SingleCellExperiment on every call and write the
  call's outputs into it, so the next call must see them. A container made on every call costs a pass over the values
  that the call did not pay before (Python's NUL join of every text column, R's copy = TRUE of every assay: AGENTS.md
  "Care"); a container made once and kept on the object is stale after the first write the core did not make (the
  adapter's own `_write` / `.sce_write`, or the user's). Only when the run reads its inputs from the container and
  writes its outputs into it (L9: the container is wrapped once per run, `as_single_cell_data` /
  `sce_as_single_cell_data`, and packaged back once) is it the one source of what the object holds; then `describe`
  replaces both hand-written descriptions with no added work.
  WRITTEN by lane w657 (2026-12-23): `adapters.single_cell.run(function, arguments, container, *,
  container_type='anndata', modalities=None)` (core/schema/functions/single_cell.json; table
  mojolearn.single_cell.run.v1, formats/single_cell_exec.mojo, routed by formats/function_rows_single_cell.mojo):
  the container resolved once, described by `scd_describe`, planned by `single_cell_plan_build` (the plan's node read
  in place; the table rows now name their `inputs` and `array_keywords`), every read in place (CSR / CSC as the
  sparse descriptor over the container's parts), the ONE call through the library's own C functions (the published
  entries of core/verify_c.mojo, `mojolearn_function_find` added as entry 22), every output moved into the container;
  the answer is three TEXT lists `slots`, `keys`, `forms`. Python (`adapters/anndata.py`, `mudata.py`) and R
  (`single_cell.R`) wrap and package only; their interpreters and descriptions are deleted. `single_cell_plan` stays
  as the description of a run (its lanes judge the plan's decisions). Verify: identity.single-cell-run.{normalize-log,
  pca,neighbors} with the fault arms formats-run-wrong-key / -wrong-layer; member case
  capi/tests/member_cases_single_cell_run.json (values worked by hand). AUDITED by lane w657a (2026-12-23): a step
  lends ONLY the elements it reads (the plan's new `reads`; the adapters describe their object, keys and flags only,
  call single_cell_plan once and pass the description to run as `contents=`): Python borrows every array it lends
  and joins the gene names once per var index, only for a step that reads them; R borrows (copy = FALSE, the lent
  objects held by sce_run until packaged), a dgCMatrix assay as its own arrays and a dense assay as the cells x genes
  values it already is (SingleCellData.set's flat form with shape). tl.scvi exposed; the TEXTS list and task count
  one body each (single_cell_names); write_h5ad writes nothing for a None in uns; the cross-language state case runs
  pp.normalize_total on layers['counts'] in all ten languages. highly_variable_ stays int32 0 / 1 words
  (prep.json:1450 "as": "I32", the fit's block layout): its bool form is the run's `_as_bool`, one pass.
- L10 the single-cell operations on the container in every language (generated) and the workflow case of L5 run in
  each language's verify.

## What this plan does NOT reopen

- The adapters keep their own remembered answer size for repeated `predict` (decided 2026-12-15, off the list for
  good). Item 1's output descriptors are for device programs and imported models, asked once per program; they do
  not move that storage into the core and add no library call to a repeated `predict`.
- MAX, Torch, AnnData and MuData remain ordinary adapters; no special qualification regime is added for them.

## When

This is planned work for the 0.9.2 line, after what is already ordered, in this order:
1. (in progress) the integration branch compiles and its native checks run; verify's tables as data are accepted.
2. (in progress) the alignment DEFECTS (PyTorch S / N chains, SciPy T-tasks, the 12 estimators' refused parameters).
3. THEN this plan, as lanes that do not share files:
   - a READING lane first (confirm every finding at the current head with file:line, list every other place Python
     still computes or materializes per row, and design the device execution interface against the existing DLPack
     code in `src/core/dlpack_in.mojo`): it can start as soon as a lane slot is free, since it changes no code;
   - L1 the documentation corrections of item 3 (small, no code risk): with the next docs change;
   - L2 native string-column interchange + AnnData / MuData moves (item 2);
   - L3 the device execution interface + typed output descriptors, Python moved onto it (items 1 and 2's Torch rows);
   - L4 the other nine languages' device wrappers on L3, generated;
   - L5 the cross-language workflow cases and the verify lane with its fault arm (item 4);
   - L6 the measurements of item 3 at the first GPU run Andrew approves.
   - L7-L10 the native AnnData-compatible container, `write_h5ad`, the workflow executed in the core, and the
     single-cell operations in every language (item 5).
   - Started 2026-12-22 alongside the alignment fixes (Andrew: cross-language parity "needs more attention"): lane
     w603, an audit-AND-fix lane (it fixes what is small and confined, and writes the large pieces as the L-tasks).
   Each implementation lane gets its separate audit-and-fix lane.

## Appendix: the audit as pasted (2026-12-22), verbatim

> I ran the source audit against integration commit 4c395907c2. Most of the architecture is already right. There
> are genuine gaps in cross-language functionality and some unnecessary work remaining in Python.
>
> **1. What already goes through the C ABI.** I checked the generated bindings individually. Python, C, C++, Rust,
> Go, Julia, MATLAB, R, Mojo, Lean: each exposes the single-cell workflow plan, read .h5ad, import model and
> run_torch. These are confirmed API exposures. I haven't established runtime parity across every language.
>
> **2. What still happens in Python.**
> - AnnData converts masks using NumPy: move conversion into Mojo.
> - AnnData converts indexes to Python string lists: avoid materializing lists where possible.
> - AnnData selects and rearranges result values: move reusable data transformations into Mojo.
> - MuData materializes observation names as Python lists: improve native interchange.
> - PyTorch parses output shape metadata using JSON: expose typed native output descriptors.
> - PyTorch synchronizes the entire CUDA device before execution: investigate stream-specific synchronization.
> - MAX explicitly copies accelerator buffers to host in to_array(): retain for explicit host conversion.
> - Python constructs pandas, AnnData and framework objects: keep in the respective adapters.
>
> Some of these are more consequential than others. A NumPy transpose can be a cheap view. Converting millions of
> observation names into Python strings is potentially much more expensive.
>
> **3. The biggest cross-language gap: GPU tensor interoperability.** The common C ABI already supports DLPack and
> caller-owned NVIDIA and AMD device buffers. However, Python automatically handles several steps for users:
> determining the output shapes; allocating framework-native GPU output tensors; synchronizing the framework;
> passing input and output buffers together; returning framework-native tensors. The C++ implementation of
> run_torch, for example, simply forwards the provided tensor collection. The native implementation requires callers
> using device memory to supply output buffers too. That means exposing the same method name does not establish
> equivalent convenience or functionality. I would address this through a shared, language-independent device
> execution interface.
>
> **4. Two other important discoveries.** We aren't completely zero-copy. The MAX adapter describes execution as
> copy-free. The underlying Mojo implementation performs GPU-to-GPU input and output copies. It avoids transferring
> numerical data through host memory, which is valuable, but the documentation overstates it. PyTorch model import
> goes through ONNX. The adapter qualification code exports PyTorch models to ONNX before importing them. We should
> distinguish supporting exported PyTorch models from directly importing arbitrary PyTorch models.
>
> **5. Where I found this.** python_capi/mojolearn_capi/adapters/anndata.py lines 219-367;
> python_capi/mojolearn_capi/adapters/mudata.py lines 108-126; python_capi/mojolearn_capi/_runtime.py lines
> 4041-4174; src/core/dlpack_in.mojo (shared tensor interchange); src/autograd/session_member.mojo lines 1469
> onward; src/autograd/program_device_execution.mojo (actual device copies); src/formats/single_cell_plan.mojo
> (shared single-cell logic).
>
> **My recommendation.** I would add four items to the current release plan: 1. Complete cross-language GPU buffer
> interoperability. 2. Move remaining reusable data transformations out of Python. 3. Investigate eliminating
> unnecessary device copies and synchronization, with measurements. 4. Test equivalent framework workflows across
> the supported languages. I would retain the common C ABI architecture. A substantial amount of this work has
> already been done correctly. The remaining work is making the other languages equally capable and removing
> unnecessary Python processing. This was a source-level audit. I made no code changes and did not run
> installed-wheel or GPU tests.

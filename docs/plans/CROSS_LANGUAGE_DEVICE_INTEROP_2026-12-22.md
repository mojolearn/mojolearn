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

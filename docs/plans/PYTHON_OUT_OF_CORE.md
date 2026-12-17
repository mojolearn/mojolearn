# Python out of the core

Andrew, 2026-12-04: "python COMPLETELY out of the core library; it should be an adapter".

## The target

The core library holds no Python: no `PythonObject`, no `std.python`, no CPython call, no Python module build.
Python is one ADAPTER outside the core; R and other languages follow the same way. An adapter is UNPACK (read the
caller's objects into words, addresses and Float64 scalars, admit arrays as views, resolve the route once) -> one
call into the core -> PACK (wrap the result buffers, set attributes, raise the core's refusal text as the
language's exception). It decides nothing and computes nothing.

Progress was one command, tools/ops/python_out_of_core_status.py, deleted since (per directory, per public family,
per public name with `--names`, TSV with `--tsv DIR`). At the start of wave 3 (lane typed-core-L8, 2026-12-04):
6,528 Mojo files, 1,369 name Python (317,182 of 1,716,759 code lines); `bindings/` 1,051 of 1,211 files,
`providers/python/` 254 of 258; 76 top-level directories are Python-free. Public surface (the 0.9.1 endpoint map,
894 names): 97 classes MEMBER-FULL, 61 MEMBER-PARTIAL, 249 classes, 382 functions and 54 aliases, constants and
unresolved names NONE, 51 modules. Planning counts (member inventory, `_counts.txt`): 382 functions, 89 model or
training names, 144 utilities with no native entry.

## The two core surfaces

There are exactly two ways into the core. Neither is new; both already compile in the tree.

1. **Estimators and transformers: the member ABI v2** (`core/member_abi.mojo`, its docstring is the contract;
   families in `core/member_families.mojo`; recipe `MEMBER-ABI-V2.md`). State lives in the core behind a handle
   (NEW / FREE), data crosses as `MemberMatrix` views, parameters as Float64 words, fitted state as blocks
   (EXPORT / IMPORT). The Python adapter of a member family is its boundary door
   `providers/python/member_<family>_boundary_door.mojo`. Lanes 1-7 move public estimators onto it.
2. **Everything else (functions, models, training): the native descriptor call** (`core/native_descriptor_abi.mojo`,
   `NativeDescriptorCall`, a thin C function) through entry tables (`core/entry_table.mojo`). This document fixes its
   convention for functions, models and training.

## Functions, models and training: the convention

### The call

```
NativeDescriptorCall = def(operation, addresses, address_count, ints, int_count,
                           floats, float_count, result, context, sink) thin abi("C") -> Int
```

- **One Python-free entry per family**, `<family>_entry_v<N>`, in `core/<family>_entry.mojo` (or the family's own
  kernel directory, `x_metrics/`, `training/`, when the entry belongs to that image's kernels). The file imports no
  Python (tools/python_free_dirs.sh checks every file outside `bindings/` and `providers/`).
- **Integer operation codes**, 0 .. `<FAMILY>_OPERATION_COUNT - 1`, appended, never renumbered. A flag bit above
  the codes may mark a caller property (the regression entry's `METRICS_REG_OP_ADMITTED`, bit 20; the entry
  table's `ENTRY_OP_GIL_FREE`, bit 30, `core/entry_table.mojo`). The ABI name `mojolearn.<family>.v<N>` changes
  with any layout change.
- **In:** `addresses` (buffer addresses, the address of another image's entry, the address of a UTF-8 text),
  `ints` (sizes, enum words, flag words, resident slot words), `floats` (Float64 scalars). Fixed counts per family
  (`<FAMILY>_ADDRESSES`, `_INTS`, `_FLOATS`), checked first; the caller keeps every buffer alive until return.
- **Out:** `result` is the address of one caller word (a status, a warning word, a handle, a count). Values go to a
  caller buffer named by an address (with its capacity in `ints`), never to a new allocation the caller must free.
  A refusal: the entry returns non-zero after `native_descriptor_report(problem, context, sink)`; the caller's
  `entry_ref_call` raises the text verbatim, so a refusal keeps its public words and its class prefix
  (`TypeError: ...`, `RuntimeError: ...`).
- **No allocation per call on the caller side:** the request envelopes are `Array[Int, N]` / `Array[Float64, N]` on
  the caller's frame (`entry_ref_call[NA, NP, NF]` or the span form), the output words on the frame
  (`core/entry_table.mojo` `entry_ref_call`).
- **Decisions live in the entry or in the family's Python-free RUN functions** (`*_run.mojo`), never in the door.
  A value refusal that the public order requires before a later admission (an alpha before the targets, one
  target's NaN before the next target's dtype) is ONE Python-free function the door's UNPACK calls at that point;
  the door then sets the admitted bit and the entry skips it, so it never runs twice. An outside caller leaves the
  bit clear and gets every refusal from the entry, in the same order.
- **One entry, one image or many:** an entry that runs another image's kernels takes that image's entry as an
  address (the regression entry's address 5: the x_metrics program entry, `MetricRoute`), resolved by the caller.

### The door

`UNPACK -> entry_ref_call -> PACK`. UNPACK reads the language objects (types, dtypes, shapes, keyword strings into
enum words), admits arrays, resolves the route and any resident slots ONCE, and calls the RUN's check functions at
the public points. The call goes through `entry_ref_call` (with the GIL released around it where the old door
released it around the run). PACK turns the result words and value buffers into the language's objects and raises
warnings the entry reported as words. The door keeps the family's existing lifetime pattern: inputs and slots are
held across the call and released after it (`bindings/arena_prog_native_door.mojo` `MetricInputsPin`).

### How a family lists its operations

Each entry file declares, beside the entry:

```
comptime <FAMILY>_ABI = "mojolearn.<family>.v<N>"
comptime <FAMILY>_OPERATION_COUNT = <count>
comptime <FAMILY>_OPERATIONS = "<code> <public name> <float-word meaning or ->;..."
comptime <FAMILY>_ADDRESSES = ...; <FAMILY>_INTS = ...; <FAMILY>_FLOATS = ...
```

and the request layout in its docstring (which address, int and float word is which). The operations line is
machine-read: `tools/ops/python_out_of_core_status.py` lists it today, and a later generator reads the same line
plus the layout constants to write each adapter's UNPACK/PACK shell. Do not spell a family's operations anywhere
else.

### The three existing examples this convention is drawn from

1. **The metrics program entry**: `x_metrics/descriptor_host.mojo:15` `metrics_program_host_v1` (integer
   operations `MP_*` of `x_metrics/descriptor_schema.mojo`, span check first, result word, error sink), published
   at `x_metrics/mojolearn_x_metrics_host_run.mojo:12-18` into the linear tables.
2. **The linear entry table**: `core/linear_entry_table.mojo:31` `linear_table_publish` (tier/vendor-qualified
   slot names, one schema and operation count per entry; readers resolve once with `entry_table_resolve` and call
   through `EntryRef`).
3. **The training primitives**: `training/host/native_primitive_dispatch.mojo:56` `host_primitive_v1`
   (`PRIMITIVE_ABI_NAME` and the `PRIM_*` codes of `core/native_descriptor_abi.mojo:13-23`), published through
   `core/causal_lm_entry_table.mojo:139` `causal_table_publish`.

A statically linked caller with no Python builds the `EntryRef` by hand: `checks/native_tests/mf_lin6_cv.mojo:101`.

## The template: the regression metrics (wave 3)

`bindings/metrics_reg_door.mojo` (the 18 regression metrics: mean_squared_error, mean_absolute_error and
root_mean_squared_error with options, r2_score with options, the log, percentage, pinball, median, max, explained
variance, Tweedie / Poisson / gamma deviances, the three D^2 scores and regression_report) is converted whole:

| step | before | after |
| --- | --- | --- |
| entry | none: the door built and ran each program | `core/metrics_reg_entry.mojo:73` `metrics_reg_entry_v1`, ABI `mojolearn.metrics.regression.v1`, 18 codes (the `REG_*` of `bindings/metrics_reg_run.mojo`) |
| program | 7 door functions (`_mean_error` .. `_r2_options`, `_regression_report`'s stages) | `reg_metric_request_run` (`bindings/metrics_reg_run.mojo:444`), `reg_report_run` (`:586`, its stages `reg_report_stages`, moved word for word) |
| value refusals | inline in the door | `reg_check_alpha`, `reg_check_target`, `reg_check_weights`, `reg_check_custom`, `reg_metric_shape_check` (`:669`..`:699`), called by the door's UNPACK at the old points; the entry skips them under the admitted bit |
| inputs | inside `metrics_run_plan_slots` | `metric_inputs_unpack` (`bindings/arena_prog_native_door.mojo:570`), the same loop moved whole; `metrics_run_plan_slots` calls it |
| run | `metric_plan_run_from` -> `metrics_run_plan_slots` | `metric_entry_open` -> `metric_entry_run` (`:657`): one `entry_ref_call`, GIL released as before, slots released after |
| PACK | `_reg_result` | `_reg_value`, `_report_item` (a float, a per-output Array, the report dict; the warning words) |

Same builders, stages, arena layout, kernels and routes: no value changes. Per call, versus the old door: the same
Python admissions, the same route and input reads in the same order, the same plan and arena allocations; added one
indirect call and three request arrays on the stack; the custom weights are read once in the entry instead of the
door (one List either way); the Tweedie domain words are built only on a refusal (they were built on every call),
which pays for the entry's copy of the shown power on explicit-power Tweedie calls.


## Converted with the template

| family | entry (ABI, resolver family) | RUN | door |
| --- | --- | --- | --- |
| classification metrics (11 public names: precision_recall_fscore_support, fbeta_score, jaccard_score, balanced_accuracy_score, matthews_corrcoef, multilabel_confusion_matrix, hamming_loss, zero_one_loss, cohen_kappa_score, class_likelihood_ratios, classification_report; wave 4b) | `core/metrics_cls_entry.mojo` `metrics_cls_entry_v1`, `mojolearn.metrics.classification.v1`, NATIVE_FAMILY_METRICS_CLASSIFICATION 2 | `bindings/mcls_classify_run.mojo` `cls_request_run` (the door's builders, which were already the scorers' `mc_*` / `kappa_stages` / `clr_stages`) | `bindings/metrics_exp_cls_door.mojo`: UNPACK (refusals, classes, chosen labels, codes on host or device, the pins) -> `metric_entry_open(prog, ...)` -> `metric_entry_run` -> PACK from the result head and the arrays the entry wrote in place |
| clustering comparisons and scores (6: contingency_matrix, pair_confusion_matrix, normalized_mutual_info_score, adjusted_mutual_info_score; wave 4b; calinski_harabasz_score, davies_bouldin_score: wave 4c) | `core/metrics_cluster_entry.mojo` `metrics_cluster_entry_v1`, `mojolearn.metrics.clustering.v1`, NATIVE_FAMILY_METRICS_CLUSTERING 3 | `bindings/metrics_exp_common_run.mojo` `cluster_request_run` (`contingency_stages`, `nmi_finish`, `ami_finish`) | `bindings/metrics_exp_cluster_door.mojo` `_cluster_run` / `_cluster_entry` (`cluster_score_stages` for the two scores) |
| probability, hinge and ranking metrics (9: brier_score_loss, d2_log_loss_score, d2_brier_score, hinge_loss, dcg_score, ndcg_score, coverage_error, label_ranking_average_precision_score, label_ranking_loss; wave 4c) | `core/metrics_rank_entry.mojo` `metrics_rank_entry_v1`, `mojolearn.metrics.ranking.v1`, NATIVE_FAMILY_METRICS_RANKING 4 | `bindings/metrics_exp_rank_run.mojo` `rank_request_run` (`brier_stages`, `d2_proba_stages`, `hinge_stages`, `row_mean_stage`, `dcg_table`, the ndcg stages; the post-run checks) | `bindings/metrics_exp_rank_door.mojo` `_rank_run` / `_rank_dev_run` |
| curve metrics (6: auc, average_precision_score, top_k_accuracy_score, wave 4c; roc_curve, det_curve, ranking_report, wave 4d) | `core/metrics_curve_entry.mojo` `metrics_curve_entry_v1`, `mojolearn.metrics.curves.v1`, NATIVE_FAMILY_METRICS_CURVES 5 | `bindings/metrics_exp_curve_run.mojo` `curve_request_run` (`auc_xy`, `ap_binary_stages`, `ap_micro_stages`, `ap_ovr_stages` + the edge run's second program, `top_k_stages`), `curve_sized_run` (CV_ROC, CV_DET, CV_REPORT) | `bindings/metrics_exp_curve_door.mojo` `_curve_run` / `_curve_score` / `_curve_out` / `_ranking_report`; sized outputs: stores at the bound n + 1, the entry returns the count, PACK cuts each store in place (`bindings/metrics_program_pack.mojo` `metric_prefix_array`) |
## The way in without Python

Today an entry is found through a `SharedSlot` name that an image fills inside its CPython module init
(`entry_table_publish`, called from a binding's `build_*`). A caller with no Python never runs that init.

The resolver (`core/native_resolve.mojo`): every image may export one plain C symbol beside its PyInit,

```
mojolearn_resolve<binding>(abi, family, mode, vendor, operations) abi("C") -> Int
```

answering the family entry's `NativeDescriptorCall` as a pointer word, or a refusal word (-1 ABI differs, -2 tier
or vendor differs, -3 operation count differs, 0 unknown family): the refusals of `entry_table_resolve`, once, at
resolution time. Each family supplies one Python-free row (`metrics_reg_resolve`, `core/metrics_reg_entry.mojo:148`).
The export is generated with the PyInit by `tools/merged_bindings.py` from its `NATIVE_RESOLVERS` table (line 209),
for the per-binding entry and the merged root alike, modelled on the `@export ... abi("C") -> Int` functions of
`checks/native_tests/entry_table_image_provider.mojo:21-28`. Wired into ONE CPU image:
`_mojolearn_runtime_metrics_host` (identical tier, vendor 0). A family row lives in a module the binding already
imports, so every cache's source closure of the binding holds it; the table is keyed with the generator script.

### What else an image needs before it builds with no Python at all

- Its module body is a CPython module: `bindings/_mojolearn_runtime_metrics_host.mojo:21-24`
  (`build_<name>() -> PythonObject`, `PythonModuleBuilder`), and the generator only knows such bindings
  (`tools/merged_bindings.py:176-182` `binding_names` requires `def build_<name>() -> PythonObject:`). A Python-free
  image needs a root kind with no `build_*`, only resolver exports, and its row in `bindings/merged_groups.json`.
- The generated root imports `std.python` and exports PyInit (`tools/merged_bindings.py` `ENTRY`, `ROOT_HEAD`).
- Its closure reaches Python through the door: the image imports `bindings/classical_metrics_door.mojo`, which
  imports `bindings/metrics_reg_door.mojo` and its Python admissions. A Python-free image imports only the entry
  module (`core/metrics_reg_entry.mojo`), whose closure is Python-free.
- The regression entry's RUN modules sit in `bindings/` though they are Python-free
  (`bindings/metrics_reg_run.mojo`, `bindings/arena_prog_run.mojo`); with the 49 other product files that import
  Python-free `bindings/` modules they move to `core/` or their kernel directory.
- The x_metrics program entry it runs is another image's (`_mojolearn_x_metrics_host`), published only in that
  image's init (`bindings/_mojolearn_x_metrics_host.mojo:91`); that image needs its own resolver row.
- Two route facts are Python dictionary keys of the connected image, not entry answers:
  `bindings/arena_prog_native_door.mojo:702-703` (`x_metrics_run_ranges`, `x_metrics_run_out`); the program entry
  must answer them through `MP_CAPABILITIES` before an outside caller can fill the route flags.
- State and lifetimes that are Python owners today (`bindings/native_owner_registry.mojo`) need the member handle
  form before models and training can cross with no Python.

## Order of the waves

1. Members: lanes 1-7 make each estimator's member the only implementation (wave 3).
2. Functions: one family per lane on the regression-metrics template, largest NONE families first
   (`python_out_of_core_status.py` "per public family").
3. Models and training: the same convention over the existing primitive and block entries, state behind handles.
4. Images: each image gets its resolver row; then the Python-free root kind, and the Python adapter becomes one
   image of its own.

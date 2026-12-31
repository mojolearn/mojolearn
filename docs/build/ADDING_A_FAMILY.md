# Adding a family to the core

What a contributor does to add a family (estimators, public functions or both) to Mojolearn. The family's code is
Mojo in its own top-level directory; everything outside the core is generated from the schema. No language adapter
is edited by hand: every adapter (C, C++, R, Rust, Go, Julia, MATLAB, Mojo and Python over the C library) gets the
family when the generators run.

The per-family pages under `docs/families/` describe what each family computes and what it pins; this page is the
one procedure they share.

## 1. The family's code

- One top-level directory, `<family>/`, holding the bodies (one `@always_inline` body per operation, called by the
  host column and by the device kernel alike), the host column, the device kernels and the family's entry.
- A family imports the shared floor (`src/core/`, `src/capi/`, `src/checks/`) and the allowed leaves of other families only
  (section 4). Code that only this family uses stays in this family, never in `src/core/`.

## 2. The schema

**Estimators.** One file `src/core/schema/<family>.json`: each estimator's name, kind, role, signature (the reference
library's constructor names in order, `"*"` before the keyword-only ones), its parameters in the order they are
checked (stage, readings, packing, rules, value type, doc), its methods (operation, inputs, output, role) and its
fitted attributes, with the family's `"devices"` and `"modes"`. The grammar is
`docs/plans/SCHEMA_READER_SPEC.md`; `tools/ops/gen_member_schema.py`'s docstring is its implementation, and
`src/capi/README.md` "Adding an estimator" walks through one entry. A new family number goes in
`src/core/member_families.mojo`.

**Functions.** One file `src/core/schema/functions/<group>.json`: each public function's path, named values, arrays,
outputs, shape symbols and the core entry it calls (`entry.host`, `entry.device`, `entry.table`).
`tools/ops/gen_function_schema.py`'s docstring is the format and lists the entry check it applies. A function's
conformance cases (values and arrays as data) go in `src/capi/tests/function_conformance_<group>.json`.

## 3. The route rows and the unit

- **Estimators:** the family's route row file `<family>/member_route_rows_<name>.mojo` (for example
  `src/geostat/member_route_rows_p3geo.mojo`), imported and dispatched by `src/core/member_route_resolve.mojo`; its
  admission rows in `src/core/member_host_surface.mojo`.
- **Functions:** the family's function rows file `<family>/function_rows_<group>.mojo` (for example
  `src/signal/function_rows_new_signal.mojo`), imported and dispatched by `src/core/function_route_rows.mojo`.
- **The unit of the split C library:** the rows files and family numbers go in exactly one unit of
  `tools/ops/capi_units.json`, and that unit's root `src/capi/split/unit_<unit>.mojo` (for example
  `src/capi/split/unit_stats.mojo`) imports and dispatches the same rows in the same order as the single library does.
  A family large enough for its own unit gets a new unit row and root. `python3 tools/ops/capi_split.py check`
  refuses a routed family, a rows file or a table that is in no unit or in two.

## 4. The layering

Add the family's directory to its group in `tools/ops/layering.json` (`families[].dirs`), and list any of its
modules that another family imports as an allowed leaf, with the reason. `python3 tools/ops/check_layering.py`
refuses shared code that imports family code and a family that imports another family's non-leaf module.

## 5. Generate

Run from the checkout, in this order:

```
python3 tools/ops/gen_function_schema.py   # the function table, src/capi/mojolearn_functions.h, the cases
                                           # src/capi/tests/conformance.d (member and function conformance: one
                                           # file a unit, and their index)
python3 tools/ops/gen_member_schema.py     # the estimator table, src/capi/mojolearn_estimators.h, the manifest
                                           # src/capi/mojolearn_api.json
python3 tools/ops/gen_adapters.py          # every language's wrappers from the manifest
python3 tools/ops/gen_verify_table.py      # the core verify's tables (src/core/verify_table*.mojo)
```

Commit the generated files with the schema. Each generator takes `--check`, which fails when a generated file
differs from what the schema gives.

## 6. Verification

- **The core verify** (`src/core/core_verify.mojo`) runs one lane per served estimator and one per public function
  with a succeeding conformance case, with no further work. A path the generic case does not reach gets its own
  lane in `src/core/schema/verify_lanes.d/<group>.json` (the fragment format is the `VERIFY_LANES_DIR` note in
  `tools/ops/gen_member_schema.py`). A new lane has no reference until the release records one from the CPU
  column (`python3 tools/ops/gen_verify_table.py --record`); until then the verify reports it OWED.
- **Fault arms.** A patch under `<family>/sabotage/` changes one arithmetic step; its row in
  `tools/identity_lanes/coverage_sabotage.tsv` names the lanes it must move, and
  `tools/identity_lanes/old_to_core_lanes.tsv` maps those lane names to core verify lanes.
  `tools/ops/native_fault_runner.py` (the one fault runner) runs the arms against the core verify; an arm whose lanes map to no core lane is
  reported as NO-LANE. A body shared by both columns needs an arm that moves the lane on both sides.
- **Native checks.** `src/checks/native_tests/<family>_check.mojo`, whose second line is `# native-check: cpu`,
  `# native-check: gpu` or `# native-check: cpu gpu`; its `test_*` functions run under std's TestSuite.
  `tools/ops/native_testsuite.sh` finds it by that line (no registry). Native fault arms are rows of a
  `tools/identity_lanes/*.checks` listing, run by `tools/ops/native_fault_runner.py`.

## 7. The checks a merge runs

`bash tools/ops/merge_checks.sh LOGDIR` runs, among others, `schema` (`gen_member_schema.py --check` and
`gen_adapters.py --check`), `layering` and
`capi` (`tools/ops/check_capi_header.py`). The C library is built by `tools/ops/capi_build.sh` (`--target`,
`--mode`, `--split` for the family units, `--compile-check` for the local `-O0` check; on the Mac through
`tools/compile_slot.sh`).

## 8. Public docs

A family's public names reach docs.mojolearn.org through `docs-site/tools/gen_api.py` (`FAMILIES`: one row with the
family's page title, introduction and public modules). Until the family is verified at a release, its names are
listed in `docs-site/api_exclude.txt` with the reason, and nothing about it goes in the README or the site.

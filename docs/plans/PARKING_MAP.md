# Parking map: what each candidate family owns, and what kept code needs from it

**PARKING WAS WITHDRAWN by Andrew on 2027-01-02, while this map was being written** (`docs/plans/OPEN_WORK_0.9.2.md`, "Parking the scientific
breadth: WITHDRAWN"). Nothing is parked or excluded, and nothing below is to be carried out. This is a reference on what depends on what. One
finding matters although everything stays: doubt 1, a gradient that the split library would not find.

Lane w1476, 2027-01-02, read at the integration branch's `e39b44e2ea`, which holds lanes w1465, w1466 and w1469 and not w1461, w1463,
w1468 or w1471. Nothing was compiled, run or excluded: this is a map by reading and searching. "Kept" and "leave" are the words of
the withdrawn proposal. A bracketed letter names the command behind a number (last section).

**The answer in short.**

- No kept numerical code imports any candidate. The only kept files that name them are registration files [a]. Nothing would have
  to move to core first.
- Three libraries of 144 would disappear (equations, continuation, coupling). The network language, the wider fluids and the finite-element
  breadth live inside libraries that stay, so parking them shrinks a library and removes none.
- At most 143 of 30,803 verify tests would leave (0.46 %). Parking reduces code to compile, document and maintain. It does not
  noticeably reduce the number of tests. Seconds are not recorded, so the time saved is unknown.

## 1. What each candidate owns

Lines are `.mojo` lines of the family's own files, without fault patches and generated rows [b]. "Tests" are tests of
`src/core/schema/verify_lanes.d` that call the family and would leave whole; "cut" are tests that stay with some calls removed or
rewritten [c]. "Arms" are rows of `tools/identity_lanes/coverage_sabotage.tsv` that would leave [d].

| | candidate | own files, lines | library | public functions + classes | tests leave / cut | arms (patches) | recipes |
|---|---|---:|---|---:|---:|---:|---|
| A | equation systems | `src/equations`: 15, 5,008 | `equations`, whole | 16 + 2 | 32 / 2 | 49 (49) | 3 |
| B | continuation | `src/continuation`: 20, 4,629 | `continuation`, whole | 2 | 19 / 0 | 28 (27) | 1 |
| C | coupling | `src/coupling`: 13, 3,363 | `coupling`, whole | 5 | 28 / 0 | 36 (30) | 3 |
| D | network language | `src/sde/network_program.mojo`: 1, 167, and parts of two more | in `sde`, which stays | 2 + 1 | 3 / 4 | 4 (4) | 2 to rewrite |
| E | wider fluids | 8 of the 21 files of `src/flow`: 3,120 of 5,703 | in `flow`, which stays | 10 of 14 | 26 / 2 | 30 (30) | 0 |
| F | finite-element breadth | 4 of the 27 files of `src/fem`: 1,465 of 10,208 | in `fem`, which stays | 4 of 26, and five arguments | 12 to 35 / 4 | 11 to 33 | 1 |

(One cut test, `identity.w1469.balance-of-a-reaction`, uses A and D and is counted in both rows.)

The three library roots `src/capi/split/unit_equations.mojo`, `unit_continuation.mojo` and `unit_coupling.mojo` are 67, 73 and 62 lines
more [b]. None of the candidates has a native check of its own; `src/checks/native_tests/fem_check.mojo` tests kept code and
`src/sde/checks/sde_suite.mojo` names no network [e].

**Names** [f], with their lines in `src/core/schema/function_table_order.txt` (a class has no line):

- **A**, lines 64 to 76 and 124 to 126, `functions/integrate_equations.json`: `integrate.equation_system`, `system_state`, `system_parameter`,
  `system_variable`, `system_equations`, `system_component`, `system_connect`, `system_structure`, `system_describe`, `system_compile`,
  `system_program`, `system_names`, `system_jac_sparsity`, `system_dimensions`, `system_conserve`, `system_conserved`; classes
  `EquationSystem`, `EquationModel`.
- **B**, lines 122 and 123, `functions/integrate_continuation.json`: `integrate.continuation`, `bifurcation_point`.
- **C**, lines 105 to 109, `functions/coupling.json`: `coupling.transfer_matrix`, `transfer_matrix_vjp`, `coupled_program`,
  `solve_coupled`, `solve_coupled_vjp`.
- **D**, lines 77 and 78, in `functions/kinetics.json`: `kinetics.network_structure`, `network_program`; class `ReactionNetwork`.
  `kinetics.simulate_network` (line 79) stays.
- **E**, lines 93, 94 and 97 to 104, in `functions/pde_flow.json`: `pde.navier_stokes_3d`, `darcy`, `navier_stokes_walls`, `finite_volume`,
  `lattice_boltzmann`, each with its `_vjp`. `navier_stokes_2d`, `reaction_diffusion` and their `_vjp` stay.
- **F**, lines 116, 117, 120 and 121, in `functions/fem_forms.json`: `fem.estimate_error`, `mark_cells`, `read_mesh`, `write_mesh`.

**Tests by file** (the sums are the table's):

- **A**: `equations_s13` 12, `equations_s14` 7, `equations_w1469` 2, `equations_w1470` 1, and 10 of `residency_gen_integrate`. Two are cut:
  `identity.s14a.pendulum-in-one-solve` and `identity.w1469.balance-of-a-reaction`.
- **B**: `continuation_s18` 14, `property_gen_integrate` 1 (`fold-parameter`), `residency_gen_integrate` 4.
- **C**: `coupling_s16` 18, `property_gen_coupling` 8, `residency_gen_coupling` 2.
- **D**: of the 18 of `networks_s17`, `structure`, `laws-one-step` and `langevin-one-step` leave. `propensities-by-program`,
  `scores-of-the-laws` and `refusals` are cut, and `balance-of-a-reaction` of `drift_w1469`. The other 12 are the simulators' and `sde.sdeint`'s jumps, and stay, as does
  `residency_gen_kinetics` (1).
- **E**: `pde_darcy_s15` 3, `pde_walls_s15` 3, `pde_volumes_s15` 7, `pde_lattice_s15` 2, `identity.s15.beltrami` 1,
  `property_gen_pde` 2, `gradient_gen_pde` 1, `residency_gen_pde` 7. Cut: `identity.s15.flows-resident` to its reaction part, and
  `identity.w1469.sums-of-fields`, which uses the lattice Boltzmann solver.
- **F**: section 1.2.

**Docs.** Whole pages: `docs-site/user_guide/coupling.md` (its line in `user_guide/index.md` is 44), and `docs/families/equations.md`,
`continuation.md` and `coupling.md`. Sections: `docs-site/user_guide/differential_equations.md` (A from line 23, D from 165, B from
344), `docs-site/user_guide/pde.md` (E: 15 to 20, 67, 134; D: 76), `docs/families/flow.md`, `fem.md`, `sde.md`, `docs/agents/composition.md` 70
and 71, `docs/build/HOT_GROUPS.md` from 948, `CHANGELOG.md` from 16, 37, 57, 115, 183 and 835 [g].

**Recipes** [h]. A: `equations_circuit`, `equations_mass_spring`, `equations_pendulum`. B: `branch_to_oscillation`. C:
`coupled_thermoelastic_bar`, `split_reaction_diffusion`, `split_advection_diffusion`. D: `simulate_reaction_network`,
`network_reacts_and_diffuses`, which can be rewritten over `simulate_network` and a hand-written program. F: `fem_adaptive`.
`fluid_simulate_learn_invert` and `learn_flow_closure` use the 2-D solver alone and stay.

**Language packages.** All generated from the schema by `tools/ops/gen_adapters.py`: C, C++, Go, Julia, Lean, MATLAB (a file a
function), Mojo, Python, R, Rust. One hand-written piece exists: the Python symbols of an `EquationSystem`,
`python_capi/mojolearn_capi/_runtime.py` 11545 to 11625, with `python_capi/tests/test_equation_symbols.py` [i].

### 1.1 The line inside D and E

**D.** `src/sde/network_entry.mojo` is one entry of three operations. Language: `_structure` (177), `_program` (202) and
`src/sde/network_program.mojo`; from `src/sde/network.mojo` the functions `left_null`, `Complexes` and `jacobian_pattern`. Simulators:
`_simulate` (232), `net_tables`, and `network_run.mojo`, `network_body.mojo` and `network_words.mojo`. The struct `Network`, which reads
the two matrices, is used by both and stays. The jump process of `sde.sdeint` (`jump_body.mojo`, `jump_run.mojo`) uses none of it.

**E.** Files that leave: `box_poisson` 287, `darcy` 458, `dual` 89, `fluxes` 230, `lattice` 517, `volumes` 794, `volume_entry` 227, `walls` 518. No
kept file of `src/flow` imports them except `flow_entry.mojo` (17, 18, 22, 23) [j]. The 3-D solver has no file of its own: it is the same body as
the 2-D one with `axes` 3, so parking it removes a name and one instance. Keeping it costs 5 of the 26 tests.

### 1.2 The line inside F

Three different things are under this heading, and only the first can be excluded as the others are.

| part | what it is | tests | arms | can it leave the library? |
|---|---|---:|---:|---|
| F1 | `estimate_error`, `mark_cells`, `read_mesh`, `write_mesh`: `estimate.mojo` 201, `error_cells.mojo` 290, `mesh_file.mojo` 227, `mesh_text.mojo` 747 | 12 | 11 | yes: four functions, four files, and the `ErrorBody` branch of `src/fem/cells.mojo` (27 and 123) |
| F2 | `refine(marked=, edge=)` | 6 | 7 | partly: `_locally` in `refine.mojo` (99) and the splitting steps of `refine_cells.mojo`. The rest of both files serves uniform refinement |
| F3 | degree 3; `element='DG'`; `spaces` (mixed); curves, surfaces and `geometry` (curved cells) | 17: 6, 4, 2, 5 | 15 | no: values of arguments inside the bodies that stay (`form_cells.mojo`, `form_entry.mojo`, `reference.mojo`, `cells.mojo`). Parking means refusing the values in words; the code is still compiled, or is cut out by an edit of kept kernels |

Staying in every case: the mesh constructors, uniform `refine`, `function_space`, `locate_dofs`, `quadrature`, `tabulate`, every
`assemble_*`, `residual_jvp`, `residual_vjp`, `solve`, `solve_vjp`, `evaluate`, `evaluate_vjp`, `dirichlet_bc`.

F1's tests: `mark-cells`, `mark-many`, six of files, three `property` tests of the estimate, one residency test. F2's: `refine-longest`,
`refine-newest`, `refine-closure`, `refine-tetrahedra-conform`, `transfer`, `fem-refined-points`. F3's: degree 3 (`space-degree-three`,
`tabulate-degree-three`, `fem-degree-three`, `fem-triangles-degree-three`, `fem-tetrahedra-degree-three`, `fem-third-points`), DG
(`evaluate-trapezoid`, `fem-upwind-adjoint`, `fem-interior-penalty`, `fem-broken-space`), mixed (`fem-stokes`, `fem-stokes-iterated`), and geometry
(`fem-curve-slope`, `fem-curved-slope`, `fem-bent-curve`, `fem-arc-length`, `fem-cylinder-area`). Cut: `s12.refusals`, `s12.transfers`,
`s10d.form-read-float64`, `fem-component-places`.

Integrals over the facets between cells (`interior_program`) are counted as forms and stay. They are what a DG method is written with, so
Andrew may see them as part of the breadth.

## 2. The edges that matter

### 2.1 Every import from kept code into a candidate [a]

| kept file | what it names | breaks if the family leaves? | smallest change |
|---|---|---|---|
| `src/core/function_route_rows.mojo` 295, 297, 301, 303; 553 to 562; 575, 576, 617 | each family's function rows and table names | yes, by registration | A, B, C: remove the import, the branch and the table name. D, E, F: none |
| `src/autograd/rule_rows.mojo` 124, 125; 337, 339 | the gradient rules of B and C | yes, by registration | remove import and branch. A has no rules. D, E and F keep theirs (`rule_rows_sde`, `_flow`, `_fem`) |
| `src/capi/split/front/autograd/rule_rows.mojo` 93, 238 | `SPLIT_UNIT_COUPLING` | yes: the constant is written from the unit map, so it no longer exists | remove the import and the term |
| `src/capi/split/front/core/function_schema_rows.mojo` | the three units | no: generated | regenerate |
| `src/autograd/solver_node.mojo` 246, 247, 253 | the names of E's functions, as text | no: a name nobody asks for | remove the names |
| `src/core/error_identifiers.mojo` 724 | `flow/darcy.mojo`'s message | no: text | remove with Darcy |

There is no other import: no family, kernel or native check that stays imports `equations`, `continuation`, `coupling` or a parked file of `flow`, `sde`
or `fem`. **No layering defect of the kind the brief asks about (a kept leaf living inside a candidate) was found.**

### 2.2 The shared leaves of this wave

All of them live on the kept side. The candidates import them, not the reverse [k].

| leaf | who keeps it in use | parking breaks it? |
|---|---|---|
| `src/core/split_flow.mojo` (leapfrog) | `bayes`, `astro`, `mechanics`; no candidate imports it | no |
| `src/usermodel/record_value.mojo` | `sindy/simulate.mojo`, `sindy/universal.mojo` | no (A and B stop using it) |
| `src/usermodel/record_save.mojo`, `src/mol/record.mojo`, `src/mol/weno5_numbers.mojo` | `sindy`, `mol`, `sde` | no |
| `src/stiff/column.mojo`, `cells.mojo`, `program.mojo`, `ark_table.mojo` | the stiff solvers; `flow`'s kept files | no |
| `src/core/library_call.mojo` | `control` | no |
| `src/autograd/rule_duplicates.mojo`, `src/optimize/record_slopes.mojo`, `sensitivity_program.mojo` | `autograd`, `optimize`, `operators`, `mol` | no |
| `src/usermodel/tangent_element.mojo` | `stiff/cells.mojo` | no |
| `src/formats/sparse_matrix.mojo` | `formats`, `sparse` | no |
| `src/fem/words.mojo` (`f32w`) | `fem`; C's `transfer_cells.mojo` 28 | no |
| `src/cde/row_sums.mojo` | `mechanics` | no |
| `src/stiff/given.mojo`, `iteration_matrix.mojo`, `structure.mojo` (branch `lane/w1461`) | `stiff/system.mojo`, `factor.mojo`, `adjoint.mojo` | no |
| `src/sindy/session_calls.mojo` `record_text`, `array_text` (branch `lane/w1468`) | `sindy` | no |

### 2.3 Where parking would take a test away from code that stays

This is the real risk. Nothing fails to compile, but a kept body loses the only test or fault arm that watches it.

| kept code | today's only test or arm | what to do in the same change |
|---|---|---|
| `reset_steps` of `solve_ivp` and `forward_sensitivity` (`src/optimize/hybrid_body.mojo`) | three tests of `equations_s14a.json`, a file named for A, and five arms in `src/optimize/sabotage/s14a_*` | keep the three tests and the five arms; move the tests to a file named for the integrators |
| `reset_steps` of `dae.solve_dae` | `identity.s14a.pendulum-in-one-solve`, whose programs an `EquationSystem` writes. No other test file of `verify_lanes.d` holds `reset_steps` [l] | rewrite it over programs captured by hand |
| the check of a state that is not finite, `src/flow/request.mojo` | arm `s15a-state-unchecked`, which names only `gas-steps` and `lattice-steps` | give `navier_stokes_2d` or `reaction_diffusion` a refusal test, and point the arm at it |
| the simulators' rates given by a program, and their Michaelis-Menten and Hill slopes | `propensities-by-program` and `scores-of-the-laws`, whose program `network_program` writes; arms `s17-program-score-unpulled`, `s17a-half-slope-without-its-power` | write the two programs by hand in the tests |
| `fem.evaluate`'s search for a place, `solve_vjp`'s transposed system (F3 only) | arms `s12-locate-once` and `s12-adjoint-not-turned`, each named by one DG test | point them at a test of a continuous element first |
| the arm rows `residency-integrate`, `residency-pde`, `residency-counted` | lists that may name leaving tests | written by `tools/ops/gen_residency_tests.py`: regenerate |

## 3. Edges between the candidates, and the order

- **C uses F.** `coupling.coupled_program(kind='form')` writes a form for `fem.solve`, and the test `coupled-monolithic` and the
  recipe `coupled_thermoelastic_bar` use `spaces` (mixed elements). C leaves before F3 or with it. F1 and F2 do not touch C.
- **D and E** meet only in the recipe `network_reacts_and_diffuses`, which hands D's program to `pde.reaction_diffusion` (stays).
- **A and B** import no other candidate. **E and F** do not meet.
- **Inside E** the order matters: `volume_entry.mojo` 9 takes `SharedRows` from `darcy.mojo`; `darcy`, `walls` and `lattice` take
  `box_poisson.mojo`. Darcy cannot leave while finite volumes stay, unless that struct moves. All five leave together, or 3-D alone stays.
- **Inside A** index reduction (S14), components and units are operations of one entry, so they leave together.

Nothing forces more than one step: **A, B, C, D, E, F1**, then F2 and F3 if wanted. They should still be one change. A
unit's number is its place in the map (`tools/ops/capi_split.py` `_unit_index_lines`), and `core/split_unit_names.mojo`, which every library root
imports, is written from it: each removal of a unit moves every library's build key once. Done before the optimized compile, in
one change, that costs nothing extra.

## 4. Lanes of this night that write into a candidate

Read from their branches and, for w1471 and w1463, their uncommitted files, before w1465, w1466 and w1469 merged [m].

| lane | what it writes | parked with the family | stays useful |
|---|---|---|---|
| w1471, second half: float64 flows | 13 uncommitted files of `src/flow` | `box_poisson`, `darcy`, `walls`, and what it goes on to do in `volumes`, `lattice` and the 3-D instance | the float64 Fourier transform; `incompressible`, `mode_steps`, `mode_table`, `march`, `navier_entry`, `point_program`, `reaction`, `request`, `transform` |
| w1468 and its audit: estimation by name | 4 functions (`system_fit`, `system_fit_vjp`, `system_identifiability`, `system_design`), 9 tests, 15 fault patches, `estimate.mojo` 1,149 lines | all of it, with A | two text helpers moved into `src/sindy/session_calls.mojo` |
| w1469 (merged): conservation | 3 functions of A (`system_dimensions`, `system_conserve`, `system_conserved`), 2 tests; and `integrate.invariant_drift` with its `_vjp` in `src/sensitivity`, 8 tests | the 3 functions and the 2 tests | `invariant_drift`, which imports no candidate. Two of its 8 tests must be rewritten: `balance-of-a-reaction` uses A and D, `sums-of-fields` uses the lattice Boltzmann solver |
| w1461: implicit coupling with matrices | `src/coupling/implicit.mojo`, 3 tests [m] | the coupling part, with C | the cut of `stiff/factor.mojo` into `given`, `iteration_matrix` and `structure`; the transposed solve in `src/decomposition/iteration_factor_run.mojo` loses its one caller and should be looked at |
| w1463, item 7: a sparse constant in a program | not started in its tree | only `coupled_program`'s use of it | the sparse constant itself, which any large program can use |
| w1463: second derivatives of a form; w1466: float64 of the forms | `src/fem` | the float64 of `error_cells.mojo` and `estimate.mojo`; a gradient of `estimate_error` | everything for the residual, the Jacobian, `solve` and `evaluate` |

Had parking gone ahead, w1468 and w1461 would still merge first: the branch `park/sciml-breadth` should hold the finished state.

## 5. What exclusion touches

### 5.1 The precedent

There is no "parked" state in the tools: a search of `tools/ops` for `parked` and `removed` finds none [n]. `opt_in` in the unit map is not one: it
says which tests reach a unit, and "no build step reads the entry".

There is a rule for a removed function. `function_table_order.txt` is append-only for what is added; for what leaves, its own head says
"A function removed or renamed: remove or rename its line", and `gen_function_schema.py` 1021 repeats it. All 39 functions stand in
named lines, none in the base, so `base 5540` does not change. The functions after them move up, once.

### 5.2 Three things that make "leave the source where it is" incomplete

1. `gen_function_schema.py` 938 and `gen_member_schema.py` 12421 read every `*.json` of `functions/` and `verify_lanes.d/`. A file left there is
   exposed. Parked rows must move out: a subdirectory is outside both searches (`functions/parked/`, `verify_lanes.d/parked/`).
2. `tools/sabotage_patches_apply_check.py` takes every `src/*/sabotage/*.patch` and fails on one that no arm names. The arm rows leave, so the
   patches must leave that directory too. The same check refuses an arm that names an unknown test.
3. `tools/ops/check_layering.py` refuses a source directory in no group, and a unit in none. So the "stats" row of
   `tools/ops/layering.json` (1078) keeps the three names under `dirs` and loses them under `units`. It reads every JSON under `src/core/schema`
   too, parked ones included; whether it objects to them is not known.

The simplest form that avoids all three: make the branch `park/sciml-breadth` at the full state, then remove the parked files from the
integration branch. The source stays in git, not in the tree. That differs from the proposal ("source stays in the tree"), so it is Andrew's choice.

### 5.3 The list, per family

1. **Branch** `park/sciml-breadth` at the merged state, before anything below.
2. **Unit map** `tools/ops/capi_units.json`: remove the rows at 649 (continuation), 657 (equations), 665 (coupling), and their three roots. Edit the
   notes of `sde` (D), `flow` at 653 (E) and `fem` at 573 (F).
3. **Registration**: the files of section 2.1. For E also `src/flow/flow_entry.mojo` (imports, branches, `FLOW_FN_OPERATIONS`) and
   `src/flow/rules_flow.mojo`; for D `src/sde/network_entry.mojo`; for F1 `src/fem/table_entry.mojo` 23, 27, 49 to 54, 74, 75,
   `src/fem/cells.mojo` 27 and 123, `src/fem/rules_fem.mojo` 488. Keep the other operations' numbers and refuse the
   missing ones, so no request layout or table name moves.
4. **Schema**: A, B and C: one file of `functions/` each. D, E and F1: the named rows of `kinetics.json` (with its `objects`), `pde_flow.json` and
   `fem_forms.json`. Remove the 39 lines of `function_table_order.txt`. `table_order.txt` names none of them.
5. **Side tables** in `src/core/schema` [o]: `call_facts.tsv` (241 lines name a candidate; A 7426 to 7472, C 7583 to 7631),
   `gradient_reasons.tsv` 506, 507, 509, 514, 515, 519, `see_also.tsv` 8, 9 and 13, `property_tests.tsv` 15 lines by name and the F2 and F3 rows of
   section 1.2. Also `tools/ops/residency_tests_listed.tsv` 30 and 31, `src/capi/tests/default_cases_listed.json` 166, 167, 494, 495,
   `tools/ops/front_names_facts.tsv` 44 (wording) and 45, `tools/measurement_coverage.py` 458 to 466.
6. **Verify**: the test files and rows of section 1, the cuts of sections 1 and 2.3, the arm rows, the patches. The reference files
   `src/core/verify_references/equations.json`, `continuation.json` and `coupling.json` hold no reference yet and go.
7. **Layering**: the `units` list, and the wording of the leaf rows at 532 to 535, 942, 1127, 1214, 1215 and 1218. 1214 and 1215 were made
   leaves for the mesh files alone: with F1 gone they can be withdrawn.
8. **Tests of our tools**: `tools/tests/test_check_tiers.py` 616, 618, 625; `tools/tests/test_declared_functions.py` 126. For A also
   `_runtime.py`'s symbols and `test_equation_symbols.py`.
9. **Docs and recipes**: section 1; `docs-site/tools/gen_api.py` 169 (wording), 282 to 290; `docs/plans/OPEN_WORK_0.9.2.md`.
10. **`docs-site/api_exclude.txt`: nothing is needed.** It lists names that exist in the package and are hidden (name, tab, reason), and its
    head says a line is "a defect to fix before the release". A parked name is not in the package.
11. **Generate**, in this order, the orchestrator only: `gen_property_tests.py`, `gen_residency_tests.py`, `gen_function_schema.py`,
    `gen_member_schema.py`, `gen_adapters.py`, `gen_verify_table.py`, `gen_catalog.py`, `capability_coverage.py`,
    `core_reach.py --budget write`, then `capi_split.py check` and the merge checks. The generators delete the rows file of a unit that is no longer in the map
    (`gen_function_schema.py` 5972).

**Bringing a family back** is `docs/build/ADDING_A_FAMILY.md` from the parked branch: take its files, schema, tests, arms and patches;
append its unit at the END of the map; append its functions at the END of `function_table_order.txt`; restore the registration lines;
generate; compile; fix what moved in the leaves since. The leaves of section 2.2 are the ones to compare first.

## 6. What is saved

| | libraries | own lines no longer compiled | public names | verify tests | fault arms |
|---|---:|---:|---:|---:|---:|
| A | 1 | 5,075 | 18 | 32 | 49 |
| B | 1 | 4,702 | 2 | 19 | 28 |
| C | 1 | 3,425 | 5 | 28 | 36 |
| D | 0 | 167 and parts | 3 | 3 | 4 |
| E | 0 | 3,120 | 10 | 26 | 30 |
| F1 | 0 | 1,465 | 4 | 12 | 11 |
| **A to F1** | **3 of 144** | **17,954** | **42** | **120 of 30,803 (0.39 %)** | **158** |
| F2 and F3 | 0 | little | 0 | 23 more (143, 0.46 %) | 22 more |

- The function table has 5,663 functions (base 5,540 and 123 named lines) [f]; 39 of the 42 names are functions.
- 30,803 is the count of `src/core/verify_expectations.tsv` as last generated, at `49b481a2b9` (2027-01-01 20:39). Some test files are newer, so
  the next generation will give a larger total.
- **Closure lines are not known.** `tools/ops/core_reach_budget.tsv` has no row for equations, continuation, coupling or flow. It has `sde` 74,892 and
  `fem` 71,704. `python3 tools/ops/core_reach.py --budget write` fills it. Most of any such closure is core and shared leaves, compiled once more for
  each library.
- Once merged, w1468 and w1461 add 4 functions and 12 tests to A and C.
- What is not counted: no more documentation, language packages, catalog entries, audits, float64 and second-derivative passes for these families.
  That is where most of the cost of keeping them lies, and no command here measures it.

## 7. What a user would lose

- **A.** Writing a model as named equations with units and reusable parts, and solving mechanisms with constraints without reducing
  them by hand. They would write the right-hand side as a program.
- **B.** Following a steady state or an oscillation as a parameter changes, and finding where it appears, disappears or loses stability.
- **C.** Letting two simulations exchange values as they run, with gradients through both, and carrying a field from one mesh to another.
- **D.** Describing a reaction network once and getting its rate equations, its noise and its conservation laws from it. The stochastic simulation
  of a network given by its two matrices stays.
- **E.** Fluids in three dimensions, between walls, compressible gases, lattice Boltzmann, and flow through porous media. Two-dimensional periodic flow,
  reaction-diffusion and the older shallow-water solver stay.
- **F1.** Estimating where a finite-element answer is wrong, and reading or writing Gmsh and VTK mesh files. **F2 and F3.** Refining
  only part of a mesh, cubic elements, discontinuous and mixed elements (so Stokes flow), and curves, surfaces and curved cells.

## Doubts

1. **A defect found on the way, not fixed; it stands now that B stays.** `src/capi/split/front/autograd/rule_rows.mojo` says in its note (167) that the
   unit `continuation` answers gradient rules, and `unit_continuation.mojo` 53 does, but `_holds_rules` (201 to 240) does not name it, and line 402
   asks only the units that function names. By reading, the split library does not find the gradient of `integrate.bifurcation_point`, and
   `tools/tests/test_rule_units.py` `test_the_units_the_door_names_are_the_units_that_answer` (106) fails. The repair is the import of
   `SPLIT_UNIT_CONTINUATION` beside line 93 and the term `or unit == SPLIT_UNIT_CONTINUATION` beside 238.
2. Whether `check_layering.py` counts a leaf row with no reader as stale, and whether it accepts JSON files in a `parked/` directory.
3. Whether a check compares the operations text of `fem/table_entry.mojo` 32 and `flow/flow_entry.mojo` 27 with the schema, which would refuse
   numbers with holes.
4. Tests were matched by the function names in their text. A test that reaches a candidate without naming it would be missed; none was
   seen.

## The commands

All in this worktree, with `git grep` unless said.

- [a] `-n -E "(from|import) (equations|continuation|coupling|flow|fem)(\.| )" -- "*.mojo"` without the five directories; for `sde`,
  `-n "network" -- "src/sde/*.mojo"`.
- [b] `-c ""` on each directory's `*.mojo` and on the unit roots; totals by `rg -q --stats "" <dir> -g "*.mojo"`.
- [c] `-c -E '^ *\{"lane":'` on the files of `verify_lanes.d`, then the tests' names and the functions each calls by
  `rg -n -o '"lane": "[^"]*"|"function": "[^"]*"'` and by the function paths, which also finds calls inside a session's text.
- [d] `rg -c "<tab><family>/sabotage/"` on the arm table; patches by `rg -q --stats "" src/<family>/sabotage`; the file each patch edits by
  `"^+++ "`.
- [e] `-n -E "EquationSystem|ReactionNetwork|fem\.[a-z_]+|kinetics"` on the native checks and suites.
- [f] `-n -o -E '^      "name": "[A-Za-z_0-9.]+"'` on the six schema files; the order file printed with its line numbers.
- [g], [h], [i] `-l` and `-n` for the public names over `docs`, `docs-site`, `recipes`, `python_capi` and the other packages.
- [j] `-n -E "^ *from flow\."` in `src/flow`.
- [k] `-n -E` for each leaf's module name over `src/*.mojo`; on the branches `lane/w1461`, `lane/w1464`, `lane/w1465`, `lane/w1468`, `lane/w1469` for the
  ones not merged.
- [l] `-n -E "reset_steps"` over `verify_lanes.d` and `property_tests.tsv`.
- [m] `git diff --stat lane/w717-join...lane/<lane>`, `git status --short` in the trees of w1471 and w1463, and [c]'s count on the branches.
- [n] `-n -i -E "parked|removed_|\"removed\"|append-only|append only" -- tools/ops`.
- [o] `-c -E` for the candidates' public paths over the side tables.
- Units: `-c '{"unit":' -- tools/ops/capi_units.json`, 144.

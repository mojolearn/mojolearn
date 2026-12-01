# usermodel: what the integrator registers (lane nf-usermodels, 2026-12-01)

User-defined models ride on the families that run them (bayes, optimize). The lane created only new files; every
edit to an existing file is below, as exact lines or as a patch that `git apply`s to the tree as the lane left it.

## 1. Hook patches (apply both, in any order; each is checked with `git apply --check`)

- `bayes/usermodel_hooks.patch`: bayes/models.mojo (MODEL_USER import; branches in `model_dim`,
  `model_data_words`, `model_sites`, `model_logp_grad`, `constrain_body`), bayes/run.mojo and bayes/device.mojo
  (`plan_model_at` at the start and segment tasks / k_init and k_segment, so a user model's view names its own
  chain's scratch), bindings/bayes_mcmc_door.mojo (UserModel admission in `_model`, its site sizes and names, the
  widened PL_STRIDE, the refusal text). A built-in model's path is unchanged word for word: each hook is one compare
  per call or per chain and launch, none inside a loop.
- `optimize/usermodel_hooks.patch`: optimize/objective_body.mojo (OBJ_USER branch in `opt_objective`),
  optimize/device.mojo (the plan's word count for A, no words for b), bindings/optimize_door.mojo (UserObjective in
  `_min_objective`, `want` 0, A = the plan and m = its scratch words).

## 2. Public names

- `python/mojolearn/bayes.py`: after the `_bayes_door` import add
  `from ._bayes_usermodel import UserModel  # lane nf-usermodels (2026-12-01): a log density stated as a program`
  and `"UserModel"` in `__all__` after `"HierarchicalNormalModel"`.
- `python/mojolearn/optimize.py`: `from ._optimize_usermodel import UserObjective  # lane nf-usermodels
  (2026-12-01): an objective stated as a program` and `"UserObjective"` in its `__all__` (or its public-name list).
- `python/mojolearn/_verify_device.py` `NON_COMPUTING`: add `"UserModel", "UserObjective",` with the comment
  `# user-model specifications (nf-usermodels, 2026-12-01): bayes.MCMC and optimize.minimize carry the side`.
- `python/mojolearn/_surface_bayes.py` `classes`: add `"bayes.UserModel"`; `host_modules`: add
  `"usermodel/arith.mojo", "usermodel/words.mojo", "usermodel/eval.mojo", "usermodel/lower.mojo",
  "bayes/usermodel_body.mojo", "bayes/usermodel_view.mojo", "bindings/usermodel_unpack.mojo",
  "bindings/bayes_usermodel_door.mojo"`; `training_lanes`: add `"usermodel-bayes"`; `TRAINING_LANE_NAMES`:
  `"usermodel-bayes": "UserModel through NUTS (a user Gaussian) and HMC (a two-input user logistic regression)"`;
  `PUBLIC_PENDING_LANES`: `"usermodel-bayes": "no reference"`.
- The optimize family's surface fragment, the same way: `"optimize.UserObjective"`; host modules
  `"usermodel/arith.mojo", "usermodel/words.mojo", "usermodel/eval.mojo", "usermodel/lower.mojo",
  "optimize/usermodel_objective.mojo", "bindings/usermodel_unpack.mojo", "bindings/optimize_usermodel_door.mojo"`;
  lane `"usermodel-optimize"`: `"UserObjective through L-BFGS-B (three starts) and Nelder-Mead"`, no reference.

## 3. Builds and groups

- No new binding. The bayes bindings (`bindings/build_x_bayes.sh`, `bindings/build_x_bayes_host.sh`) and the
  optimize bindings compile the new modules through the hooks; `usermodel/` and `training/checkpoint.mojo` must be
  on their include path (`-I .`, as every family's). `training/checkpoint.mojo` imports `core/sha256.mojo`,
  `core/identity_trace.mojo` and `bindings/byte_checkpoint_native_run.mojo` (host code only; the lowering never runs
  in a kernel).
- `bindings/release_families.json` python rules: `["_bayes_usermodel.py", "bayes"]` (already matched by
  `_bayes*.py`), `["_optimize_usermodel.py", "optimize"]`; module rules: `usermodel/` belongs to BOTH families
  (a change to it rebuilds and re-records bayes and optimize). Lanes: `python3 tools/release_families.py derive
  --write` (declared in `bindings/lane_tests/usermodel.json`).
- `bindings/development_groups.json`: nothing new (the modules join `x_bayes` and the optimize groups by import).

## 4. Verify lanes and sabotage arms

- Lanes `usermodel-bayes`, `usermodel-optimize` (`tools/identity_lanes/usermodel.py`): two-sided, RECORD OWED at the
  release. `tools/identity_break.py` `LANE_REVISIONS`: if the convention stamps new lanes,
  `"nf-usermodels-20261201-1"` for both.
- `tools/fixture_floors.py` (if per-lane): usermodel-bayes 4 chains x 40 warmup x 24 draws and 3 x 40 x 16 over 32
  rows; usermodel-optimize 3 starts x 2 variables, 100 / 120 iterations.
- `tools/identity_lanes/coverage_sabotage.tsv` (TAB separated: arm, patch, bindings, side, lanes, why):
```
coverage-usermodel-reduce	usermodel/sabotage/usermodel_reduce_partial.patch	build_x_bayes,build_x_bayes_host	cpu+gpu	usermodel-bayes	usermodel/eval.mojo _reduce_one drops the fourth partial of every reduction (lane nf-usermodels): the 32-row logistic log likelihood moves, every HMC draw moves on both sides. Not yet measured.
coverage-usermodel-backward	usermodel/sabotage/usermodel_backward_mul.patch	build_x_bayes,build_x_bayes_host	cpu+gpu	usermodel-bayes	usermodel/eval.mojo um_backward gives a product's second operand its own word (lane nf-usermodels): the gradient of y z in the user logistic model moves, every HMC trajectory moves on both sides. Not yet measured.
coverage-usermodel-lower	usermodel/sabotage/usermodel_lower_matmul.patch	build_x_bayes,build_x_bayes_host	cpu+gpu	usermodel-bayes	usermodel/lower.mojo lowers matmul with one inner term fewer (lane nf-usermodels): X w drops its second column, the logistic draws move on both sides. Not yet measured.
coverage-usermodel-bayes	usermodel/sabotage/usermodel_bayes_sites.patch	build_x_bayes,build_x_bayes_host	cpu+gpu	usermodel-bayes	bayes/usermodel_body.mojo user_constrain writes every named draw negated (lane nf-usermodels): both parts' samples move on both sides. Not yet measured.
coverage-usermodel-optimize	usermodel/sabotage/usermodel_optimize_value.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	usermodel-optimize	optimize/usermodel_objective.mojo user_objective negates the value without a gradient (lane nf-usermodels): Nelder-Mead climbs, its part moves on both sides. Not yet measured.
```
- Static check: `for p in usermodel/sabotage/*.patch; do git apply --check $p; done` (each applies to the tree with
  or without the hook patches: none touches a hooked file).

## 5. Native checks

`usermodel/checks/usermodel_check.mojo` (`# native-check: cpu gpu`, a TestSuite `main()` over
`test_usermodel_language`, `test_usermodel_bayes`, `test_usermodel_optimize`): register it where the native-check
runner discovers suites (move it to `checks/native_tests/usermodel_check.mojo` unchanged, or add `usermodel/checks/`
to the search). It needs both hook patches applied.

## 6. Docs and README

- `docs-site/user_guide/bayes.md`: a "Your own model" section from the `UserModel` docstring (the program's inputs
  are the sites, the density on the unconstrained space, the operation list, the example).
- `docs-site/user_guide/optimize.md` (or the optimize page): a "Your own objective" section from `UserObjective`.
- README table, the bayes row: append "; your own log density as a captured program"; the optimize row: append
  "; your own objective as a captured program".

## 7. Depends on other nf lanes

None. The language is autograd's captured program record (`autograd/program.mojo`, read here word by word without
importing the tape) and its checkpoint (`training/checkpoint.mojo`).

# Define-based sabotage arms in product files: the plan to make them patches (lane w591a, 2026-12-21)

Not converted in w591 / w591a (the brief: plan only). Inventory: `define_arms_in_product.tsv` (162 product files),
`test_only_in_product.tsv`.

## The inventory, checked

Ten rows sampled (every 16th: arima_oracle, astro host, nn_ctc_ops, session_ops_extra_sabotage, forest_host_groves,
gbdt histogram_utils, glm multi_gpu, medimg seg_host, resample multi_gpu, svm smosolver), each file grepped for
`MOJOLEARN_[A-Z0-9_]*SABOTAGE[A-Z0-9_]*`: 9 of 10 rows exact. One miss, fixed in the TSV:
`src/ensemble/forest_host_groves.mojo` also holds `MOJOLEARN_FOREST_HOST_SABOTAGE`. The column "what a change rebuilds"
is right: the arm is a `comptime if is_defined[...]()` branch inside the product file, so the file is in its library's
staged closure and any edit of an arm moves that library's build key, its native checks and its verify rows, though no
default build compiles the branch's code (AGENTS.md part 6: it is still parsed and type-checked in every build).

Families by file count: autograd 35, gbdt 14, gemm 7, training 6, svm 6, ensemble 6, x_decomp 5, sequence /
holtwinters / glm / core 4 each, then 30 families of 1 to 3 files. 30 listing rows run a define arm today
(`<driver>\t-D MOJOLEARN_<X>=1`, tools/ops/native_fault_runner.py `_DEFINE_ARM`); the rest are run by native checks'
own build lines or pixi tasks folded into the listings.

## The conversion of one arm (the unit of work)

1. Read the `comptime if is_defined["MOJOLEARN_<X>_SABOTAGE"]()` branch and the default branch beside it.
2. Write `<family>/sabotage/<x>.patch`: the default branch replaced by the sabotage branch's body, as a unified diff of
   the product file (the form of every `.patch` arm: `--- a/<path>` relative to src/, one `# SABOTAGE <id>` comment on
   each changed line). Check it with `git apply --check --directory=src` (static; a round may run it).
3. Delete the branch and the define from the product file, leaving the default branch's code exactly as the default
   build compiled it (so the default build's bits do not change: the deleted code was never compiled into it).
4. Replace each listing row `<driver>\t-D MOJOLEARN_<X>=1` by `<driver>\t<family>/sabotage/<x>.patch`; a pixi task or a
   check's build line that passed the define is changed to the listing row (one runner: native_fault_runner.py).
5. Tombstone nothing: the arm is not deleted, it moves form (the define's name is recorded in the patch's comment so a
   search finds it).

## What proves a conversion keeps the arm able to break what it says

- The same driver, the same verdict: native_fault_runner.py runs the row before (define) and after (patch) on the
  same commit pair; both must be CAUGHT, and the driver's failing test (its name in the run log) must be the same.
- The patched source equals the define build: `git apply` of the patch on the converted file gives the code the define
  selected, compared token for token with the old branch (a tools/tests test per family that reads the old commit's
  branch and the patch's added lines: no build).
- The default build is unchanged in code: the converted file less its patch is the old file less its sabotage branch
  (the same test), so the family's bits and its verify references stand; its build key moves once (the file changed).

## Lane-sized, family by family (no two lanes edit one file)

| lane | families | files |
| --- | --- | --- |
| A | autograd (session_ops_extra_sabotage and the nn_* ops) | 35 |
| B | gbdt, xtrees, isolation_forest | 20 |
| C | gemm, x_decomp, core, solver | 19 |
| D | training, sequence, transformer, tokenizer, holtwinters, tsa, statespace, signal | 21 |
| E | svm, glm, ensemble, neighbors, x_neighbors, spectral, dbscan, cluster, x_cluster, hierarchy, umap | 35 |
| F | the rest (gaussian_process, resample, x_prep, x_metrics, x_linear, x_fft, x_cnn, x_ann, preprocessing, portfolio, pkpd / pmx / pharmadev, arima, astro, medimg) | 32 |

Each lane: convert, run nothing; its audit-and-fix lane checks every patch applies and every branch's deletion leaves
the default code; the orchestrator runs the fault rows of that family once (release-only work, AGENTS.md part 1:
building and running arms is the release's; the static apply check may run in a round).

#!/bin/sh
# Run THIS LANE'S checks, and nothing else.
#
# Deliberately not a pixi task: `pixi.toml` is a shared root file that a
# parallel lane is also editing, and rule 12 says file convergence is what
# predicts integration pain. Deliberately not the repository's full suite
# either -- rule 12 again: own checks only, one merge-time run.
#
# NO TIMING NUMBER is taken by any of them. Some of them DO enqueue kernels --
# range_kernel_check, split_reduce_check, score_kernel_check and
# device_tree_check run on the GPU
# and check device output per cell against a host oracle. (This header said
# "every check here is host-side, no kernel is enqueued" until 2026-08-21; it
# was false from the moment the range kernel landed.)
#
# (Moved from src/extratrees/tools/ by lane src-no-python, 2026-12-09: no program under src/. It still runs in src/,
# the Mojo import root, so every path below is import-root-relative and `-I .` is the import root; pixi finds the
# manifest one directory up.)
set -eu
cd "$(dirname "$0")/../../src"

checks="
extratrees/checks/split_check.mojo
extratrees/checks/params_check.mojo
extratrees/checks/flatnode_check.mojo
extratrees/checks/pcg_rng_check.mojo
extratrees/checks/fixtures_check.mojo
extratrees/checks/objectives_check.mojo
extratrees/checks/fixed_point_check.mojo
extratrees/checks/partition_check.mojo
extratrees/checks/range_draw_check.mojo
extratrees/checks/builder_check.mojo
extratrees/checks/leaf_check.mojo
extratrees/checks/feature_sampler_check.mojo
extratrees/checks/host_splitter_check.mojo
extratrees/checks/tree_check.mojo
extratrees/checks/forest_check.mojo
extratrees/checks/range_kernel_check.mojo
extratrees/checks/quality_band_check.mojo
extratrees/checks/estimator_check.mojo
extratrees/checks/split_reduce_check.mojo
extratrees/checks/score_kernel_check.mojo
extratrees/checks/partition_leaf_kernel_check.mojo
extratrees/checks/device_tree_check.mojo
extratrees/checks/regression_score_check.mojo
extratrees/checks/device_forest_check.mojo
extratrees/checks/sampler_kernel_check.mojo
extratrees/checks/device_regression_check.mojo
extratrees/checks/partition_multiblock_check.mojo
extratrees/checks/rescue_check.mojo
extratrees/checks/device_batched_check.mojo
extratrees/checks/bestfirst_check.mojo
"

failed=0
cpu_names=""
gpu_names=""
for c in $checks; do
  if [ ! -f "$c" ]; then
    printf 'SKIP  %s (not present)\n' "$c"
    continue
  fi
  # A registered check has no main(): its file is the suite (`run_checks`) and
  # checks/native_tests/extratrees_<stem>.mojo is its entry in the one native
  # runner (lane fx-checks-orphans, 2026-11-18). It runs below, by name.
  name="extratrees_$(basename "$c" .mojo)"
  if [ -f "checks/native_tests/$name.mojo" ]; then
    if grep -q 'cpu=True' "checks/native_tests/$name.mojo"; then
      cpu_names="$cpu_names $name"
    else
      gpu_names="$gpu_names $name"
    fi
    continue
  fi
  if pixi run mojo run -j ${MOJOLEARN_COMPILE_JOBS:-1} ${MOJOLEARN_MOJO_DEFINES:-} -I . "$c" >/tmp/et_check.$$ 2>&1; then
    printf 'ok    %s\n' "$c"
  else
    printf 'FAIL  %s\n' "$c"
    tail -20 /tmp/et_check.$$
    failed=1
  fi
done
for column in cpu gpu; do
  if [ "$column" = cpu ]; then names="$cpu_names"; else names="$gpu_names"; fi
  [ -n "$names" ] || continue
  # $names is a word list of registered check names.
  if pixi run check-native-$column $names >/tmp/et_check.$$ 2>&1; then
    printf 'ok    native %s:%s\n' "$column" "$names"
  else
    printf 'FAIL  native %s\n' "$column"
    grep -E '^(CHECK|FAIL)' /tmp/et_check.$$ | grep -v 'failed=0' | tail -20
    failed=1
  fi
done
rm -f /tmp/et_check.$$

# (lane old-python-core r3, 2026-12-08: the Python-boundary reach check, extratrees/tools/wrapper_reach_check.py
# (DEVIATION 458, the old door bindings/_mojolearn_trees.mojo overwriting the regressor's max_features), is deleted
# with the old package; max_features is admitted in the core (core/schema/extra_trees.json et_max_features_hook)
# and checked by the core verify.)

if [ "$failed" -ne 0 ]; then
  echo "extratrees: SOME CHECKS FAILED"
  exit 1
fi
echo "extratrees: all lane checks pass"

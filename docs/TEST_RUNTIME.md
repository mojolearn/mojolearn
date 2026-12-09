# Bounded test iteration

Routine checks run one change's own checks on the CPU column, not the whole suite. Nothing here changes a product
route, a numerical contract or a stored reference.

```sh
# The C library's CPU column (build/capi/libmojolearn_core.*), which the adapter tests and the verify load.
bash tools/ops/capi_build.sh --target host

# One native check file of src/checks/native_tests/ (built alone and run; exit 0 when every test passed).
pixi run check-native-cpu <name>            # e.g. check-native-cpu admission_check
pixi run check-native-gpu <name>            # the same file on this machine's GPU column

# The shipped Python adapter's tests (python_capi/tests), on every core, over build/capi
# (MOJOLEARN_LIB_DIR names another library directory).
pixi run -e test test-python

# One column of the core verify over that library: every lane, fixture, digest and verdict is the core's.
pixi run -e test core-verify-column --target host OUT_DIR
```

Native correctness lives in Mojo (`src/checks/native_tests/`, each file a `TestSuite` with its `# native-check:
<columns>` line; `tools/ops/native_testsuite.sh` builds and runs them). Python tests cover the Python boundary only
(`python_capi/tests`). The verify's lanes are declared in `src/core/schema/verify_lanes.json` and
`src/core/schema/verify_lanes.d/`; docs/VERIFY.md says how to read its output.

A timeout or a failed compile is a failure, never reduced coverage reported as success. One fit per cell: a repeat
is informative only after a mismatch, to classify that cell.

The runner this page described before 2026-12-08 (`pixi run -e test test-algo`, `test-identity-changed`,
`tools/identity_break.py` over the old package's CPU bindings) is deleted with the old Python package; its text is
in git history.

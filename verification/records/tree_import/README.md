# Imported tree predictions

Run from the repository using the Python interpreter that has the installed Mojolearn package and NumPy.

```sh
python tools/ops/evidence.py run tree-import --device cpu --out /tmp/trees -- --build-commit "$WHEEL_SOURCE_SHA"
python tools/ops/interop_evidence.py compare verification/records/tree_import/latest/*.json
```

Each real upstream model has one numerical split. The fixed inputs include a missing value and the float32 values at and on either side of its threshold. The test compares raw margins with predictions saved after reloading the model in the upstream library. The fixture generator in `tests/tree_import_evidence/` writes model files and reference predictions together. Run it only to change the fixtures. The ordinary evidence run needs no upstream library.

Each completed invocation replaces one JSON file for its device column (and architecture for CPU), including setup failures. The output directory also holds the run's copy and log. Commit the updated JSON to retain it in Git history. The stamp's `commit` identifies the harness checkout. Supply the product's build SHA from wheel provenance for comparisons. The installed distribution version, wheel digest when available, and measured core digest identify the tested software. The comparison requires matching source, versions, fixtures and output bytes across the supplied columns.

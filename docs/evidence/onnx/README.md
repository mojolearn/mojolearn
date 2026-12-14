# ONNX in Mojolearn: what is proven, by which file

Mojolearn reads and writes ONNX in the core (Mojo, behind the C interface); every language reaches it through the
same entries. There are three paths, one protobuf reader (`src/core/onnx_proto.mojo`, `src/core/onnx_model_proto.mojo`)
and one protobuf writer (`src/core/onnx_proto_writer.mojo`):

| Path | Public entry | Core | What it gives |
|---|---|---|---|
| Neural import | `importers.onnx.read`, `import_model` | `src/autograd/import_reader.mojo`, `import_resolve.mojo`, `import_lower.mojo` | a `GraphIR`, then an `ImportedProgram` that runs the graph on Mojolearn's kernels |
| Classical import (ONNX-ML) | `load_model` and each class's `load` (`mojolearn_model_load`, `_load_as`) | `src/core/onnx_ml_import.mojo` | the matching estimator's own fitted state, running its own kernels |
| Export | `exporters.onnx.write` | `src/core/onnx_ml_export.mojo`, `src/autograd/onnx_sequential_export.mojo` | an `.onnx` file of a fitted estimator (ONNX-ML) or a `Sequential` (default-domain operators) |

## What each file proves

| Claim | File | How |
|---|---|---|
| The reader parses every graph field and refuses in the documented words | `src/checks/native_tests/onnx_reader.mojo`, fixtures `src/checks/native_tests/fixtures/onnx_reader.tar` | each model read through the core and compared, text for text, with what the replaced Python reader said (kept as an oracle: `tools/oracle/onnx_reader_oracle.py`, `onnx_resolve_oracle.py`) |
| Imported graphs compute what the graph says | `src/checks/native_tests/core_import_lower.mojo` (fixture `import_lower.tar`), `src/checks/native_tests/onnx_ops_5.mojo` | lowered programs against an eager reference and hand-written words |
| Imported graphs give the same bits on every column | verify lanes `identity.sequence-onnx-import*` (`src/core/schema/verify_lanes.d/G10.json`), `identity.cover2.onnx-read.import` (`cover2.json`) | the core verify: one digest per lane, compared across devices at the release |
| A classical ONNX-ML file loads as the estimator and predicts what the file says | `src/checks/native_tests/onnx_ml_roundtrip.mojo` cases 4, 9, 10, 11, 12, 13 | hand-written files whose answers are worked by hand in the check (tree sums with base values and every branch mode, a three-class softmax classifier, a Scaler, an Imputer, a OneHotEncoder, a LabelEncoder whose unseen label answers the file's `default_int64`, also after Mojolearn's own save and load, and a Scaler folded into a tree with a positive and a negative scale) |
| Export then load is bit-identical | `onnx_ml_roundtrip.mojo` cases 0, 1, 2, 3, 7, 8 | forest regressor and classifier, LinearRegression, LogisticRegression (two and three classes), StandardScaler; export, load, export again writes the same bytes |
| Inexact forms are refused in `identical` and loaded in `fast` | `onnx_ml_roundtrip.mojo` cases 6, 12 | a SUM leaf that is not a float32; a threshold in the subnormal band |
| A file written inside a run is read back inside the same run | verify lanes `identity.onnx-port.sequential-write-read`, `identity.onnx-ext.forest.write-load` (same as `identity.onnx-ext.forest.predict`) in `src/core/schema/verify_lanes.d/onnx_port.json` | write, read or load, run, digest; the forest's loaded predictions must equal the forest's own |
| Every language's write goes through the C boundary | `src/capi/tests/member_cases_onnx_port.json` | the conformance runners of all nine adapters |
| An externally exported model agrees with the runtime that exported it | `tests/api/test_onnx_external.py`, fixtures `tests/fixtures/onnx_external/` | skl2onnx exports run once by onnxruntime; the installed package's `load_model` against those answers (below) |
| The Python boundary of the reader | `python_capi/tests/test_stub_forms.py` (the Python forms test: `test_a_refusal_with_problems_is_unsupported_model_with_its_tuple`, `test_the_exception_text_rules_of_the_adapter`), `python_capi/tests/test_torch_program_module_admission.py` | the refusal's Python class and `problems`, a list output, PyTorch import order and hook-free admission; the reader's refusals themselves: `src/checks/native_tests/onnx_reader.mojo` |
| The paper's pretrained models | `tests/custom_models/` (record: `verification/EVIDENCE.md`, row `custom-models`) | the evidence test of section 6.2 |

## The externally exported models

`tools/fixtures/onnx_external/generate.py` fits tiny scikit-learn models with fixed seeds, exports them with skl2onnx
(opsets: default 17, `ai.onnx.ml` 3) and runs them with onnxruntime (CPU, one intra-op thread). It writes each model,
a JSON file of its inputs and onnxruntime's outputs (float32 values as their 32-bit patterns in hex, so the compare is
exact where it should be), and `PROVENANCE.json` (package versions, opsets, seed, command, sha256 of every file).
`tests/api/test_onnx_external.py` reads only those files, through the installed package; it imports neither onnx nor
onnxruntime.

The table states what the test ASSERTS; the fixtures and the outcome are the generator's and the test's run, whose
record is `tests/fixtures/onnx_external/PROVENANCE.json` and the run's log (nothing here claims a result before
that run).

| Model | `identical` | `fast` | Compared |
|---|---|---|---|
| `rf.onnx` (4 trees, depth 3, 3 classes) | loads as RandomForestClassifier | loads | labels exactly; probabilities to 1e-6 (the trees are summed in another order than onnxruntime's) |
| `rf.onnx`, a NaN feature | refused in words ("X contains NaN or infinity") | refused | a KNOWN DIFFERENCE (below): onnxruntime routes it by the file's missing-value tracks |
| `rf.onnx`, a subnormal feature | equal | equal | every threshold is a normal float32, so a flushed input takes the same branch |
| `rf.onnx`, a feature exactly on a float32 threshold | equal | equal | onnxruntime and Mojolearn test the file's float32 value; scikit-learn tests its float64 threshold and may differ |
| `zero_threshold.onnx` (a split at 0.0) | refused in words naming the subnormal band and `fast` | loads; equal on the CPU column | `identical` flushes a subnormal input to zero before the compare |
| `logreg.onnx` (multinomial, skl2onnx's default ZipMap) | loads as LogisticRegression | loads | labels exactly; probabilities to 1e-5 (Mojolearn's own float32 scores and softmax) |
| `label_encoder.onnx`, unseen labels | answers the file's `default_int64` | the same | exactly; scikit-learn refuses them, and a LabelEncoder fitted by Mojolearn still does |
| `rf_pipeline.onnx` (StandardScaler + forest in one graph: a Scaler feeding a TreeEnsembleClassifier) | loads as RandomForestClassifier, the Scaler folded exactly into the trees' tests | the same | labels exactly, probabilities to 1e-6, on its rows and on the fold's edge (the largest float32 passing tree 0's scaled root test and the next float32) |

The known difference. Mojolearn's forests have no missing-value arm: a NaN (or infinite) X is refused by the forest's
admission for every forest, imported or fitted here. onnxruntime routes a NaN by each node's
`nodes_missing_value_tracks_true`, and scikit-learn's own forests (1.4 and later) send it to a learned side. Removing
the difference needs a missing-value direction per node in the forest's layout (learned at fit, read from the ONNX
attribute at import) and one NaN test per node visit in the forest kernels on every column, chosen once per model so
a model without missing values pays nothing.

Generate the fixtures on Linux with Python 3.11. Set `WHEEL` to the absolute path of the candidate wheel for this host.

    python3.11 -m venv "$HOME/.venvs/onnx-ext"
    . "$HOME/.venvs/onnx-ext/bin/activate"
    python3 -m pip install "$WHEEL" pytest numpy==1.26.4 scikit-learn==1.5.2 skl2onnx==1.17.0 onnx==1.16.2 onnxruntime==1.19.2 protobuf==4.25.5
    python3 -I tools/fixtures/onnx_external/generate.py
    MOJOLEARN_REQUIRE_ONNX_FIXTURES=1 MOJOLEARN_LIB_NAME=mojolearn_core MOJOLEARN_EXPECT_ONNX_MODE=identical python3 -I -m pytest -q tests/api/test_onnx_external.py

For the fast column, install the candidate wheel on its matching GPU host, transfer the generated fixture directory
unchanged, and repeat the test in a fresh process with `MOJOLEARN_LIB_NAME` set to the wheel's fast GPU library
and `MOJOLEARN_EXPECT_ONNX_MODE=fast`. Both processes read the same exported bytes and reference answers.

The generator refuses other versions unless `--any-version` is given (then `PROVENANCE.json` records what ran), and it
refuses a fixture that does not show what it is for (a NaN, subnormal or threshold row that is not where the test
expects it, an unseen label onnxruntime does not map to the default).

## Operators

- Neural import: the 92 rows of `src/core/schema/imports/onnx_ops.json` (each with the subset of attributes and shapes
  it accepts; `importers.supported_ops()` answers the listed ones; page `docs-site/user_guide/import_formats.md`,
  generated by `tools/ops/gen_import_formats.py`). The default domain only, opset 13 or later.
- Classical import: the 10 rows of `src/core/schema/imports/onnx_ml_ops.json`, and the per-attribute table in the
  module docstring of `src/core/onnx_ml_import.mojo`:

  | ONNX-ML operator | Loads as |
  |---|---|
  | TreeEnsembleRegressor (v1, v3), TreeEnsemble (v5) | RandomForestRegressor (DecisionTreeRegressor for one tree; ExtraTreesRegressor when loaded as one) |
  | TreeEnsembleClassifier (v1, v3) | RandomForestClassifier (DecisionTreeClassifier for one tree; ExtraTreesClassifier when loaded as one) |
  | LinearRegressor | LinearRegression (Ridge when loaded as one) |
  | LinearClassifier | LogisticRegression |
  | Scaler | StandardScaler |
  | Normalizer | Normalizer |
  | Imputer | SimpleImputer |
  | OneHotEncoder | OneHotEncoder |
  | LabelEncoder (v1, v2) | LabelEncoder |

  Around the model node: Cast, Identity, Constant, ZipMap, a Normalizer L1 on the LinearClassifier’s probabilities, a Div
  of a tree classifier's scores by its tree count, and a Scaler feeding a tree ensemble (folded into its tests).
- Export: ir_version 8; opsets default 13 and `ai.onnx.ml` 3 for classical models, default 17 for a Sequential; files
  above protobuf's 2 GB limit are refused.

## What is refused, and why

| Refused | Where | Why |
|---|---|---|
| A graph with two ONNX-ML model nodes (a pipeline), other than a Scaler feeding a tree ensemble | classical import | one file is one estimator and Mojolearn has no pipeline estimator; a Scaler before a tree ensemble is folded exactly into the trees' float32 tests (each test on the scaled value is one float32 test on x, the scaled value being monotone in x), a Scaler before a linear model is not (its folded weights would round) |
| SVMClassifier, SVMRegressor, Binarizer, every other ONNX-ML operator | classical import | no mapping in this version |
| BRANCH_EQ, BRANCH_NEQ, BRANCH_MEMBER; aggregate MIN / MAX; a tree post_transform other than NONE | classical import | the forest tests `x <= t`, averages its trees and applies no link |
| LinearClassifier post_transform SOFTMAX_ZERO or PROBIT | classical import | LogisticRegression's link is the logistic or the softmax |
| The binary single-score tree form | classical import | onnxruntime's binary rule has no forest form |
| Normalizer MAX | classical import | ONNX divides by max(X), Normalizer(norm='max') by max(abs(X)) |
| A double input, a threshold in the float32 subnormal band, a leaf or weight that is not a float32 (file not written by Mojolearn) | classical import, `identical` only | `identical` computes in float32 and flushes subnormal inputs; it refuses what it cannot compute exactly and names `fast`, which loads it |
| A NaN or infinite input to an imported forest | prediction | the forest's admission refuses non-finite X (onnxruntime would route a NaN by the file's missing-value tracks) |
| `default_int64` outside int32 on a LabelEncoder | classical import | LabelEncoder's codes are int32 |
| Opset below 13, a non-default domain, float8 initializers | neural import | refused in words naming each item; the refusal says how to convert an older opset |
| An exported file above 2 GB | export | protobuf's message limit; external data is not written |

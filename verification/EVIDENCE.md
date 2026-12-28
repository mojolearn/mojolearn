# Evidence

- **Public verify**: what any user runs from the installed package (`python -m mojolearn verify` and every verify
  command and function). It is public, whole, and nothing on this page changes it.
- **The release's verification columns** (`tools/ops/release_targets.py`: `CPU_COLUMNS` and `VERIFY`): every verify
  test is run once per release on each column, against the same references, and one digest per test across all of
  them is admitted (`tools/ops/core_verify_admit.py`):
  - `cpu`: the CPU library on x86-64 Linux, on the release's CPU box. The references are recorded from this column.
  - `cpu-arm64-macos`: the macOS package's CPU library on Apple Arm macOS, on GitHub's free standard Apple silicon
    runner (`.github/workflows/cpu-column.yml`, the release step `cpu-runners`): the sealed package installed as a
    user installs it, checked against the same references and recording none. A test whose Arm digest differs is a
    failure that names the test and both digests.

  Both CPU columns read the three pretrained networks from the shipped package's own `models` directory (the core
  wheel's on x86-64 Linux, the installed macOS package's on Arm); a missing file fails the column.
  - `metal`, `cuda`, `hip`: one GPU of each vendor (Apple, NVIDIA, AMD).

  Each column's evidence document is written to `docs/tests/latest/release/core-verify/<column>.json.gz` by the
  release's record step, only the latest, and a column whose library did not change since a green run of the same
  version is carried by its key, not run again. Tests that exist for the GPU only are `NOT_ON_COLUMN` on both CPU
  columns.
- **The release checks**: four things that need files kept outside the repository or a long run, and one that needs a
  GPU library and the CPU library side by side, are ordinary Mojo checks (`tests/native/`) that only the release tier
  runs. Each is marked `# native-check: cpu gpu release`, the last `# native-check: gpu release` (`tools/ops/native_checks_report.py` RELEASE_WORD): `tools/cpu_central.sh check
  <sha> release` runs them on the CPU column and the device jobs at the release run them on each GPU column; the
  affected and main tiers leave them out and name them. Their verdicts are rows of `docs/tests/latest/` like every
  native check, and the release gate (`tools/ops/verdict_table.py gate`) requires them passed: on the CPU column, and
  with `--devices` (the publish gate) on a device table of the frozen commit for each GPU column, which each GPU gate
  writes in its own job. Each reaches the product
  through the library's C functions (`mojo_api`). A required file that is absent makes the check fail, never skip.
- **Multi-GPU**: on one GPU, every release, the verify's multi-driver check (each multi-device driver with two ranks
  on one GPU gives the one-device bits, `src/core/verify_run.mojo`); two vendors' GPUs training one model at once is a
  one-time test, run on request, its record committed as `docs/verification/cross-vendor-training.json`
  (`docs/verification/CROSS_VENDOR_ONCE.md`).

| Check | What it asserts | What it needs |
|---|---|---|
| `release_tree_import_check` | Real XGBoost, LightGBM and CatBoost model files, imported with `ImportedTreeModel(model_file=...)`, predict raw margins within rtol 1e-5 and atol 1e-6 of the margins their own libraries predicted | The fixtures `tests/native/fixtures/tree_import_upstream/` (written by the real libraries; provenance in its `generate.py`) |
| `release_byte_lm_check` | 128 AdamW steps of the byte language model on the pinned corpus: per step the SHA-256 of the parameters, moments, gradient, loss and held-out logits; the step-64 and step-128 binary checkpoints; a restore from the step-64 file continues to the same digests; every digest equals the CPU column's recorded reference | The corpus `src/training/corpus/tinyshakespeare/`; the reference `tests/native/fixtures/release_references/byte_lm.tsv` |
| `release_pretrained_check` | One small real pretrained network, MNIST-12 of the paper's Appendix C.4 (the ONNX model zoo's file, 26 KB), imported from its prepared ONNX file and run on a fixed input, gives the CPU column's recorded output digest, and is saved and run by `verification.model` against its own sidecar (MATCH) | The prepared file (pinned in `tests/custom_models/cases.json`, prepared by `tests/custom_models/export_pretrained.py`, never committed) in `MOJOLEARN_PRETRAINED_DIR`, pulled at the release from the dataset store (`tools/dataset_store.sh pull models/custom_models/<file>`); the reference `tests/native/fixtures/release_references/pretrained.tsv` |
| `release_hf_tokenizers_check` | One public Hugging Face tokenizer.json file (GPT-2's, 1.4 MB) read by `Tokenizer.from_pretrained` gives exactly the ids Hugging Face's own library gives (tokenizers 0.22.2) for each of its texts, and decode gives Hugging Face's text back, on every column: correctness against an outside answer | The tokenizer.json file and Hugging Face's answers (expected.json; all pinned in `tests/custom_models/hf_tokenizers.json`, never committed) in `MOJOLEARN_PRETRAINED_DIR`, pulled at the release from the dataset store (`tools/dataset_store.sh pull models/custom_models/hf_tokenizers/<file>`) |
| `release_cross_check` | `verification.cross_check` on a GPU library runs two verify tests there and on the CPU library beside it: each row's GPU digest is the one `verification.lanes` gives, equals the CPU library's and is said MATCH; a file that is no library is refused | A GPU library and the CPU library in one directory (the GPU columns only) |

A recorded reference (`tests/native/release_common.mojo`) is written by its check on the CPU column with
`MOJOLEARN_RELEASE_RECORD=1` (on the CPU box: `tools/cpu_central.sh check <sha> native --filter <check>
--record-references`; the recording run ends red and its file comes home in the job's results, as
`tests/native/fixtures/release_references/README.md` says) and committed; every other column must give the same digests. It is a same-bits
reference from Mojolearn's own run, not correctness evidence (the file and every comparison say so); the outside
answers are the tree libraries' margins. A public verify entry is
never moved here without Andrew's explicit word naming it.

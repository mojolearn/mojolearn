# Evidence

- **Public verify**: what any user runs from the installed package (`python -m mojolearn verify` and every verify
  command and function). It is public, whole, and nothing on this page changes it.
- **The release checks**: five things that need special hardware, model files kept outside the repository, or a long
  run are ordinary Mojo checks (`tests/native/`) that only the release tier runs. Each is marked
  `# native-check: cpu gpu release` (`tools/ops/native_checks_report.py` RELEASE_WORD): `tools/cpu_central.sh check
  <sha> release` runs them on the CPU column and the device jobs at the release run them on each GPU column; the
  affected and main tiers leave them out and name them. Their verdicts are rows of `docs/tests/latest/` like every
  native check, and the release gate (`tools/ops/verdict_table.py gate`) requires them passed: on the CPU column, and
  with `--devices` (the publish gate) on a device table of the frozen commit for each GPU column, each check asserted
  on at least one of them (a `NOT ASSERTED` pass is never the whole proof). Each reaches the product
  through the library's C functions (`mojo_api`). A required file that is absent makes the check fail, never skip.

| Check | What it asserts | What it needs |
|---|---|---|
| `release_multi_gpu_check` | Composed models trained on N devices give the bits of one device; a checkpoint saved on N restores on 1 and on 1 restores on N; two workers in separate OS processes joined to a Coordinator give the bits of one process; `step_all_reduce` on device-resident parameters equals the host step; the DistributedProgram and PartitionedProgram profiles. Every verdict is the core's (`src/core/multi_gpu_evidence.mojo`, through the internal C function `mojolearn_verify_multi_gpu`) | One machine with two GPUs at the release; on fewer the check runs at one device and prints `NOT ASSERTED on this build` for the two-GPU part; on the CPU column the GPU-only cases (device-resident parameters) are not asserted either, named on the same kind of line |
| `release_tree_import_check` | Real XGBoost, LightGBM and CatBoost model files, imported with `ImportedTreeModel(model_file=...)`, predict raw margins within rtol 1e-5 and atol 1e-6 of the margins their own libraries predicted | The fixtures `tests/native/fixtures/tree_import_upstream/` (written by the real libraries; provenance in its `generate.py`) |
| `release_byte_lm_check` | 128 AdamW steps of the byte language model on the pinned corpus: per step the SHA-256 of the parameters, moments, gradient, loss and held-out logits; the step-64 and step-128 binary checkpoints; a restore from the step-64 file continues to the same digests; every digest equals the CPU column's recorded reference | The corpus `src/training/corpus/tinyshakespeare/`; the reference `tests/native/fixtures/release_references/byte_lm.tsv` |
| `release_pretrained_check` | The six pretrained networks of the paper's Appendix C.4 (MNIST-12, MobileNet V3 Small, ResNet-18, ResNet-50, SmolLM2-135M, SqueezeNet 1.1), imported from their prepared ONNX files and run on fixed inputs, give the CPU column's recorded output digests; ResNet-18 is also saved and run by `verify_model` against its own sidecar (MATCH) | The prepared files (pinned in `tests/custom_models/cases.json`, prepared by `tests/custom_models/export_pretrained.py`, never committed) in `MOJOLEARN_PRETRAINED_DIR`, pulled at the release from the dataset store (`tools/dataset_store.sh pull models/custom_models/<file>`); the reference `tests/native/fixtures/release_references/pretrained.tsv` |
| `release_hf_tokenizers_check` | Thirteen public Hugging Face tokenizer.json files (GPT-2, RoBERTa, Pythia, Mamba, OLMo, Phi-2, Falcon-RW, SmolLM, SmolLM2, StarCoder2, Qwen2.5, Qwen3, Llama 3.2) read by `Tokenizer.from_pretrained` give exactly the ids Hugging Face's own library gives (tokenizers 0.22.2) for 31 texts each, and decode gives Hugging Face's text back, on every column: correctness against an outside answer | The tokenizer.json files and Hugging Face's answers (expected.json; all pinned in `tests/custom_models/hf_tokenizers.json`, never committed) in `MOJOLEARN_PRETRAINED_DIR`, pulled at the release from the dataset store (`tools/dataset_store.sh pull models/custom_models/hf_tokenizers/<file>`) |

A recorded reference (`tests/native/release_common.mojo`) is written by its check on the CPU column with
`MOJOLEARN_RELEASE_RECORD=1` (on the CPU box: `tools/cpu_central.sh check <sha> native --filter <check>
--record-references`; the recording run ends red and its file comes home in the job's results, as
`tests/native/fixtures/release_references/README.md` says) and committed; every other column must give the same digests. It is a same-bits
reference from Mojolearn's own run, not correctness evidence (the file and every comparison say so); the outside
answers are the tree libraries' margins. A public verify entry is
never moved here without Andrew's explicit word naming it.

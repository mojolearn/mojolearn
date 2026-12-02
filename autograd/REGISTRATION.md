# neural: the shared-file edits the integrator makes

## Coverage round (2026-12-01)

Lane cov-neural (sub-lanes covn-act, covn-spatial, covn-seq, covn-vsplitd, covn-digest) changed only neural-family
files. Everything below is an edit to a shared file, or a generated file to regenerate.

1. `tools/identity_lanes/coverage_sabotage.tsv`: append every non-comment row of, in this order,
   `autograd/checks/sabotage/cov_neural_act.tsv` (80), `cov_neural_spatial.tsv` (68), `cov_neural_seq.tsv` (58) and
   `cov_neural_state.tsv` (2): 208 rows in the tsv's six columns. Every patch they name passes `git apply --check` at
   the lane head. The two `cov_neural_state.tsv` rows reuse the existing p090n rmsprop rate patches.
2. `tools/identity_break.py` `LANE_REVISIONS`: nothing. The three new lanes (`sequence-composed-state`,
   `sequence-composed-cov-act`, `sequence-composed-pads2d-grad`) have no reference: RECORD OWED at the release. No
   existing lane's fixture changed.
3. Generated, run in this order: `python3 tools/release_families.py derive --write` then `check` (the new
   `bindings/lane_tests/neural.json` and `tokenizer.json`); `python3 tools/verification_endpoints.py --write` (its
   mapping step passes at this head; `--check` still names other families' endpoints, not neural ones, once row 1 is
   in); `python3 tools/coverage_sabotage.py apply-check` and `batch-plan` (the GPU plan
   `tools/identity_lanes/coverage_sabotage_gpu_plan.json`); `python3 tools/endpoint_arm_reach.py --check`;
   `python3 tools/docs_facts.py --write`.
4. Decisions for the orchestrator from batch D (`~/mojolearn-evidence/briefs-20261201/cov/covn/vsplitd-RESULT.md`):
   R2 (`lowbit.py` linalg door at first call), R3 (`models/safetensors.py` checkpoint linalg context at first call),
   R4 (the int15 head's linalg images: a Mojo door once-hook), R5 (the sequence score's metrics context: a door
   once-hook). R1 is done (`python/mojolearn/training.py`).
5. Digests (sub-lane covn-digest, `~/mojolearn-evidence/briefs-20261201/cov/covn/digest-RESULT.md`): add its
   `LANE_REVISIONS` text (id `covn-digest-20261201-1`, bits change on the generic params / attrs / pickle / digest
   lanes of `sequence` and `other` and on CNNClassifier's digest); regenerate `docs/api/DIGEST_FIELDS.md`
   (`tools/gen_digest_fields.py`); append its two owed fault-arm rows (byte LM digest words, nested-layer
   architecture words). `bindings/fitted_digest_door.mojo` changed (a nested layer hashes its architecture words):
   lane cov-audit-all owns the digest mechanism, so merge the two in that order and read both.

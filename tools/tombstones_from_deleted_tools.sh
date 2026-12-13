# shellcheck shell=bash
# tools/tombstones_from_deleted_tools.sh -- NEVER RUN: comments only. The inline tombstone markers that lived in tools
# deleted with the old Python package (lane old-python-tools, 2026-12-08: a tool that ran the old package is switched
# to the C library's adapter or deleted). Inline tombstones are a permanent record (AGENTS.md "Deleting an
# experiment"), so each marker is kept here verbatim, under the path it lived in; the deleted file itself is
# recoverable at 78147d0095.
exit 0

# ---- from tools/hostpr_both.sh (line 13)
# TOMBSTONE: tools/byte_lm_host_step_check.py (the composed host step's rows-vs-oracle check) deleted 2026-11-09 by lane x7b-step-ops-host-arm: the host step is the trainer's program; docs/TOMBSTONES.md "BYTE_LM_HOST_COMPOSED_STEP".
# Restored 2026-11-13 (lane restore-byte-lm-host-step): the composed host step is the default CPU step again.

# ---- from tools/identical_wave_cnn_sgd_gate.py (line 98)
# TOMBSTONE: the cnn-primitives suite (xent through _softmax_xent, x_cnn_epoch_rows permutations,
# x_cnn_adam_hyper_d) and the x_cnn_idn2_flags fold/epoch arm check deleted 2026-11-09 by
# lane/x8b-cnn-resident-predict: those entries went with the CNNClassifier hand epoch
# (lane/x8-cnn-on-executor); CNNClassifier trains and predicts on the program executor of the
# x_sequence binding, which no x_cnn switch reaches. Code recoverable at 7c9d9d5575.

# ---- from tools/training_validation_serial.sh (line 69)
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net): the SmallMLPTrainer
# surface test and the continuous / head / resume / compare captures (tools/small_mlp_training_capture.py) left with it.

# ---- from tools/neural_experiments.py (lines 50-60)
# TOMBSTONE: MOJOLEARN_TRANSFORMER_SESSION_FRESH_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_SESSION_FRESH_OFF.patch; record in docs/TOMBSTONES.md.

# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.

# TOMBSTONE: MOJOLEARN_BYTE_LM_LAYER_SYNC_OFF (old path LOSER, A/B nvc-ab-20261124T115722Z-d8f8b2 NVIDIA L40S lm-forward 1.17) deleted 2026-11-24 by lane/ab-outcome-3; its arm here (an environment read the code no longer had) went with it; code recoverable at dce0be4f4f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_BYTE_LM_LAYER_SYNC_OFF.ab-outcome-3.patch; record in docs/TOMBSTONES.md.

# TOMBSTONE: MOJOLEARN_MAMBA3_RETAIN_STAGES_OFF (old path, A/B nvc-ab-20261124T095727Z-92fd9f NVIDIA L40S 1.00..1.04) deleted 2026-11-24 by lane/ab-outcome-2; its arm here (an environment read the code no longer had) went with it; code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_MAMBA3_RETAIN_STAGES_OFF.ab-outcome-2.patch; record in docs/TOMBSTONES.md.

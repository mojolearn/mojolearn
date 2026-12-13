# experiments/tombstones/tools_release_markers.py -- NEVER RUN: comments only.
# The inline tombstone markers of the old release graph's tools (tools/release.py's Release class and every
# tools/release_*.py but release_capi.py, release_core_columns.py and release_evidence_set.py, with the workflows,
# scripts and tests only that graph used), deleted by lane leftovers-tools (2026-12-09): it built, packed and smoked
# the old Python package, deleted with bindings/. Inline tombstones are a permanent record (AGENTS.md "Deleting an
# experiment"), so every marker block (the TOMBSTONE line and the comment lines continuing it, as
# tools/tests/test_tombstones_preserved.py reads them) is kept here verbatim, under the path it lived in.
# Code recoverable at 6911e48025 (git show 6911e48025:<path>).

# ---- from .github/workflows/release-linux-build.yml
          # TOMBSTONE (workflow): torch.ops.mojolearn.train removed 2026-11-30; build.sh no longer fetches a Torch wheel,
          # so the build_logs/adapters/torch-build pruning went with it (docs/TOMBSTONES.md).

# ---- from tools/release_compile_subunit_evidence.py
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1: the Torch
# registration's coverage ID (torch-registration), file, invocation and pinned-wheel check (_check_torch) went with
# it; code recoverable at 1c4c1c3b4b. Restore: git apply experiments/removed/torch_ops_mojolearn_train.patch.
# TOMBSTONE: mojolearn_train (removed API: the MAX operations) deleted 2026-11-30 by lane torch-op-retire-1: the
# adapters compile sub-units (ADAPTER_COVERAGE, ADAPTER_FILES, the adapter manifest checks, the leg's and the Apple
# pack's adapters units) went with them; code recoverable at 7cdd03cf00.
# Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).

# ---- from tools/release_github_build.py
    # TOMBSTONE (lane nlme-light-1, 2026-11-29): the orchestrator's planning rows 40 (identical) and 24 (host) for the
    # whole nlme groups (build 0.9.1.dev0+9cc6e0bdb3b1: the identical compile stopped by the memory guard at 13.6 GiB,
    # the host compile on one of three legs) are removed with the reason for them: each group is now four units
    # (bindings/merged_groups.json; nlme/unit_abi.mojo), each a subset of the group it left, the GPU groups without the
    # host column. No unit has a recorded peak, so each plans at its tier's largest row (unit_peak_gib) and gets a

# ---- from tools/release_installed_evidence.py
    # TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by b5f27e18a6; code recoverable at b5f27e18a6^.
    # Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch

# ---- from tools/release_linux_cuda_groups.py
# TOMBSTONE: mojolearn_train (removed API: the MAX operations) deleted 2026-11-30 by lane torch-op-retire-1: the
# retained CUDA adapter group (adapter_group) went with them; code recoverable at 7cdd03cf00.
# Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).

# ---- from tools/release_linux_group_composition.py
# TOMBSTONE: mojolearn_train (removed API: the MAX operations) deleted 2026-11-30 by lane torch-op-retire-1: the
# framework adapters' retained group (adapter_group, adapter_commands) went with them; a stage that still holds
# _adapters/ is refused. Code recoverable at 7cdd03cf00.
# Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).

# ---- from tools/release_macos_assembly.py
# TOMBSTONE: mojolearn_train (removed API: the MAX operations) deleted 2026-11-30 by lane torch-op-retire-1: the
# framework adapters' Mac assembly (adapter_role_inputs, native_source_refresh, compose_adapters, adapter_copy,
# the compose-adapters command and --adapters / --adapters-proof) went with them; code recoverable at 7cdd03cf00.
# Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).

# ---- from tools/release_plan.py
# TOMBSTONE: lane_facts (the per-lane facts of an identity_columns.py changed-lanes summary) deleted 2026-11-28 by lane
# release-family-1: tools/release.py plan_lane_facts takes each lane's facts from the family plan
# (tools/release_families.py); the per-lane selector decides no release lane any more (AGENTS.md part 4).

# ---- from tools/release_requirement_dependencies.py
    # TOMBSTONE: mojolearn_train (removed API: the MAX operations) deleted 2026-11-30 by lane torch-op-retire-1: the
    # framework adapters' compile sub-unit (adapters/native, adapters/max_ops, packaging/adapters: snapshot
    # "adapters" and the compile-<vendor>/adapters/<arch> rows) went with it; code recoverable at 7cdd03cf00.
    # Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).

# ---- from tools/release_requirement_receipts.py
# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by b5f27e18a6; code recoverable at b5f27e18a6^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch

# ---- from tools/retained_release_composition.py
# TOMBSTONE: mojolearn_train (removed API: the MAX operations) deleted 2026-11-30 by lane torch-op-retire-1: the
# framework adapters' composition inputs (adapter_inputs, adapter_builders, the native adapter refresh and the
# shipped _adapters/ bytes) went with them; a retained set that still holds _adapters/ is refused. Code recoverable
# at 7cdd03cf00. Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Test selected public native-runtime operations from actual installed wheels.

Test/packaging controller only: never compiles, patches a loader, or changes a
wheel's source witness. Linux assembly delegates to qualification_wheels.py;
prebuilt Mac/Linux wheels can use the same fresh-install checks. This produces
partial installed-test evidence, never a release or native source-reuse proof.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import sys
import threading
import time
import types
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_TESTS = {
    "test_classical_exceptions_native_owner.py": "Fitted-state exception compatibility through native estimator entries and connected reduction/restoration bridges, with caller-owned pickle",
    "test_not_fitted_native_lifetime.py": "Public NotFittedError reduction payload, caller-owned pickle compatibility and native singleton ownership",
    "test_cache_supports_native.py": "Public DeviceCache.supports native binding metadata, Unicode prefix names, CPU refusal compatibility and callback admission",
    "test_cache_lifecycle_native.py": "Public DeviceCache.live from the store resolved at construction, foreign-object refusal and context entry",
    "test_cache_upload_native.py": "Public DeviceCache.id_of real uploads, native scalar key metadata, retained owners, refusals and concurrent publication",
    "test_cache_release_native.py": "Public DeviceCache constructor/reinitialization, release, close and context exit, and resident scope enter/exit, with first-failure error order and owners released after every free",
    "test_resident_lifecycle_native.py": "model_selection resident constructor/reinitialization, take, release, close and context exit for NumPy, pandas and Arrow-backed pandas owners (the first-failure error order is checked natively: checks/native_tests/arena_state_suite.mojo)",
    "test_archive_unicode_native.py": "Public archive strict Unicode errors, loaded state, partial save bytes and connected codec identity refusals",
    "test_classical_archive_reader_native.py": "Public linear archive loading, compressed state, native helper identities, file errors and input/output ownership",
    "test_host_density_save_native.py": "Public host KDE and IsolationForest save bytes, native configuration, partial state, loaded state and callback refusals",
    "test_host_density_hash_native.py": "Public host KDE and IsolationForest model digests, native field ordering, stored buffer bytes, ownership and hook refusals",
    "test_classical_archive_writer_native.py": "Public linear/scaler archive bytes, file errors, output ownership and native callback refusals",
    "test_standard_scaler_native_lifecycle.py": "Public StandardScaler lifecycle, checkpoints, consumed state and native refusals",
    "test_minmax_scaler_native_lifecycle.py": "Public MinMaxScaler lifecycle, checkpoints, consumed state and native refusals",
    "test_sequential_native_buffers.py": "Public Sequential fit/predict preparation and consumed owned buffers",
    "test_iforest_depth_native.py": "Public HostIsolationForest.fit native depth-state promotion, arithmetic, warning phases and consumed state",
    "test_cache_get_native.py": "Public DeviceCache.get native key admission and callback refusals on one real upload",
    "test_device_cache_native_state.py": "DeviceCache and resident() on their native state: slots, construction refusals, scope lifecycle and x_prep store upload/hit/release/close",
    "test_cache_stats_native.py": "Public DeviceCache length and resident.stats on the native state, thread-local semantics and hook refusals",
    "test_optimizer_native_scalar_constructors.py": "Native scalar preparation across public optimizer constructors, updates, checkpoints and device controls",
    "test_late_numpy_native_metadata.py": "Public cold/late NumPy metadata connection, builtin identity preservation and pre-hook factory/key refusals",
    "test_optimizer_native_config_order.py": "Native public optimizer get/set parameter order independent of mutable sorting",
    "test_optimizer_native_container_admission.py": "Native optimizer and training container admission with replaced builtin names",
    "test_training_cross_entropy_public_native.py": "Public cross entropy preparation, options, native scalar configuration and consumed host/device outputs",
    "test_training_device_native_allocator.py": "Native training device owner allocation independent of mutable object constructors",
    "test_host_density_constructors_native.py": "Public host KDE and IsolationForest constructor options, inherited modes and safe reinitialization",
    "test_device_rows_materialize_native.py": "Public DeviceRows materialization, typed resident snapshots, cache aliases, conversion failures and native hook refusals",
    "test_native_owner_builtin_identity.py": "Public DeviceRows reinitialization preserves native retained-owner builtin identities",
    "test_training_embedding_public_native.py": "Public embedding forward/backward preparation, index conversion, vocabulary options and owned outputs",
    "test_optimizer_native_array_ownership.py": "Native output Array storage, retained checkpoint ownership and device downloads",
    "test_device_rows_metadata_native.py": "DeviceRows constructor and length metadata ownership and native hook refusals",
    "test_host_kde_fit_native.py": "Explicit CPU HostKernelDensity fit preparation, stored state, aliases and native refusals",
    "test_host_iforest_fit_native.py": "Explicit CPU HostIsolationForest fit preparation, seeded training, state publication and native refusals",
    "test_trees_boundary.py": "Native numeric scalar and 0-D preparation through HostIsolationForest.fit (moved from test_native_scalar_decode_public.py, vdv-pytest-b); cache.get and other NumPy numeric call sites remain separate work",
    "test_neighbors_boundary.py": "Native scalar conversion of KernelDensity metadata through the public save (moved from test_native_scalar_decode_public.py, vdv-pytest-b)",
    "test_optimizer_native_step_errors.py": "Public optimizer step exception categories, unchanged refused state and native entry admission",
    "test_training_rms_public_native.py": "Public RMS forward/backward preparation, scalar options, consumed results and native refusals",
    "test_training_scalar_buffer_native.py": "Public RMS, embedding and cross-entropy primitive NumPy scalar/size-one array decoding, consumed outputs, warnings and native refusals",
    "test_training_linear_public_native.py": "Public linear forward/backward input preparation, output ownership and native failure paths",
    "test_maxabs_scaler_native_transport.py": "MaxAbsScaler scratch, mapped outputs, resident transport and operation-owned slot cleanup",
    "test_robust_scaler_native_lifecycle.py": "RobustScaler lifecycle, options, inputs, state and native boundary refusals",
    "test_scaler_complex_warning_native.py": "Native scaler warning categories, filter actions and Python hook refusals",
    "test_scaler_rows_snapshot_native.py": "RobustScaler and MaxAbsScaler retained typed DeviceRows snapshots",
    "test_robust_scaler_native_transport.py": "RobustScaler scratch, mapped outputs, resident transport and operation-owned slots",
    "test_training_device_native_rollback.py": "Training device allocation and optimizer parameter copy rollback with real native failures",
    "test_training_device_native_finalizer.py": "Automatic training device owner cleanup, views, rollback guards and shutdown",
    "test_sequential_native_execution.py": "Sequential.fit/predict/score and consumed training state",
    "test_sequential_native_checkpoint.py": "Sequential checkpoint state and continuation",
    "test_sequential_native_admission.py": "Public Sequential argument admission before Python hooks",
    "test_generator_draw_native.py": "Generator public draws and stream/error semantics",
    "test_generation_native.py": "CausalLM generation/stream/stopping/resume and consumed outputs",
    "test_native_owner_qualification.py": "Bare SGD/Adam/AdamW state replacement, checkpoint/resume, IO refusal and resident transfer cleanup",
    "test_sequence_shutdown_native.py": "Public SequenceDeviceTensor finalization, interpreter shutdown, release retry and callback refusal",
    "test_host_inference_native.py": "Explicit CPU HostElasticNet/HostLasso/HostKMeans public prediction, validation and attributes",
    "test_host_kernel_inference_native.py": "Explicit CPU HostKernelRidge/HostNystroem/HostRBFSampler public dense/sparse prediction and transform",
    "test_host_projection_native.py": "Explicit CPU HostPCA/HostTruncatedSVD public projection, inverse projection and whitening",
    "test_host_logistic_native.py": "Explicit CPU HostLogisticRegression public decisions, predictions and probabilities",
    "test_host_svr_native.py": "Explicit CPU HostSVR public predictions and computed coefficients",
    "test_host_svc_native.py": "Explicit CPU HostSVC public margins, predictions, probabilities and computed coefficients",
    "test_host_kde_native.py": "Explicit CPU HostKernelDensity public sample scores, total score and native state admission",
    "test_host_iforest_native.py": "Explicit CPU HostIsolationForest public scores, labels and saved control/state readback",
    # Release runtime-<vendor> coverage (tools/release_runtime_coverage.json):
    # native local workers and built-in estimator combinations.
    "test_native_process_pool.py": "Native local worker pool wire, process observations and callback-free pool operations",
    "test_native_parallel_cv_wire.py": "Native parallel CV constructor wire and authenticated worker inventory contracts",
    "test_native_meta_public_boundary.py": "Public meta-estimator calls and native lifecycle behavior",
    "test_meta_native.py": "Meta-estimators on the public path, refusing non-mojolearn members by name",
    "test_native_cv_lda.py": "LDA constructor, parameter metadata and native cross-validation entries",
    "test_native_cv_gbdt_nb.py": "Boosting and naive Bayes native CV, search and permutation paths",
    "test_native_search_dispatch.py": "Public search construction, configuration, sampling and callback refusal",
    "test_native_cv_scorers.py": "Native scorer ABI, option semantics and whole public CV audit coverage",
    "test_native_cv_outputs.py": "Public native CV label placement and canonical descriptor compatibility",
}
# Candidate array tests call _OPT_NATIVE directly. Keep them outside this public
# registry until tests actually exercise the public __array__ protocol.
TEST_DEPENDENCIES = {
    "test_classical_exceptions_native_owner.py": ("scikit-learn",),
    "test_cache_release_native.py": ("pyarrow",),
    "test_resident_lifecycle_native.py": ("pandas", "pyarrow"),
    "test_host_kde_fit_native.py": ("pandas", "scipy", "torch"),
    "test_host_iforest_fit_native.py": ("pandas", "scipy", "torch"),
    "test_host_inference_native.py": ("pandas",),
    "test_host_kernel_inference_native.py": ("pandas", "scipy"),
    "test_host_projection_native.py": ("pandas", "scipy"),
    "test_host_logistic_native.py": ("pandas",),
    "test_host_svr_native.py": ("pandas", "scipy"),
    "test_host_svc_native.py": ("pandas", "scipy"),
    "test_host_kde_native.py": ("pandas", "scipy", "torch"),
    "test_host_iforest_native.py": ("pandas", "scipy", "torch"),
    "test_native_cv_lda.py": ("pandas",),
}
CPU_RESIDENT_SKIP = "the CPU binding has no resident tensor pool"
#: The skip reason of the x_prep word-store tests (`_real()` of
#: bindings/mojolearn/tests/test_device_cache_native_state.py).
CPU_WORD_STORE_SKIP = "real word-store slots require a GPU package; explicitly excluded from CPU selection"
#: Whole files whose every case needs the x_prep word store (arena unit E,
#: 2026-11-21): on CPU each case must skip with exactly this reason.
CPU_FILE_NOT_APPLICABLE = {
    "test_cache_get_native.py": CPU_WORD_STORE_SKIP,
    "test_cache_upload_native.py": CPU_WORD_STORE_SKIP,
}
CPU_NOT_APPLICABLE = {
    "test_cache_release_native.py": {name: CPU_WORD_STORE_SKIP for name in (
        "test_empty_lifecycle_calls_are_native",
        "test_release_preserves_the_key_contract",
        *(f"test_real_slots_are_freed_by_one_native_call[{op}]" for op in ("close", "exit", "reinit", "release")),
        "test_repeated_close_and_close_after_release",
        "test_context_exit_on_error_frees_and_propagates",
        *(f"test_error_order_first_failure_all_slots_attempted_failed_retained[{op}]" for op in ("close", "exit", "reinit")),
        "test_failed_release_retains_the_entry",
        "test_resident_scope_exit_frees_scope_caches[x_prep]",
    )},
    "test_cache_lifecycle_native.py": {name: CPU_WORD_STORE_SKIP for name in (
        "test_cache_context_entry_preserves_identity[normal]",
        "test_cache_context_entry_preserves_identity[subclass]",
        *(f"test_cache_live_matches_real_store_count_after_consumed_allocations[{slots}]" for slots in (0, 1, 2)),
        "test_cache_live_uses_captured_native_entry_and_ignores_mutable_int",
    )},
    "test_cache_stats_native.py": {name: CPU_WORD_STORE_SKIP for name in (
        *(f"test_cache_length_is_the_native_entry_count[{kind}]" for kind in ("empty", "populated", "subclass", "getattribute")),
        *(f"test_cache_statistics_use_retained_native_builtin_identities[{builtin}]"
          for builtin in ("list", "tuple", "dict", "int", "float", "bytes")),
    )},
    "test_device_cache_native_state.py": {name: CPU_WORD_STORE_SKIP for name in (
        "test_id_of_uploads_once_and_counts_hits_natively",
        "test_counters_are_read_only_and_the_dictionary_state_is_gone",
        "test_release_frees_one_entry_and_drops_its_source_last",
        "test_same_address_with_another_length_is_another_entry",
        "test_empty_buffer_and_wrong_itemsize_refuse_before_any_upload",
        "test_reinitialization_and_garbage_collection_free_the_device_copies",
        "test_context_manager_closes_the_cache",
        "test_a_python_store_callback_is_never_called",
        "test_supports_is_unchanged",
    )},

    "test_training_scalar_buffer_native.py": {
        "test_device_loss_scalar_conversion_and_failure_remain_native[label_smoothing-g-0.125-swapped]": "resident cross-entropy scalar options require the GPU training pool",
        "test_device_loss_scalar_conversion_and_failure_remain_native[ignore_index-c8-(-100+1j)-scalar]": "resident cross-entropy scalar options require the GPU training pool",
        "test_device_loss_scalar_conversion_and_failure_remain_native[num_items-g-3.75-swapped]": "resident cross-entropy scalar options require the GPU training pool",
        "test_device_loss_scalar_conversion_and_failure_remain_native[num_items-g-nan-scalar]": "resident cross-entropy scalar options require the GPU training pool",
    },
    "test_optimizer_native_scalar_constructors.py": {
        "test_device_scalar_controls_use_retained_native_integer[reshape]": "device scalar controls require a GPU training pool",
        "test_device_scalar_controls_use_retained_native_integer[param_device]": "device scalar controls require a GPU training pool",
    },
    'test_training_cross_entropy_public_native.py': {'test_public_cross_entropy_device_failure_rollback_has_no_python_finalizer': 'training device pool requires GPU', 'test_public_cross_entropy_device_outputs_are_native_and_consumed[mean-False-0.0]': 'training device pool requires GPU', 'test_public_cross_entropy_device_outputs_are_native_and_consumed[mean-True-0.0]': 'training device pool requires GPU', 'test_public_cross_entropy_device_outputs_are_native_and_consumed[none-False-0.2]': 'training device pool requires GPU', 'test_public_cross_entropy_device_outputs_are_native_and_consumed[sum-True-0.2]': 'training device pool requires GPU', 'test_public_cross_entropy_device_preserves_refusal_categories[logits-rank]': 'training device pool requires GPU', 'test_public_cross_entropy_device_preserves_refusal_categories[none-backward]': 'training device pool requires GPU', 'test_public_cross_entropy_device_preserves_refusal_categories[targets-float]': 'training device pool requires GPU', 'test_public_cross_entropy_device_preserves_refusal_categories[targets-rank]': 'training device pool requires GPU'},
    'test_training_device_native_allocator.py': {'test_training_device_owner_refuses_replaced_object_constructor[upload]': 'training device allocation requires the GPU pool', 'test_training_device_owner_refuses_replaced_object_constructor[reshape]': 'training device allocation requires the GPU pool'},
    "test_optimizer_native_array_ownership.py": {
        "test_native_device_download_does_not_call_mutable_memoryview[False]": "device downloads require the GPU training pool",
        "test_native_device_download_does_not_call_mutable_memoryview[True]": "device downloads require the GPU training pool",
        "test_native_device_download_does_not_call_mutable_object[False]": "device downloads require the GPU training pool",
        "test_native_device_download_does_not_call_mutable_object[True]": "device downloads require the GPU training pool",
        "test_native_device_download_does_not_call_mutable_bytes[False]": "device downloads require the GPU training pool",
        "test_native_device_download_does_not_call_mutable_bytes[True]": "device downloads require the GPU training pool",
    },
    'test_training_linear_public_native.py': {
        'test_public_device_linear_consumed_outputs_are_native[linear_forward-matrix]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_consumed_outputs_are_native[linear_forward-batch]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_consumed_outputs_are_native[linear_forward-vector]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_consumed_outputs_are_native[linear_forward-strided]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_consumed_outputs_are_native[linear_backward-matrix]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_consumed_outputs_are_native[linear_backward-batch]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_consumed_outputs_are_native[linear_backward-vector]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_consumed_outputs_are_native[linear_backward-strided]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_refuses_mixed_owners[linear_forward]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_refuses_mixed_owners[linear_backward]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_nonfinite_refusal_releases_outputs[linear_forward-input]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_nonfinite_refusal_releases_outputs[linear_forward-weight]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_nonfinite_refusal_releases_outputs[linear_backward-input]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_nonfinite_refusal_releases_outputs[linear_backward-weight]': 'resident linear operations require the GPU training binding',
        'test_public_device_linear_nonfinite_refusal_releases_outputs[linear_backward-gradient]': 'resident linear operations require the GPU training binding',
    },
    'test_maxabs_scaler_native_transport.py': {
        'test_resident_snapshot_counters_and_slot_lifetime_are_preserved[False]': 'GPU ranges/store ABI is not applicable to the CPU facade',
        'test_resident_snapshot_counters_and_slot_lifetime_are_preserved[True]': 'GPU ranges/store ABI is not applicable to the CPU facade',
        'test_device_row_failure_releases_operation_slots_and_retains_scope_owner[False]': 'GPU ranges/store ABI is not applicable to the CPU facade',
        'test_device_row_failure_releases_operation_slots_and_retains_scope_owner[True]': 'GPU ranges/store ABI is not applicable to the CPU facade',
        'test_every_owned_release_is_attempted_and_primary_error_is_retained[False]': 'GPU ranges/store ABI is not applicable to the CPU facade',
        'test_every_owned_release_is_attempted_and_primary_error_is_retained[True]': 'GPU ranges/store ABI is not applicable to the CPU facade',
        # arena unit E (8a8f454229, 2026-11-21) replaced test_resident_class_hooks_are_refused_before_cache_allocation
        # [dict|finalizer|base] by these two; the stale names left them undeclared and the CPU column read the unit
        # incomplete (0.9.1.dev0+669a8529a4d4, GitHub run 46795664938)
        'test_resident_scope_caches_are_native_and_reach_no_class_hook[finalizer]': 'GPU ranges/store ABI is not applicable to the CPU facade',
        'test_resident_scope_caches_are_native_and_reach_no_class_hook[getattribute]': 'GPU ranges/store ABI is not applicable to the CPU facade',
    },
    "test_robust_scaler_native_transport.py": {
        'test_every_owned_release_is_attempted_and_primary_error_is_retained[False]': "GPU ranges/store ABI is not applicable to the CPU facade",
        'test_every_owned_release_is_attempted_and_primary_error_is_retained[True]': "GPU ranges/store ABI is not applicable to the CPU facade",
        'test_resident_snapshot_counters_and_slot_lifetime_are_preserved[False]': "GPU ranges/store ABI is not applicable to the CPU facade",
        'test_resident_snapshot_counters_and_slot_lifetime_are_preserved[True]': "GPU ranges/store ABI is not applicable to the CPU facade",
        'test_device_row_failure_releases_operation_slots_and_retains_scope_owner[False]': "GPU ranges/store ABI is not applicable to the CPU facade",
        'test_device_row_failure_releases_operation_slots_and_retains_scope_owner[True]': "GPU ranges/store ABI is not applicable to the CPU facade",
        # arena unit E (8a8f454229, 2026-11-21) replaced test_resident_class_hooks_are_refused_before_cache_allocation
        # [dict|finalizer|base] by these two; the stale names left them undeclared and the CPU column read the unit
        # incomplete (0.9.1.dev0+669a8529a4d4, GitHub run 46795664938)
        'test_resident_scope_caches_are_native_and_reach_no_class_hook[finalizer]': "GPU ranges/store ABI is not applicable to the CPU facade",
        'test_resident_scope_caches_are_native_and_reach_no_class_hook[getattribute]': "GPU ranges/store ABI is not applicable to the CPU facade",
    },
    "test_training_device_native_rollback.py": {
        'test_native_device_allocation_refusal_destroys_prepared_owner_without_python': "training device rollback requires the GPU binding",
        'test_native_upload_failure_releases_real_allocation': "training device rollback requires the GPU binding",
        'test_native_parameter_copy_failure_releases_real_allocation': "training device rollback requires the GPU binding",
        'test_native_allocation_refuses_python_ownership_entries[train_dev_alloc]': "training device rollback requires the GPU binding",
        'test_native_allocation_refuses_python_ownership_entries[train_dev_put]': "training device rollback requires the GPU binding",
        'test_native_allocation_refuses_python_ownership_entries[train_dev_free]': "training device rollback requires the GPU binding"
    },
    "test_training_device_native_finalizer.py": {
        'test_native_training_automatic_cleanup_releases_last_device_owner[False]': "training device arrays require the GPU binding",
        'test_native_training_automatic_cleanup_releases_last_device_owner[True]': "training device arrays require the GPU binding",
        'test_native_training_release_failure_retains_owner_for_retry': "training device arrays require the GPU binding",
        'test_native_training_cleanup_refuses_python_conversion_and_release[handle]': "training device arrays require the GPU binding",
        'test_native_training_cleanup_refuses_python_conversion_and_release[release]': "training device arrays require the GPU binding",
        'test_native_training_cleanup_survives_import_shutdown[explicit]': "training device arrays require the GPU binding",
        'test_native_training_cleanup_survives_import_shutdown[shutdown]': "training device arrays require the GPU binding"
    },
    "test_native_owner_qualification.py": {
        # one case since the seq_tensor_upload/seq_tensor_copy parametrize was dropped (dd70fb250f); the stale
        # parametrized names left it undeclared (0.9.1.dev0+669a8529a4d4, GitHub run 46795664938)
        "test_failed_native_sequence_transfer_releases_allocated_handle": CPU_RESIDENT_SKIP,
    },
    # the resident Samba forward is a device route (training/samba_resident.mojo); the host route of a CPU build
    # records no forward route, and these three skip with exactly these reasons there (the rest of the file runs)
    "test_samba_inference_native.py": {
        "test_device_stateless_forward_takes_the_resident_route": "host route: no device forward route on this build",
        "test_resident_forward_uploads_unchanged_weights_once": "no resident forward on this build",
        "test_resident_forward_two_models_alternating_upload_once_each": "no resident forward on this build",
    },
    "test_sequence_shutdown_native.py": {
        "test_sequence_cleanup_without_imports[shutdown]": CPU_RESIDENT_SKIP,
        "test_sequence_cleanup_without_imports[explicit]": CPU_RESIDENT_SKIP,
        "test_sequence_cleanup_without_imports[gc]": CPU_RESIDENT_SKIP,
        "test_sequence_cleanup_retries_failed_native_release": CPU_RESIDENT_SKIP,
        "test_sequence_cleanup_refuses_conversion_and_release_callbacks": CPU_RESIDENT_SKIP,
    },
}


def test_applicability(selected, vendor):
    result = {}
    for name in selected:
        scope = dict(package_vendor=vendor, execution_route="selected package backend",
                     operation_mode="test-specific configuration", cpu_not_applicable_cases={})
        if name == "test_not_fitted_native_lifetime.py":
            scope.update(execution_route="native fitted-error reduction on every package backend; no GPU kernel",
                         operation_mode="identical public unfitted refusal and bound exception reduction",
                         coverage_limit="Only public NotFittedError.__reduce__ and its payload; pickle is caller-owned. CPython 3.11 is required to expose borrowed-None lifetime loss; immortal-None interpreters cover payload and native calls only. The ordinary optional-package fixture does not qualify an installed sklearn release.")
        if name == "test_classical_exceptions_native_owner.py":
            scope.update(execution_route="native unfitted estimator entries and connected exception bridges; no GPU kernel",
                         operation_mode="test-specific unfitted refusals and exception reduction/restoration",
                         coverage_limit="Selected exception identity, sklearn relationship and bridge cases only; pickle is caller-owned. Direct native entry checks do not qualify every public estimator wrapper or exception path. Borrowed-None lifetime needs separate CPython 3.11 execution.")
        if name in CPU_NOT_APPLICABLE:
            scope["operation_mode"] = "identical (explicit fixture configuration)"
            scope["execution_route"] = ("resident GPU tensor pool" if name == "test_sequence_shutdown_native.py"
                                        else "bare optimizer owner; resident cleanup only on GPU")
            scope["coverage_limit"] = "Owner lifecycle checks do not qualify the public __array__ conversion protocol"
            if vendor == "cpu":
                scope["cpu_not_applicable_cases"] = dict(CPU_NOT_APPLICABLE[name])
        if name in CPU_FILE_NOT_APPLICABLE and vendor == "cpu":
            scope["cpu_not_applicable_file"] = CPU_FILE_NOT_APPLICABLE[name]
        if name in ("test_standard_scaler_native_lifecycle.py", "test_minmax_scaler_native_lifecycle.py", "test_robust_scaler_native_lifecycle.py", "test_scaler_rows_snapshot_native.py", "test_robust_scaler_native_transport.py", "test_maxabs_scaler_native_transport.py"):
            scope.update(execution_route="selected package scaler backend",
                         operation_mode="identical (explicit fixture configuration)",
                         coverage_limit="Public scaler operations only; resident context-manager entry and exit remain separate runtime migration work")
        if name == "test_classical_archive_writer_native.py":
            scope.update(execution_route="native public linear/scaler archive writer on every package backend",
                         operation_mode="identical (explicit fixture configuration)",
                         coverage_limit="Selected public save bytes, native file errors and callback refusals only; private PCA archive entry and other model formats remain separate")
        if name == "test_classical_archive_reader_native.py":
            scope.update(execution_route="native host archive owner, including in GPU packages",
                         operation_mode="saved identical state; parsing does not select a GPU kernel",
                         coverage_limit="Selected public linear load paths, compressed state, native file errors and helper identities only; arbitrary name metadata, codec-hook edge cases and other archive formats remain separate")
        if name == "test_archive_unicode_native.py":
            scope.update(execution_route="native host archive reader/writer, including in GPU packages",
                         operation_mode="saved identical state and test-specific malformed Unicode; no GPU kernel",
                         coverage_limit="Selected HostLinearRegression.load strict ZIP UTF-8, NPY UTF-32 and literal errors, valid loaded state, StandardScaler.save surrogate errors/partial bytes and connected codec refusals only; Unicode-escape invalid/octal warning delivery may still reach Python warning display, and complete archive callback closure remains unqualified")
        if name == "test_host_density_save_native.py":
            scope.update(execution_route="native host density archive owner, including in GPU packages",
                         operation_mode="saved mode and configuration are test-specific; save does not train or select a GPU kernel",
                         coverage_limit="Selected public host KDE and IsolationForest save/load compatibility and native refusals only; fit/inference, other archive formats and cross-vendor reference/fault evidence remain separate")
        if name == "test_host_density_hash_native.py":
            scope.update(execution_route="native explicit CPU host model digest owner, including in GPU packages",
                         operation_mode="stored model-field bytes; hashing does not train or select a GPU kernel",
                         coverage_limit="Selected public HostKernelDensity.model_sha256 and HostIsolationForest.model_sha256 only; stored field ordering, Array physical bytes and native buffer logical C-order bytes are covered. Other estimators' hash methods, archive-file digests, fit/inference and cross-vendor reference/fault evidence remain separate")
        if name == "test_sequential_native_buffers.py":
            scope.update(execution_route="selected package Sequential fit/predict backend",
                         operation_mode="identical (explicit fixture configuration)",
                         coverage_limit="Selected public buffer preparation and consumed training/output state only; raw ABI calls are independent test oracles, not public qualification")
        if name == "test_training_linear_public_native.py":
            scope.update(execution_route="host buffers on the selected training backend; resident device owners on GPU",
                         operation_mode="identical (explicit fixture configuration)",
                         coverage_limit="Selected public linear operations and retained legacy contracts only; installed reference/fault and other training primitives remain separate")
        if name == "test_training_device_native_rollback.py":
            scope.update(execution_route="GPU device allocation, upload and resident optimizer parameter copy",
                         coverage_limit="Retained native failure paths only; native heap exhaustion is not injected")
        if name == "test_training_device_native_finalizer.py":
            scope.update(execution_route="training GPU owner cleanup; partial-owner and guard checks also apply on CPU",
                         coverage_limit="Explicit cleanup checks verify release; process shutdown only checks exit status and stderr")
        if name in ("test_host_inference_native.py", "test_host_kernel_inference_native.py", "test_host_projection_native.py", "test_host_logistic_native.py", "test_host_svr_native.py", "test_host_svc_native.py", "test_host_kde_native.py", "test_host_iforest_native.py", "test_host_kde_fit_native.py", "test_host_iforest_fit_native.py"):
            scope.update(execution_route="explicit CPU host binding, including in GPU packages",
                         operation_mode="identical host operation; fast-mode refusal tested separately",
                         coverage_limit="Native qualification covers audited prediction/transform, preparation and attributes; inherited fit/score cases check compatibility only")
        if name == "test_host_kde_native.py":
            scope["coverage_limit"] = "Native qualification covers score_samples/score and their state/input admission; inherited construction/fit/save/hash remain outside this migration slice"
        if name == "test_host_kde_fit_native.py":
            scope["coverage_limit"] = "Native qualification covers explicit host fit preparation and state publication; ordinary KernelDensity fit, constructors, save and hash remain separate"
        if name == "test_host_iforest_fit_native.py":
            scope["coverage_limit"] = "Native qualification covers explicit host fit preparation, seeded training and state publication; GPU IsolationForest fit, construction, save and hash remain separate"
        if name == "test_iforest_depth_native.py":
            scope.update(execution_route="explicit CPU host binding, including in GPU packages",
                         operation_mode="identical host operation",
                         coverage_limit="Public HostIsolationForest.fit depth-state arithmetic and publication only; Linux extended formats, GPU IsolationForest and other operations require separate execution evidence")
        if name == "test_host_density_constructors_native.py":
            scope.update(execution_route="native explicit CPU host constructor owner, including in GPU packages",
                         coverage_limit="Public KDE and IsolationForest construction/reinitialization only; fit/inference, save/hash and subclass registration remain separate")
        if name == "test_device_cache_native_state.py":
            scope.update(execution_route="native DeviceCache / resident scope state on CPU and GPU; real x_prep store slots on GPU",
                         operation_mode="identical (explicit fixture configuration)",
                         coverage_limit="Slots, construction refusals, scope lifecycle and the cache's upload/hit/release/close; get key admission and stats have their own scopes")
        if name == "test_cache_supports_native.py":
            scope.update(execution_route="native DeviceCache.supports metadata on CPU and GPU; no device allocation or computation",
                         operation_mode="identical (explicit fixture configuration)",
                         coverage_limit="Only public capability lookup and its CPU refusal/prefix contracts; constructor, release, close and resident scope cleanup remain separate")
        if name == "test_cache_release_native.py":
            scope.update(execution_route="native DeviceCache constructor/release/close/exit and resident scope enter/exit on CPU/GPU; real x_prep store slots on GPU",
                         operation_mode="identical (explicit fixture configuration)",
                         coverage_limit="Only the DeviceCache and resident scope lifecycle; id_of, get, live and stats have their own scopes")
        if name == "test_resident_lifecycle_native.py":
            scope.update(execution_route="native model_selection resident lifecycle and take on every package backend, established identical base-binding store",
                         operation_mode="identical base-binding transport, independent of estimator numeric mode",
                         coverage_limit="Only the model-selection resident lifecycle and take; foreign owners (pandas, Arrow-backed pandas) keep the established input-preparation step")
        if name == "test_cache_lifecycle_native.py":
            scope.update(execution_route="native DeviceCache.live and __enter__ on the x_prep store (GPU); foreign-object refusal on CPU/GPU",
                         operation_mode="identical (explicit fixture configuration)",
                         coverage_limit="Only public live-slot queries and context entry; constructor, supports, release, close, context exit and resident scope cleanup remain separate migration work")
        if name == "test_cache_upload_native.py":
            scope.update(execution_route="native DeviceCache.id_of on real x_prep word-store uploads (GPU only)",
                         operation_mode="identical (explicit fixture configuration)",
                         coverage_limit="Public id_of hit/miss preparation, publication and cleanup only; constructor, release, close, resident contexts and compound cleanup failure injection remain separate qualification work")
        if name == "test_cache_get_native.py":
            scope.update(execution_route="native key admission against one real x_prep upload (GPU only)",
                         coverage_limit="Only DeviceCache.get; construction/upload/release and resident context lifecycle remain separate migration work")
        if name == "test_cache_stats_native.py":
            scope.update(execution_route="native resident.stats on CPU and GPU packages; length on real x_prep uploads (GPU)",
                         coverage_limit="Only DeviceCache.__len__ and resident.stats; get, construction/upload/release and resident context lifecycle remain separate migration work")
        if name == "test_device_rows_materialize_native.py":
            scope.update(execution_route="selected package backend, established identical base-binding resident store",
                         operation_mode="identical base-binding transport, independent of estimator numeric mode",
                         coverage_limit="Public DeviceRows.materialize only; _Resident construction/close and resident scope/cache orchestration remain separate migration work")
        if name == "test_optimizer_native_scalar_constructors.py":
            scope.update(execution_route="native optimizer preparation; device controls require a GPU training pool",
                         coverage_limit="Selected scalar constructor routes only; other public callbacks, package/reference/fault qualification and cross-vendor identity remain separate")
        if name == "test_late_numpy_native_metadata.py":
            scope.update(execution_route="native public DeviceRows constructor and StandardScaler fit/attribute admission on every package backend",
                         coverage_limit="Cold/late NumPy connection only; successful constructor output and refusal paths are checked in fresh subprocesses")
        if name == "test_device_rows_metadata_native.py":
            scope.update(execution_route="native DeviceRows metadata owner on every package backend",
                         coverage_limit="Constructor and length only; materialize and resident context lifecycle remain separate")
        if name == "test_native_owner_builtin_identity.py":
            scope.update(execution_route="native DeviceRows metadata owner on every package backend",
                         coverage_limit="Retained-owner release admission during public reinitialization only; cache allocation and resident close remain separate")
        if name == "test_optimizer_native_array_ownership.py":
            scope.update(execution_route="native training output allocation; device downloads only on GPU",
                         coverage_limit="Published Array buffer ownership only; public __array__ protocol and allocation failure injection remain separate")
        if name == "test_host_iforest_native.py":
            scope["coverage_limit"] = "Native qualification covers score_samples/decision_function/predict and saved state admission/readback; inherited construction/fit/save/hash remain outside this migration slice"
        if name == "test_training_rms_public_native.py":
            scope.update(execution_route="public training RMS operations through the selected CPU or GPU training binding",
                         coverage_limit="Exact preparation/output checks use retained numerical entries; independent primitive checks are separate. NumPy scalar-option coverage follows the installed NumPy version.")
        if name == "test_training_scalar_buffer_native.py":
            scope.update(execution_route="public RMS, embedding and cross entropy on selected host buffers; resident loss cases require GPU device owners",
                         operation_mode="identical (explicit fixture configuration)",
                         coverage_limit="Selected primitive NumPy numeric scalar and size-one array conversion only; consumed outputs reuse unchanged numerical kernels and rank/warning/error contracts follow the installed NumPy version. Text, void, object and StringDType branches, other numeric conversion sites, full-model training and cross-vendor identity/fault qualification remain separate")
        if name == "test_training_embedding_public_native.py":
            scope.update(execution_route="public embedding operations through the selected CPU or GPU training binding",
                         coverage_limit="Native preparation and retained kernel outputs only; NumPy scalar-option coverage follows the installed version, and full-model training remains separate")
        if name == "test_training_cross_entropy_public_native.py":
            scope.update(execution_route="public cross entropy on selected host buffers or GPU device owners",
                         coverage_limit="Native preparation and consumed outputs use retained numerical kernels; scalar warning contracts follow the installed NumPy version, and complete model training remains separate")
        if name == "test_training_device_native_allocator.py":
            scope.update(execution_route="GPU training owner allocation; layout admission also applies on CPU",
                         coverage_limit="Constructor callback and layout admission only; numerical behavior, rollback and allocation exhaustion are separate checks")
        if name == "test_optimizer_native_container_admission.py":
            scope.update(execution_route="native optimizer and training host-buffer preparation on the selected backend",
                         operation_mode="identical (explicit fixture configuration)",
                         coverage_limit="Selected container and scalar hook refusals plus consumed checkpoint state; other public operations and option combinations remain separate")
        if name == "test_optimizer_native_config_order.py":
            scope.update(execution_route="native optimizer configuration owner on the selected backend",
                         operation_mode="identical (explicit fixture configuration)",
                         coverage_limit="Public parameter ordering and selected option/reset behavior; unrelated training operations remain separate")
        result[name] = scope
    return result


def test_dependencies(selected, extra=()):
    # Independent test oracles/data preparation, never product dependencies.
    return list(dict.fromkeys(["numpy", "pytest"] + [dependency for name in selected
                          for dependency in TEST_DEPENDENCIES.get(name, ())] + list(extra)))


def unit_plan_dependency_files(plan, selected):
    """The files whose test dependencies the per-unit venv installs: every unit in the plan,
    run or reused, not only the ones this invocation runs. A unit's environment then does not
    depend on which other units happened to need rerunning: with pandas 3, pyarrow (declared
    by other units) changes the storage of every DataFrame string column, so the same unit
    passed alone and failed in the full 73-unit run of the 0.8.66 Apple gate."""
    planned = [row["unit"] for row in plan.get("units", []) if row.get("unit") in PUBLIC_TESTS]
    return list(dict.fromkeys(list(selected) + planned))


def require(condition, why):
    if not condition:
        raise ValueError(why)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wheel_inventory(wheels):
    """Verify every wheel RECORD row independently before installing anything."""
    payload, records = {}, []
    for path in wheels:
        path = Path(path).resolve()
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            require(len(names) == len(set(names)), "duplicate ZIP member")
            files = {name for name in names if not name.endswith("/")}
            for name in names:
                parts = PurePosixPath(name).parts
                require(not name.startswith("/") and "\\" not in name
                        and ".." not in parts, "unsafe ZIP path")
            record_names = [name for name in files if name.endswith(".dist-info/RECORD")]
            require(len(record_names) == 1, "wheel must have one RECORD")
            record_name = record_names[0]
            rows = list(csv.reader(io.StringIO(archive.read(record_name).decode())))
            require(all(len(row) == 3 for row in rows), "invalid RECORD row")
            require(len(rows) == len({row[0] for row in rows}), "duplicate RECORD row")
            require({row[0] for row in rows} == files, "RECORD does not cover every wheel file")
            for name, recorded, size in rows:
                raw = archive.read(name)
                sha = hashlib.sha256(raw).hexdigest()
                if name == record_name:
                    require(not recorded and not size, "RECORD self hash must be blank")
                else:
                    encoded = base64.urlsafe_b64encode(bytes.fromhex(sha)).decode().rstrip("=")
                    require(recorded == "sha256=" + encoded and size == str(len(raw)),
                            "wheel RECORD mismatch: " + name)
                require(name not in payload, "two wheels own " + name)
                payload[name] = dict(sha256=sha, bytes=len(raw), wheel=str(path))
            records.append(dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size))
    require("mojolearn/__init__.py" in payload, "core wheel missing")
    return payload, records


def source_match(source, commit, wheels, payload, git_root=None):
    git_root = Path(git_root or source)
    subprocess.run(["git", "-C", str(git_root), "cat-file", "-e", commit + "^{commit}"],
                   check=True, capture_output=True)
    witness = "mojolearn/identity_columns/COMMIT"
    require(witness in payload, "wheel source witness missing")
    with zipfile.ZipFile(payload[witness]["wheel"]) as archive:
        require(archive.read(witness).decode().strip() == commit, "wheel source witness differs")
    # Every wheel Python member under mojolearn/ is either tracked under
    # python/ at the commit or a generated copy of a tracked source
    # (tools/generated_wheel_members.py); anything else refuses by name.
    tracked = set(filter(None, subprocess.check_output(
        ["git", "-C", str(git_root), "ls-tree", "-r", "-z", "--full-tree", "--name-only",
         commit, "--", "bindings/mojolearn"]).decode().split("\0")))
    generated = _generated_wheel_members()
    matched = {}
    for member, row in payload.items():
        if not (member.startswith("mojolearn/") and member.endswith(".py")):
            continue
        origin = generated.source_path(member)
        if origin is not None:
            # A generated member is checked against its source at the commit,
            # never against python/<member>: the build's copy there is
            # untracked and may be absent or stale.
            shown = subprocess.run(["git", "-C", str(git_root), "show", commit + ":" + origin],
                                   capture_output=True)
            require(shown.returncode == 0,
                    "generated wheel member " + member + " has no source " + origin + " at " + commit)
            require(hashlib.sha256(shown.stdout).hexdigest() == row["sha256"],
                    "generated wheel member differs from its source at the commit: "
                    + member + " (" + origin + ")")
            matched[member] = row["sha256"]
            continue
        require("bindings/" + member in tracked,
                "wheel Python member " + member + " is neither tracked under bindings/ at " + commit
                + " nor a generated member in tools/generated_wheel_members.py")
        if member == VERSION_MEMBER:
            blob = subprocess.check_output(["git", "-C", str(git_root), "show", commit + ":bindings/" + member])
            with zipfile.ZipFile(row["wheel"]) as archive:
                shipped = archive.read(member)
            if hashlib.sha256(shipped).hexdigest() != hashlib.sha256(blob).hexdigest():
                # gate-soft-1 (2026-12-01): a measurement build (tools/release.py candidate) ships _version.py
                # with only its __version__ line set to the local <X.Y.Z>.devN+<commit12> version
                # (bindings/linux/pack_wheel.py candidate_version_py); every unit failed "wheel/source Python
                # mismatch: mojolearn/_version.py" on f2929bd12ddd (AMD gate, CPU GitHub checks). That member
                # is proved by rebuilding it from the committed blob with the wheel's version, nothing looser.
                expected = candidate_version_member(blob, shipped, commit)
                require(hashlib.sha256(expected).hexdigest() == row["sha256"],
                        "wheel _version.py is neither the committed one nor its candidate form at " + commit)
            require(hashlib.sha256(shipped).hexdigest() == row["sha256"], "wheel/source Python mismatch: " + member)
            matched[member] = row["sha256"]
            continue
        path = source / "bindings" / member
        if path.is_file():
            require(digest(path) == row["sha256"], "wheel/source Python mismatch: " + member)
        blob = subprocess.check_output(["git", "-C", str(git_root), "show", commit + ":bindings/" + member])
        require(hashlib.sha256(blob).hexdigest() == row["sha256"], "uncommitted package source: " + member)
        matched[member] = row["sha256"]
    return matched


VERSION_MEMBER = "mojolearn/_version.py"
#: bindings/linux/pack_wheel.py LOCAL_VERSION_RE: the candidate's local version (PyPI refuses it).
CANDIDATE_VERSION_RE = re.compile(r"\d+\.\d+\.\d+\.dev\d+\+([0-9a-f]{12})(\.[a-z0-9]+)*")
VERSION_LINE_RE = re.compile(r'^__version__ = "([^"]*)"$', re.M)


def candidate_version_member(committed_blob, shipped, commit):
    """The committed _version.py with its one __version__ line set to the shipped local version, exactly as
    bindings/linux/pack_wheel.py candidate_version_py writes it; the local version must name `commit`."""
    text, shipped_text = committed_blob.decode(), shipped.decode()
    committed, local = VERSION_LINE_RE.findall(text), VERSION_LINE_RE.findall(shipped_text)
    require(len(committed) == 1 and len(local) == 1, "_version.py must hold one __version__ line")
    m = CANDIDATE_VERSION_RE.fullmatch(local[0])
    require(m is not None and m.group(1) == commit[:12],
            "wheel _version.py says " + local[0] + ", not a candidate version of " + commit[:12])
    return VERSION_LINE_RE.sub(lambda _: '__version__ = "' + local[0] + '"', text).encode()


def _generated_wheel_members():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "generated_wheel_members", Path(__file__).with_name("generated_wheel_members.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _export_ignore_attributes(git_root, commit, paths):
    """`git check-attr -z export-ignore` of `paths` as `commit`'s own
    .gitattributes decide them (raw NUL-separated response). `--source` needs
    git 2.40; an older git refuses the option (status 129), so the same
    question is asked of a temporary index read from `commit`, which
    `--cached` consults and nothing else (the checkout's index and worktree
    are never read or written)."""
    stdin = b"\0".join(path.encode() for path in paths) + b"\0"
    try:
        return subprocess.check_output(
            ["git", "-C", str(git_root), "check-attr", "--source=" + commit,
             "-z", "--stdin", "export-ignore"], input=stdin, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        if error.returncode != 129:
            raise
    with tempfile.TemporaryDirectory() as scratch:
        env = dict(os.environ, GIT_INDEX_FILE=os.path.join(scratch, "index"))
        subprocess.check_output(["git", "-C", str(git_root), "read-tree", commit], env=env)
        return subprocess.check_output(
            ["git", "-C", str(git_root), "check-attr", "--cached", "-z", "--stdin", "export-ignore"],
            input=stdin, env=env)


def native_source_inventory(source, commit, committed, git_root):
    """Check frozen native bytes, recording archive-omitted historical evidence.

    A git archive intentionally excludes some old benchmark source snapshots.
    Only bench/results evidence can be omitted here, and only when the pinned
    commit's export-ignore attribute excludes that path or a parent directory.
    Missing product sources still refuse, including export-ignored products.
    """
    selected = {rel: blob for rel, blob in committed.items()
                if rel.endswith((".mojo", ".mojopkg")) or rel in ("pixi.toml", "pixi.lock")}
    missing = [rel for rel in selected if not (source / rel).exists()]
    for rel in missing:
        require(rel.startswith(("bench/results/", "verification/records/")) and not (source / rel).is_symlink(),
                "missing requested native source: " + rel)
    ancestors = {str(parent) for rel in missing
                 for parent in (PurePosixPath(rel), *PurePosixPath(rel).parents)
                 if str(parent) != "."}
    attributes = {}
    if ancestors:
        # Check ancestors too: export-ignore on a directory excludes descendants
        # from git archive although check-attr on the child can say unspecified.
        raw = _export_ignore_attributes(git_root, commit, sorted(ancestors))
        fields = raw.split(b"\0")[:-1]
        require(len(fields) % 3 == 0, "invalid git export attribute response")
        attributes = {fields[i].decode(): fields[i + 2].decode()
                      for i in range(0, len(fields), 3)}
    hashes, omitted = {}, {}
    for rel, blob in selected.items():
        path = source / rel
        if rel in missing:
            excluded_by = next((str(parent) for parent in
                                (PurePosixPath(rel), *PurePosixPath(rel).parents)
                                if attributes.get(str(parent)) == "set"), None)
            require(excluded_by is not None, "missing non-export-ignored native source: " + rel)
            omitted[rel] = dict(git_blob=blob, export_ignore_path=excluded_by,
                                reason="historical benchmark evidence omitted by committed git archive policy")
            continue
        raw = path.read_bytes()
        require(hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == blob,
                "uncommitted requested native source: " + rel)
        hashes[rel] = hashlib.sha256(raw).hexdigest()
    return hashes, omitted


def installed_module_inventory(modules, prefix, payload, tests, native_artifacts=()):
    """Tests may live externally; every product Python/extension byte must ship."""
    prefix, tests = Path(prefix).resolve(), Path(tests).resolve()
    found = {}
    candidates = dict(modules)
    observed = {}

    def fingerprint(path):
        stat = path.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def observed_digest(path):
        # A native extension may appear through many module aliases. Hash its
        # actual bytes once in this observation, preserving every alias/path/
        # wheel/witness check. No hash survives into the next test teardown.
        # Require a stable filesystem snapshot, including ctime and inode,
        # rather than trusting a restored size or mtime after a mutation.
        path = Path(path).resolve()
        before = fingerprint(path)
        if path in observed:
            prior, value = observed[path]
            require(before == prior, "installed product changed during inventory: " + str(path))
            return value
        value = digest(path)
        require(fingerprint(path) == before, "installed product changed while hashing: " + str(path))
        observed[path] = (before, value)
        return value
    backend = modules.get("mojolearn._backend")
    placeholders = tuple(value for key in ("_HostBinding", "_NoGpuBinding", "_MissingUpperTier", "_IdenticalOnlyTier")
                         if isinstance(value := vars(backend).get(key) if backend else None, type))

    def admit(path, *, native=False, module=None, path_source=None):
        path = Path(path).resolve()
        require(path.is_relative_to(prefix) and "site-packages" in path.parts,
                "product imported outside installed environment: " + str(path))
        at = path.parts.index("site-packages")
        member = PurePosixPath(*path.parts[at + 1:]).as_posix()
        require(member in payload, "loaded product file absent from wheel: " + member)
        require(observed_digest(path) == payload[member]["sha256"], "installed product bytes differ: " + member)
        row = dict(path=str(path), sha256=payload[member]["sha256"], native=native)
        if module:
            row.update(module=module, path_source=path_source)
        found[member] = row

    # The worker supplies the installed verifier's shared loaded-native-v2
    # inventory. Apply the additional installed-prefix and wheel constraints
    # here; a source checkout or an unshipped extension never qualifies.
    for row in native_artifacts:
        require(row.get("module") and row.get("file") and row.get("sha256") and row.get("size", 0) > 0,
                "incomplete loaded native witness")
        path = Path(row["file"])
        require(path.suffix in (".so", ".dylib", ".pyd"), "native witness is not an extension")
        require(path.stat().st_size == row["size"] and observed_digest(path) == row["sha256"],
                "loaded native witness bytes changed")
        admit(path, native=True, module=row["module"], path_source=row.get("path_source"))
    for name, module in list(modules.items()):
        if name.startswith("mojolearn") and isinstance(module, types.ModuleType):
            for key, value in vars(module).items():
                if isinstance(value, types.ModuleType):
                    candidates.setdefault(name + ":" + key, value)
    for name, module in candidates.items():
        if not isinstance(module, types.ModuleType):
            continue
        fields = vars(module)
        actual_name = fields.get("__name__", name)
        file_path, origin = fields.get("__file__"), getattr(fields.get("__spec__"), "origin", None)
        paths = {Path(value).resolve() for value in (file_path, origin)
                 if value and value not in ("built-in", "frozen")}
        product = actual_name.startswith(("mojolearn", "_mojolearn"))
        if not paths:
            # Native extensions cached only on a package attribute also need
            # a resolvable origin. Namespace modules and exact backend routing
            # placeholders carry no executed native artifact.
            require(type(module) in placeholders or not actual_name.rsplit(".", 1)[-1].startswith("_mojolearn"),
                    "loaded native module has no artifact path: " + actual_name)
            continue
        if not product and not any(p.name.startswith("_mojolearn") for p in paths):
            continue
        require(len(paths) == 1, "conflicting loaded product paths: " + actual_name)
        path = paths.pop()
        if actual_name.startswith("mojolearn.tests"):
            require(path.is_relative_to(tests), "test namespace escaped frozen test copy")
            continue
        admit(path, native=path.suffix in (".so", ".dylib", ".pyd"), module=actual_name,
              path_source="__file__" if file_path else "__spec__.origin")
    require("mojolearn/__init__.py" in found, "installed package was not observed")
    for path, (before, _) in observed.items():
        require(fingerprint(path) == before, "installed product changed during inventory: " + str(path))
    return found


def junit_summary(path):
    root = ET.parse(path).getroot()
    cases = list(root.iter("testcase"))
    failed = [dict(name=c.get("name"), classname=c.get("classname"),
                   reason="\n".join((x.text or x.get("message", "")) for x in list(c)
                                    if x.tag in ("failure", "error")))
              for c in cases if c.find("failure") is not None or c.find("error") is not None]
    skipped = [dict(name=c.get("name"), classname=c.get("classname"), reason=c.find("skipped").get("message", ""))
               for c in cases if c.find("skipped") is not None]
    return dict(total=len(cases), passed=len(cases)-len(failed)-len(skipped),
                failures=failed, skipped=skipped,
                cases=[dict(name=c.get("name"), classname=c.get("classname"),
                            exact_node=next((p.get("value", "") for p in c.findall("properties/property")
                                             if p.get("name") == "installed_exact_node"), ""),
                            outcome="failed" if c.find("failure") is not None or c.find("error") is not None
                            else "skipped" if c.find("skipped") is not None else "passed",
                            skip_reason=c.find("skipped").get("message", "") if c.find("skipped") is not None else "")
                       for c in cases])


def selected_files(test_files=None, test_nodes=None):
    """Exact nodes supplement retained runs without claiming whole-file coverage."""
    require(not (test_files and test_nodes), "select whole files OR exact nodes")
    if test_nodes is None:
        return test_files or list(PUBLIC_TESTS)
    require(bool(test_nodes), "exact node selection must not be empty")
    require(len(set(test_nodes)) == len(test_nodes), "duplicate exact test node")
    names = []
    for node in test_nodes:
        name, separator, case = node.partition("::")
        require(name in PUBLIC_TESTS and separator and case and
                not any(ord(c) < 32 for c in node), "invalid exact test node: " + node)
        if name not in names:
            names.append(name)
    return names


def exact_node_summary(expected, observed):
    return dict(expected_count=len(expected), observed_count=len(observed),
                missing=sorted(set(expected) - set(observed)),
                unexpected=sorted(set(observed) - set(expected)),
                duplicates=sorted({node for node in observed if observed.count(node) > 1}),
                complete=len(expected) == len(observed) and set(expected) == set(observed)
                and len(set(observed)) == len(observed))


class ExactNodeGuard:
    def __init__(self, tests, expected):
        self.tests, self.expected = tests, expected
        self.collected = []

    def pytest_collection_finish(self, session):
        # Check before any product call. A function-wide selector that expands
        # to several parameters is not an exact node, even if all cases pass.
        self.collected = [Path(item.path).resolve().relative_to(self.tests.resolve()).as_posix()
                          + "::" + item.nodeid.partition("::")[2] for item in session.items]
        require(exact_node_summary(self.expected, self.collected)["complete"],
                "collected tests differ from requested exact nodes")
        for item, node in zip(session.items, self.collected):
            item.user_properties.append(("installed_exact_node", node))


class WholeFileCollectionGuard(ExactNodeGuard):
    """Record the complete requested-file collection before product execution."""
    def __init__(self, tests, files):
        super().__init__(tests, None)
        self.files = list(files)
        self.deselected = []

    def pytest_deselected(self, items):
        self.deselected.extend(item.nodeid for item in items)

    def pytest_collection_finish(self, session):
        self.collected = [Path(item.path).resolve().relative_to(self.tests.resolve()).as_posix()
                          + "::" + item.nodeid.partition("::")[2] for item in session.items]
        require(not self.deselected and bool(self.collected) and len(set(self.collected)) == len(self.collected)
                and {n.partition("::")[0] for n in self.collected} == set(self.files),
                "whole-file collection is empty, duplicated, missing, or outside requested files")
        for item, node in zip(session.items, self.collected):
            item.user_properties.append(("installed_exact_node", node))


def test_scope_summary(summary, selected, vendor, exact_nodes=None, *, interpreter=None, supplemental_policy=True):
    """Only exact CPU resident cases are N/A; all other skips remain incomplete."""
    scopes = {name: dict(total=0, passed=0, failures=0, not_applicable=[], unexpected_skips=[])
              for name in selected}
    unmatched = []
    for case in summary.get("cases", []):
        module_words = (case.get("classname") or "").split(".")
        matches = [name for name in selected if Path(name).stem in module_words]
        if len(matches) != 1:
            unmatched.append(case)
            continue
        name = matches[0]
        scope = scopes[name]
        scope["total"] += 1
        if case["outcome"] == "passed":
            scope["passed"] += 1
        elif case["outcome"] == "failed":
            scope["failures"] += 1
        else:
            declared = (CPU_NOT_APPLICABLE.get(name, {}).get(case["name"], CPU_FILE_NOT_APPLICABLE.get(name))
                        if vendor == "cpu" else None)
            key = "not_applicable" if declared is not None and case["skip_reason"] == declared else "unexpected_skips"
            scope[key].append(case)
    for scope in scopes.values():
        scope["status"] = ("failed-or-incomplete" if not scope["total"] or scope["failures"] or scope["unexpected_skips"]
                           else "passed" if scope["passed"] else "not-applicable")
    result = dict(scopes=scopes, unmatched_cases=unmatched,
                applicable_passed=sum(row["passed"] for row in scopes.values()),
                not_applicable_count=sum(len(row["not_applicable"]) for row in scopes.values()),
                complete=bool(scopes) and not unmatched and all(row["status"] != "failed-or-incomplete"
                                                               for row in scopes.values()))
    if exact_nodes is not None:
        result["exact_nodes"] = exact_node_summary(exact_nodes, [c.get("exact_node", "")
                                                               for c in summary.get("cases", [])])
        result["complete"] = result["complete"] and result["exact_nodes"]["complete"]
    if supplemental_policy:
        from runtime_test_applicability import supplement
        return supplement(result, vendor, interpreter)
    return result


def selected_test_status(pytest_exit, summary, scope, receipt_exists):
    if pytest_exit != 0 or not scope["complete"] or summary.get("failures") or not receipt_exists:
        return "failed-or-incomplete"
    if scope["applicable_passed"] > 0:
        return "selected-tests-passed"
    if scope["not_applicable_count"] > 0:
        return "selected-tests-not-applicable"
    return "failed-or-incomplete"


def test_environment(parent, vendor, numeric_mode):
    env = {k: v for k, v in parent.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTEST_ADDOPTS", "PYTEST_PLUGINS")
           and not k.startswith("MOJOLEARN_")}
    # These test fixtures pass an explicit device to CausalLM.load. Their CPU
    # default overrides MOJOLEARN_VENDOR unless this testing knob is also set.
    env.update(PYTHONNOUSERSITE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               MOJOLEARN_NUMERIC_MODE=numeric_mode, MOJOLEARN_VENDOR=vendor,
               MOJOLEARN_GENERATION_DEVICE="cpu" if vendor == "cpu" else "gpu")
    return env


def generation_test_devices(modules, expected):
    found = {}
    for name, module in list(modules.items()):
        if not isinstance(module, types.ModuleType):
            continue
        path = vars(module).get("__file__", "")
        if path and Path(path).name in ("test_generation_native.py", "test_causal_model_native_loading.py"):
            actual = vars(module).get("DEVICE")
            require(actual == expected, "generation fixture selected a different device: " + name)
            found[name] = actual
    return found


def interpreter_identity():
    """Identity of the actual worker, independent of its disposable venv path."""
    import platform
    import sysconfig
    return dict(implementation=sys.implementation.name, version=sys.version,
                cache_tag=sys.implementation.cache_tag, soabi=sysconfig.get_config_var("SOABI"),
                platform=sysconfig.get_platform(), machine=platform.machine(),
                executable_sha256=digest(Path(sys.executable).resolve()))


def binding_artifacts(*, require_loaded=True, pkg="mojolearn"):
    """Every loaded `pkg` binding extension (`<pkg>.*._mojolearn*` in sys.modules), hashed: module, file,
    path_source, sha256, size, mtime, artifact_source_commit "unverified". Routing placeholders of `<pkg>._backend`
    (Python modules, never native bytes) are skipped; a loaded extension whose path is missing, conflicting, not an
    extension or empty is an error; with require_loaded, so is finding none. Read from sys.modules only: nothing is
    imported. (The worker's inventory of what it loaded; the same rule as the old
    bindings/mojolearn/_verify_provenance.py binding_artifacts, deleted with the old Python verify at 838ad63a2e.)"""
    backend = sys.modules.get(pkg + "._backend")
    placeholders = tuple(value for key in ("_HostBinding", "_NoGpuBinding", "_MissingUpperTier", "_IdenticalOnlyTier")
                         if isinstance(value := vars(backend).get(key) if backend else None, type))
    found = []
    for name, mod in sorted(list(sys.modules.items())):
        if not name.startswith(pkg + ".") or not name.rsplit(".", 1)[-1].startswith("_mojolearn"):
            continue
        if type(mod) in placeholders:
            continue
        fields = vars(mod) if mod is not None else {}
        spec = fields.get("__spec__")
        file_path, origin = fields.get("__file__"), getattr(spec, "origin", None)
        paths = {os.path.realpath(os.fspath(value)) for value in (file_path, origin)
                 if value and value not in ("built-in", "frozen")}
        if len(paths) != 1:
            raise RuntimeError(f"native binding provenance unresolved for {name}: missing or conflicting loaded paths")
        path = paths.pop()
        if not path.endswith((".so", ".dylib", ".pyd")):
            raise RuntimeError(f"native binding provenance unresolved for {name}: {path} is not an extension")
        try:
            st = os.stat(path)
            sha = digest(path)
        except OSError as exc:
            raise RuntimeError(f"native binding provenance unresolved for {name}: {path}: {exc}") from exc
        if st.st_size < 1 or len(sha) != 64:
            raise RuntimeError(f"native binding provenance unresolved for {name}: empty artifact {path}")
        found.append({"module": name, "file": path, "path_source": "__file__" if file_path else "__spec__.origin",
                      "sha256": sha, "size": st.st_size,
                      "mtime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
                      "artifact_source_commit": "unverified"})
    if require_loaded and not found:
        raise RuntimeError("no loaded native binding provenance")
    return found


def worker(request_path):
    request = json.loads(Path(request_path).read_text())
    out, tests = Path(request["out"]), Path(request["tests"])
    require(Path.cwd() == out / "work", "test worker must run outside the source checkout")
    import mojolearn
    import pytest
    require(mojolearn.vendor() == request["vendor"], "installed backend silently changed")
    from mojolearn import _backend
    require(_backend.default_mode() == request["numeric_mode"], "installed numeric mode differs")
    require(os.environ.get("MOJOLEARN_GENERATION_DEVICE") == request["generation_device"],
            "generation test device override differs")
    namespace = types.ModuleType("mojolearn.tests")
    namespace.__path__ = [str(tests)]
    namespace.__package__ = "mojolearn.tests"
    sys.modules["mojolearn.tests"] = namespace
    mojolearn.tests = namespace
    loaded, test_devices, native, inventory_errors = {}, {}, {}, []

    def observe(phase, *, require_loaded=False):
        try:
            # A lazy package can have no native modules until a test runs.
            # Final qualification always requires actual loaded native bytes.
            artifacts = binding_artifacts(require_loaded=require_loaded)
            require(not require_loaded or artifacts, "no loaded native binding witnesses")
            loaded.update(installed_module_inventory(sys.modules, sys.prefix, request["payload"], tests, artifacts))
            native.update({row["module"]: row for row in artifacts})
            test_devices.update(generation_test_devices(sys.modules, request["generation_device"]))
            return True
        except Exception as error:
            inventory_errors.append(dict(phase=phase, error=type(error).__name__ + ": " + str(error)))
            return False

    class InstalledGuard:
        def pytest_runtest_teardown(self, item, nextitem):
            require(observe("test-teardown"), "installed product inventory refused during test teardown")

    nodes = request.get("test_nodes")
    selected_files(request["test_files"] if nodes is None else None, nodes)
    exact_guard = ExactNodeGuard(tests, nodes) if nodes is not None else None
    whole_guard = WholeFileCollectionGuard(tests, request["test_files"]) if nodes is None else None
    code, worker_error = None, None
    try:
        require(observe("initial"), "initial installed product inventory refused")
        code = int(pytest.main(["-c", os.devnull, "--import-mode=importlib", "-q", "-ra", "--confcutdir=" + str(tests),
                               "--junitxml=" + str(out / "tests.xml"),
                               "--basetemp=" + str(out / "test-tmp")]
                              + [str(tests / name) for name in (nodes or request["test_files"])],
                              plugins=[InstalledGuard(), exact_guard or whole_guard,
                                       ProgressLog(out / PROGRESS)]))
    except Exception as error:
        worker_error = type(error).__name__ + ": " + str(error)
    finally:
        observe("final", require_loaded=True)
        (out / "installed-modules.json").write_text(json.dumps(dict(
            package=str(Path(mojolearn.__file__).resolve()), prefix=sys.prefix,
            interpreter=interpreter_identity(),
            vendor=mojolearn.vendor(), numeric_mode=_backend.default_mode(), modules=loaded,
            binding_provenance_protocol="loaded-native-v2", bindings=list(native.values()),
            generation_test_device=request["generation_device"],
            observed_generation_test_devices=test_devices, pytest_exit=code,
            inventory_errors=inventory_errors, worker_error=worker_error,
            whole_file_collection=whole_guard.collected if whole_guard else None,
            exact_node_collection=exact_node_summary(nodes, exact_guard.collected)
            if exact_guard else None), indent=2) + "\n")
    return code if code is not None and not inventory_errors and worker_error is None else 1


#: Per-test progress, one JSON line per pytest event, flushed as it happens. A run that is stopped
#: (a test that exceeds --test-timeout, or the whole run exceeding --timeout) never reaches pytest's
#: own --junitxml write; this file is what still records the tests that finished (tests.partial.xml).
PROGRESS = "tests.progress.jsonl"
PARTIAL_JUNIT = "tests.partial.xml"
#: The 0.8.65 gates ran one 900 s budget over the whole worker and were stopped at 23% (AMD MI300X)
#: and 12% (NVIDIA L40S) of the 73-file selection: about 3,900 s and 7,500 s for the full run. The
#: run budget is about twice the slower vendor; a hung test is caught by the per-test bound instead.
RUN_TIMEOUT_S = 14400
TEST_TIMEOUT_S = 900


class ProgressLog:
    """Append every test start and phase report to PROGRESS (worker side)."""
    def __init__(self, path):
        self.stream = open(path, "a", buffering=1)

    def _write(self, **row):
        self.stream.write(json.dumps(row) + "\n")
        self.stream.flush()

    def pytest_collectreport(self, report):
        # A heartbeat while the 73 files import, so collection is not mistaken for a hung test.
        self._write(event="collect", nodeid=report.nodeid, outcome=report.outcome, time=time.time())

    def pytest_runtest_logstart(self, nodeid, location):
        self._write(event="start", nodeid=nodeid, time=time.time())

    def pytest_runtest_logreport(self, report):
        message = ""
        if report.outcome == "skipped" and isinstance(report.longrepr, tuple) and len(report.longrepr) == 3:
            message = str(report.longrepr[2])
        elif report.outcome == "failed":
            message = str(report.longrepr)[-2000:]
        self._write(event="report", nodeid=report.nodeid, when=report.when, outcome=report.outcome,
                    message=message, time=time.time())


def _junit_names(nodeid):
    path, _, rest = nodeid.partition("::")
    parts = rest.split("::") if rest else [""]
    module = path[:-3] if path.endswith(".py") else path
    return ".".join([module.replace("/", ".")] + parts[:-1]), parts[-1]


def partial_junit(progress, destination, stopped=None):
    """Fold PROGRESS into a junit file junit_summary reads. A test that started and has no
    final report when the run was stopped is an error naming the stop. Returns the summary."""
    order, cases = [], {}
    lines = Path(progress).read_text().splitlines() if Path(progress).is_file() else []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue  # the last line can be torn by the kill
        if row.get("event") not in ("start", "report"):
            continue
        node = row.get("nodeid", "")
        if node not in cases:
            order.append(node)
            cases[node] = dict(outcome=None, message="", done=False)
        case = cases[node]
        if row.get("event") != "report":
            continue
        when, outcome = row.get("when"), row.get("outcome")
        if outcome == "failed":
            case.update(outcome="failed", message=row.get("message", ""))
        elif outcome == "skipped" and case["outcome"] != "failed":
            case.update(outcome="skipped", message=row.get("message", ""))
        elif when == "call" and outcome == "passed" and case["outcome"] is None:
            case["outcome"] = "passed"
        if when == "teardown":
            case["done"] = True
    suite = ET.Element("testsuite", name="pytest-partial", stopped=str(stopped or ""))
    for node in order:
        case = cases[node]
        classname, name = _junit_names(node)
        element = ET.SubElement(suite, "testcase", classname=classname, name=name)
        if not case["done"] and case["outcome"] != "failed":
            ET.SubElement(element, "error", message="stopped: " + str(stopped or "worker ended")).text = ""
        elif case["outcome"] == "failed":
            ET.SubElement(element, "failure", message="failed").text = case["message"]
        elif case["outcome"] == "skipped":
            ET.SubElement(element, "skipped", message=case["message"])
    ET.ElementTree(suite).write(destination)
    return junit_summary(destination)


def _reaped(process, usage, block=False):
    """Popen.poll (or wait, when BLOCK) that also keeps the finished child's peak RSS in USAGE
    (os.wait4: the worker's own resource usage, so units running side by side are measured apart).
    True once the child has exited."""
    if process.returncode is not None:
        return True
    if usage is None or not hasattr(os, "wait4"):
        if block:
            process.wait()
            return True
        return process.poll() is not None
    try:
        pid, status, rusage = os.wait4(process.pid, 0 if block else os.WNOHANG)
    except ChildProcessError:
        return process.poll() is not None
    if pid == 0:
        return False
    process.returncode = os.waitstatus_to_exitcode(status)
    # ru_maxrss is bytes on macOS and KiB on Linux
    usage["peak_rss_bytes"] = int(rusage.ru_maxrss) * (1 if sys.platform == "darwin" else 1024)
    return True


def run_bounded(command, *, cwd, env, log, progress, run_timeout, test_timeout, poll=1.0, usage=None,
                limits=None):
    """Run the worker; stop it when the whole run exceeds run_timeout or no test event has been
    written for test_timeout seconds (one test running too long). Returns (exit, stop, elapsed).
    USAGE (a dict), when given, receives the worker's peak_rss_bytes. LIMITS, when given, is called
    every poll and returns the current (run_timeout, test_timeout): a unit's bounds grow while more
    units share its GPU (run_units)."""
    # poll was 5 s through 0.8.66: every unit's seconds were rounded up to the next 5 s step
    # (0.8.66 gate-apple: 73 units, 80.1 s, 250.3 s, ...), about 3 minutes of a serial run.
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    last, size, stop = started, -1, None
    while not _reaped(process, usage):
        time.sleep(poll)
        now = time.monotonic()
        current = Path(progress).stat().st_size if Path(progress).exists() else 0
        if current != size:
            size, last = current, now
        if limits is not None:
            run_timeout, test_timeout = limits()
        if now - started > run_timeout:
            stop = dict(kind="run", budget_s=run_timeout)
        elif now - last > test_timeout:
            stop = dict(kind="test", budget_s=test_timeout)
        if stop:
            process.kill()
            _reaped(process, usage, block=True)
            break
    elapsed = round(time.monotonic() - started, 1)
    if stop:
        stop["elapsed_s"] = elapsed
    return process.returncode, stop, elapsed


def run_command(name, command, out, *, cwd, env=None, timeout=900):
    with (out / (name + ".log")).open("wb") as log:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=log,
                                stderr=subprocess.STDOUT, timeout=timeout)
    require(result.returncode == 0, name + " failed; see retained log")


class _UnitsDone(Exception):
    """Per-unit mode finished its units; the single-run path below is not taken."""


def unit_status(qualifier_status):
    return {"selected-tests-passed": "passed", "selected-tests-not-applicable": "not-applicable"}.get(
        qualifier_status, "failed")


#: PARALLEL UNITS (Andrew, 2026-11-07: tests split across every core; a host at one busy core is a
#: defect). The 0.8.66 gate-apple ran its 73 units one after another: 63 units in 40 min, one Python
#: process at 93 % CPU on a 10-core Mac at 25 % busy, and the same serial loop ran on the rented NVIDIA
#: and AMD boxes. The units are independent (own run dir, request.json, work dir, junit and receipt) and
#: the full suite already runs these files under pytest-xdist on 10 workers on that Mac, so per-unit mode
#: runs WORKERS units at once: the host's cores (affinity and cgroup quota), at most one per
#: UNIT_MEMORY_BYTES of free memory; --jobs or MOJOLEARN_QUALIFY_JOBS overrides.
QUALIFY_JOBS_ENV = "MOJOLEARN_QUALIFY_JOBS"
#: Memory one unit is assumed to take until a unit of this run has finished and been measured (the
#: receipts carry no peak RSS); afterwards the largest measured peak RSS gates each start.
UNIT_MEMORY_BYTES = 3 * 2**29          # 1.5 GiB
#: The busy-cores sample period (every report states busy cores of total).
BUSY_EVERY_S = 60
#: UNITS PER GPU BY GPU MEMORY (lane box-parallel, 2026-12-02). Before, a fixed UNITS_PER_GPU = 2, and a unit of
#: 60 s or more alone (or with no history: every unit of a first gate) kept its GPU to one sibling. On the 0.9.1
#: NVIDIA gate (L40S pod, 128 cores) that ran the 74 units two at a time, 2 of 128 cores busy for ~2.5 h. Its cause
#: (0.8.66 run t, 1x RTX 4090, 48 cores: five units at once each ran about five times its serial seconds and blew
#: its serial budget) is fixed since by the shared-GPU budget: a unit beside N others runs under N x its serial
#: bounds (run and one-test), so GPU-bound units queueing on the device no longer fail. The count per GPU is
#: therefore set by memory, as the old identity recorder set its workers (the deleted identity_wheel_record.py
#: GPU_GIB_PER_WORKER, 14 workers on the L40S): a GPU takes FREE // UNIT_GPU_MEMORY_BYTES units (its free memory when the run starts),
#: and a unit starts on it only while its free memory now holds one more unit. The per-unit figure is the larger of
#: UNIT_GPU_MEMORY_BYTES and the GPU memory measured per running unit during this run (used now less used at the
#: start, over the units on that GPU). Apple has unified memory: the host-memory bound is its GPU bound, no count.
#: A GPU whose memory cannot be read (no nvidia-smi / rocm-smi) keeps UNREADABLE_UNITS_PER_GPU, said in the plan.
#: MOJOLEARN_QUALIFY_UNITS_PER_GPU caps the count per GPU (a measured limit only); --jobs / MOJOLEARN_QUALIFY_JOBS
#: still set the count outright.
UNIT_GPU_MEMORY_BYTES = 3 * 2**30      # 3 GiB: the recorder's GPU_GIB_PER_WORKER, one CUDA/HIP context and its pool
UNREADABLE_UNITS_PER_GPU = 2
UNITS_PER_GPU_ENV = "MOJOLEARN_QUALIFY_UNITS_PER_GPU"
#: the variable that pins one unit to one GPU on a multi-GPU host (HIP_VISIBLE_DEVICES counts within
#: whatever ROCR_VISIBLE_DEVICES already left visible, so the ordinal is always right there)
VISIBLE_DEVICES = {"cuda": "CUDA_VISIBLE_DEVICES", "hip": "HIP_VISIBLE_DEVICES"}


def _listed(value):
    return [item.strip() for item in str(value).split(",") if item.strip()]


def host_gpus(vendor, *, env=None, run=subprocess.run):
    """(ids, why): the GPUs the units share. ids is None for the cpu backend (no GPU to share), ['0'] on
    Apple (one GPU), else the devices CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES
    already leave visible, else one per `nvidia-smi -L` GPU line (cuda) or `rocm-smi --showid --csv` /
    `amd-smi list` card (hip). An unreadable count is one GPU, said so in WHY."""
    import re
    env = os.environ if env is None else env
    if vendor == "cpu":
        return None, "cpu backend"
    if vendor == "metal":
        return ["0"], "Apple GPU"
    names = ("CUDA_VISIBLE_DEVICES",) if vendor == "cuda" else ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    for name in names:
        if env.get(name, "").strip():
            ids = _listed(env[name])
            return (ids if vendor == "cuda" else [str(k) for k in range(len(ids))]), name
    probes = ([(["nvidia-smi", "-L"], r"^GPU \d+:")] if vendor == "cuda" else
              [(["rocm-smi", "--showid", "--csv"], r"^card\d+,"), (["amd-smi", "list"], r"^GPU: *\d+")])
    for command, pattern in probes:
        try:
            listing = run(command, capture_output=True, text=True, timeout=60).stdout or ""
        except (OSError, subprocess.SubprocessError):
            continue
        count = sum(1 for line in listing.splitlines() if re.match(pattern, line.strip()))
        if count:
            return [str(k) for k in range(count)], command[0]
    return ["0"], "GPU count unreadable, one assumed"


def units_per_gpu(env=None):
    """The MOJOLEARN_QUALIFY_UNITS_PER_GPU cap (a positive integer), or None: no cap beyond GPU memory."""
    env = os.environ if env is None else env
    chosen = (env.get(UNITS_PER_GPU_ENV) or "").strip()
    if not chosen:
        return None
    require(chosen.isdigit() and int(chosen) >= 1, UNITS_PER_GPU_ENV + " must be a positive integer")
    return int(chosen)


def gpu_memory(vendor, ids, *, env=None, run=subprocess.run):
    """{gpu id: (free bytes, total bytes)} of the GPUs IDS (host_gpus) now; a GPU that cannot be read is left out.
    cuda: `nvidia-smi --query-gpu=index,memory.free,memory.total` (MiB; the ids are nvidia-smi indexes, as
    CUDA_VISIBLE_DEVICES lists them). hip: `rocm-smi --showmeminfo vram --json` (bytes; card<k>), the ids being
    ordinals within ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES when one is set. Others (metal, cpu): {}."""
    import re
    env = os.environ if env is None else env
    if not ids or vendor not in ("cuda", "hip"):
        return {}
    found = {}
    try:
        if vendor == "cuda":
            listing = run(["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=60).stdout or ""
            for line in listing.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 3 and all(x.replace(".", "", 1).isdigit() for x in parts):
                    found[parts[0]] = (int(float(parts[1]) * 2**20), int(float(parts[2]) * 2**20))
            return {gpu: found[gpu] for gpu in ids if gpu in found}
        # the JSON form the old identity recorder read on the MI300X (the deleted identity_wheel_record.py gpu_free_gib)
        listing = run(["rocm-smi", "--showmeminfo", "vram", "--json"], capture_output=True, text=True,
                      timeout=60).stdout or ""
        for card, row in (json.loads(listing or "{}") or {}).items():
            m = re.match(r"^card(\d+)$", str(card))
            if m and isinstance(row, dict) and row.get("VRAM Total Memory (B)") is not None:
                total = int(float(row["VRAM Total Memory (B)"]))
                used = int(float(row.get("VRAM Total Used Memory (B)") or 0))
                found[m.group(1)] = (total - used, total)
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}
    physical = None
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        listed = _listed(env.get(name, ""))
        if listed and all(x.isdigit() for x in listed):
            physical = listed
            break
    out = {}
    for gpu in ids:
        card = physical[int(gpu)] if physical and int(gpu) < len(physical) else gpu
        if card in found:
            out[gpu] = found[card]
    return out


def gpu_unit_limits(ids, memory, *, need=UNIT_GPU_MEMORY_BYTES, cap=None):
    """({gpu id: units it takes}, why): FREE // NEED per GPU whose memory was read (at least 1), else
    UNREADABLE_UNITS_PER_GPU; never over CAP (MOJOLEARN_QUALIFY_UNITS_PER_GPU) when one is set."""
    limits, parts = {}, []
    for gpu in ids:
        if gpu in memory:
            free, _total = memory[gpu]
            limits[gpu] = max(1, int(free // need))
            parts.append("%s=%d (%.1f GiB free)" % (gpu, limits[gpu], free / 2**30))
        else:
            limits[gpu] = UNREADABLE_UNITS_PER_GPU
            parts.append("%s=%d (memory unreadable)" % (gpu, limits[gpu]))
        if cap is not None and limits[gpu] > cap:
            limits[gpu] = cap
    why = "by GPU memory at %.1f GiB a unit: %s" % (need / 2**30, ", ".join(parts))
    if cap is not None:
        why += "; capped at %d by %s" % (cap, UNITS_PER_GPU_ENV)
    return limits, why


def host_cores():
    """The cores this process may use: its affinity, lowered to the cgroup CPU quota when one is set
    (tools/build_sizing.py; the old gate job's measurement smoke that answered this is deleted)."""
    import build_sizing
    cores = build_sizing.usable_cpus()
    quota = build_sizing.cgroup_cpu_limit()
    return max(1, min(cores, quota) if quota else cores)


def cgroup_cpu_seconds(root="/sys/fs/cgroup"):
    """CPU seconds this allocation has used: cgroup v2 cpu.stat usage_usec, else v1 cpuacct.usage; None elsewhere."""
    try:
        for line in Path(root, "cpu.stat").read_text().splitlines():
            if line.startswith("usage_usec "):
                return int(line.split()[1]) / 1e6
    except (OSError, ValueError, IndexError):
        pass
    for name in ("cpuacct/cpuacct.usage", "cpuacct.usage", "cpu,cpuacct/cpuacct.usage"):
        try:
            return int(Path(root, name).read_text().strip()) / 1e9
        except (OSError, ValueError):
            continue
    return None


def free_memory_bytes():
    """Memory one more unit can take: macOS the kernel's free-memory level, Linux MemAvailable
    (tools/mac_slot.py available_bytes), lowered to the cgroup memory.max headroom when one is set (a RunPod
    container reads the host's /proc/meminfo; tools/build_sizing.py). None when unreadable."""
    import mac_slot
    free = mac_slot.available_bytes()
    try:
        import build_sizing
        headroom = build_sizing.cgroup_memory_headroom()
    except Exception:  # noqa: BLE001 - no cgroup v2 file: MemAvailable alone
        headroom = None
    if headroom is not None and (free is None or headroom < free):
        return int(headroom)
    return free


def unit_workers(count, *, jobs=None, env=None, cores=None, free=None, per_unit=UNIT_MEMORY_BYTES,
                 gpu_units=None):
    """(workers, why): how many of COUNT units run at once. JOBS (--jobs), else MOJOLEARN_QUALIFY_JOBS,
    else CORES capped by FREE bytes // PER_UNIT and, on a GPU host, by GPU_UNITS (the sum of the GPUs'
    limits, gpu_unit_limits); never more than COUNT, never under 1."""
    env = os.environ if env is None else env
    chosen = jobs or (env.get(QUALIFY_JOBS_ENV) or "").strip()
    if chosen:
        require(str(chosen).isdigit() and int(chosen) >= 1, QUALIFY_JOBS_ENV + " must be a positive integer")
        return max(1, min(int(chosen), count)), ("--jobs %s" % chosen if jobs else "%s=%s" % (QUALIFY_JOBS_ENV, chosen))
    cores = cores or host_cores()
    workers, why = cores, "%d core(s)" % cores
    if free is not None and free // per_unit < workers:
        workers = max(1, int(free // per_unit))
        why += ", capped by %.1f GiB free at %.1f GiB per unit" % (free / 2**30, per_unit / 2**30)
    if gpu_units and gpu_units < workers:
        workers = max(1, gpu_units)
        why += ", capped by %d unit(s) the GPU memory holds" % gpu_units
    return max(1, min(workers, count)), why


def busy_cores_sample(window=5.0):
    """Busy cores of this allocation now: its CPU time over WINDOW seconds (the pod's own cgroup counter,
    cgroup_cpu_seconds; rel-fix-3: it was the host's /proc/stat); elsewhere (macOS) the summed %CPU of every process
    from ps. None when neither can be read."""
    before, start = cgroup_cpu_seconds(), time.monotonic()
    if before is not None:
        time.sleep(window)
        after, wall = cgroup_cpu_seconds(), time.monotonic() - start
        if after is not None and wall > 0:
            return round(max(0.0, after - before) / wall, 1)
        return None
    try:
        listing = subprocess.run(["ps", "-A", "-o", "%cpu="], capture_output=True, text=True, timeout=30).stdout
        return round(sum(float(value) for value in listing.split()) / 100.0, 1)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class BusySampler(threading.Thread):
    """Prints `QUALIFY busy cores=<b> of <total> running=<units> at <s>s` every EVERY seconds."""

    def __init__(self, total, running, *, every=BUSY_EVERY_S, sample=busy_cores_sample, say=print):
        super().__init__(daemon=True)
        self.total, self.running, self.every, self.sample, self.say = total, running, every, sample, say
        self.stopped, self.samples, self.t0 = threading.Event(), [], time.monotonic()

    def run(self):
        while not self.stopped.wait(self.every):
            busy = self.sample()
            at = round(time.monotonic() - self.t0)
            self.samples.append(dict(at_s=at, busy=busy, of=self.total, running=self.running()))
            self.say("QUALIFY busy cores=%s of %d running=%d at %ds" % (busy, self.total, self.running(), at),
                     flush=True)

    def stop(self):
        self.stopped.set()
        self.join(timeout=30)


def run_units(args, selected, *, out, tests, python, env, payload, test_commit, clock=time.monotonic,
              bounded=None, available=None, cores=None, sample=None, admit_poll=5.0, gpus=None,
              gpu_memory_of=None):
    """Run each selected whole file as its own bounded worker (qualify/runs/<stem>/), WORKERS at once
    (unit_workers), heaviest budget first, and write its unit receipt as soon as it ends.

    On a GPU host the units are placed on the GPUS (host_gpus; a list of ids, [] for none), the least
    loaded first, as many to a GPU as its memory holds (gpu_unit_limits: its free memory at the start over
    the per-unit figure, the larger of UNIT_GPU_MEMORY_BYTES and the per-unit use measured in this run; a
    unit starts beside others only while the GPU's free memory now holds one more; GPU_MEMORY_OF(ids), for
    tests, reads {id: (free, total)}), and on a multi-GPU host each unit sees only its GPU. Apple's unified
    memory is bounded by the host-memory rule alone. An explicit --jobs / MOJOLEARN_QUALIFY_JOBS sets the
    count outright and every unit shares the devices.

    A unit's budget is the plan's serial bound (3x its last serial seconds, at least 120 s); while N units
    share its GPU it runs under N x that bound (the run bound and the one-test stall bound both), the most
    N seen while it ran is its receipt's concurrency and the scaled bound its scaled_budget_s. Both are
    clipped to what the outer --timeout leaves when it starts; a unit over its bound, or never started
    because the outer cap ran out, is a FAILED receipt naming the unit. A unit starts only while the free
    memory holds one more unit (the largest peak RSS measured so far, else UNIT_MEMORY_BYTES) or when none
    is running. Returns [{unit, status, seconds, reason}] in SELECTED order."""
    import runtime_qualifier_units as units
    bounded = bounded or run_bounded
    available = available or free_memory_bytes
    plan = json.loads(Path(args.unit_plan).read_text())
    require(plan.get("schema") == units.PLAN_SCHEMA, "not a runtime unit plan")
    planned = {row["unit"]: row for row in plan["units"] if row.get("decision") == "run"}
    require(set(selected) == set(planned), "unit plan and selected files differ")
    units_dir, store = Path(plan["units_dir"]), plan.get("store")
    # heaviest first (longest-processing-time order): the long units start at once, the short ones fill in
    order = sorted(selected, key=lambda name: -int(planned[name]["budget_s"]))
    total = cores or host_cores()
    if gpus is None:
        ids, gpu_why = host_gpus(args.vendor)
    else:
        ids, gpu_why = (list(gpus) or None), "given"
    explicit = bool(getattr(args, "jobs", None) or (os.environ.get(QUALIFY_JOBS_ENV) or "").strip())
    gated = ids is not None and not explicit
    # the GPU memory bound (cuda / hip; Apple's unified memory is the host-memory bound): each GPU's free memory
    # at the start, re-read before every start while units run
    counted = gated and args.vendor in VISIBLE_DEVICES
    read_gpus = gpu_memory_of or (lambda wanted: gpu_memory(args.vendor, wanted))
    cap = units_per_gpu()
    memory0 = read_gpus(ids) if counted else {}
    measured = [0, UNIT_GPU_MEMORY_BYTES]     # the largest measured GPU bytes a unit; the figure last printed
    limits, gpu_plan = gpu_unit_limits(ids, memory0, cap=cap) if counted else ({}, None)
    workers, why = unit_workers(len(order), jobs=getattr(args, "jobs", None), cores=total, free=available(),
                                gpu_units=sum(limits.values()) if counted else None)
    print("QUALIFY units=%d workers=%d of %d core(s) (%s); heaviest first, budget sum %d s; gpus=%s (%s) "
          "units-per-gpu=%s" % (
              len(order), workers, total, why, sum(int(planned[name]["budget_s"]) for name in order),
              len(ids) if ids is not None else 0, gpu_why,
              gpu_plan if counted else ("unified memory, host-memory bound" if gated else
                                        "off (%s)" % ("explicit job count" if ids is not None else "no GPU"))),
          flush=True)
    lock = threading.Lock()
    pending, results, running, peaks, errors = list(order), {}, [0], [], []
    # the units on each GPU now (gated: one slot per GPU id; explicit count on a GPU host: one shared
    # slot; cpu backend: no slot, nothing shared) and the most units each unit has shared its GPU with
    slots = {gpu: [] for gpu in ids} if gated else ({"shared": []} if ids is not None else {})
    sharing = {}
    started = clock()

    def need():
        return max(UNIT_GPU_MEMORY_BYTES, measured[0])

    def limit(gpu):
        """How many units GPU takes now: its start free memory over the per-unit figure (gpu_unit_limits)."""
        if not counted:
            return None
        if gpu not in memory0:
            return limits[gpu]
        n = max(1, int(memory0[gpu][0] // need()))
        return min(n, cap) if cap is not None else n

    def measure(now):
        """Raise the per-unit GPU figure from NOW ({id: (free, total)}): used since the start over the units."""
        for gpu, members in slots.items():
            if members and gpu in now and gpu in memory0:
                each = (memory0[gpu][0] - now[gpu][0]) / len(members)
                measured[0] = max(measured[0], int(each))
        if measured[0] > measured[1] * 1.1:
            measured[1] = measured[0]
            print("QUALIFY unit-gpu-memory measured %.2f GiB a unit (planned %.1f GiB): GPU limits now %s" % (
                measured[0] / 2**30, UNIT_GPU_MEMORY_BYTES / 2**30,
                ", ".join("%s=%d" % (gpu, limit(gpu)) for gpu in sorted(slots))), flush=True)

    def place(now=None):
        """(unit, slot) of the first pending unit (heaviest first) that fits a GPU, else None. NOW: the GPUs'
        memory read just before (counted hosts), a GPU with units on it takes one more only while it holds NEED."""
        if not gated:
            return pending[0], ("shared" if slots else None)
        for gpu in sorted(slots, key=lambda key: len(slots[key])):
            bound = limit(gpu)
            if bound is not None and len(slots[gpu]) >= bound:
                continue
            if slots[gpu] and now and gpu in now and now[gpu][0] < need():
                continue
            return pending[0], gpu
        return None

    def join(name, slot):
        if slot is None:
            sharing[name] = 1
            return
        slots[slot].append(name)
        for member in slots[slot]:
            sharing[member] = max(sharing.get(member, 1), len(slots[slot]))

    def one(name, slot):
        entry = planned[name]
        unit_out = out / units.RUNS_DIR / units.stem(name)
        (unit_out / "work").mkdir(parents=True)
        request = dict(out=str(unit_out), tests=str(tests), payload=payload, test_files=[name],
                       test_commit=test_commit, test_nodes=None, vendor=args.vendor,
                       numeric_mode=args.numeric_mode, generation_device=env["MOJOLEARN_GENERATION_DEVICE"])
        (unit_out / "request.json").write_text(json.dumps(request, indent=2) + "\n")
        with lock:
            remaining = int(args.timeout - (clock() - started))
        serial = int(entry["budget_s"])
        budget = min(serial, remaining)

        def limits():
            """(run bound, one-test bound) now: the serial bounds x the units sharing this unit's GPU."""
            with lock:
                shared = sharing.get(name, 1)
            scaled = min(serial * shared, remaining)
            return scaled, min(args.test_timeout * shared, scaled)
        unit_env = env
        if gated and len(ids) > 1 and args.vendor in VISIBLE_DEVICES:
            unit_env = dict(env, **{VISIBLE_DEVICES[args.vendor]: slot})
        common = dict(unit=name, vendor=plan["vendor"], backend=args.vendor, device=plan["device_class"],
                      budget_s=budget, wheels=plan["wheels"], source_commit=plan["source_commit"],
                      test_commit=test_commit, closure=entry.get("closure"),
                      run=unit_out.relative_to(out.parent).as_posix())
        usage = {}
        if budget < 1:
            receipt = units.unit_receipt(status="failed", seconds=0, scope=None, cases=0, stopped="not-started",
                                         reason=f"unit {name} not started: the whole-run budget of "
                                                f"{args.timeout} s was spent", concurrency=0,
                                         scaled_budget_s=0, **common)
            junit = b"<testsuite/>"
        else:
            with (unit_out / "tests.log").open("wb") as log:
                worker_exit, stop, elapsed = bounded(
                    [str(python), str(out / "controller.py"), "--worker", str(unit_out / "request.json")],
                    cwd=unit_out / "work", env=unit_env, log=log, progress=unit_out / PROGRESS,
                    run_timeout=budget, test_timeout=min(args.test_timeout, budget), usage=usage,
                    limits=limits)
            scaled, _ = limits()
            with lock:
                shared = sharing.get(name, 1)
            installed_path = unit_out / "installed-modules.json"
            installed = json.loads(installed_path.read_text()) if installed_path.is_file() else {}
            junit_path = unit_out / "tests.xml"
            if stop is not None or not junit_path.is_file():
                junit_path = unit_out / PARTIAL_JUNIT
                partial_junit(unit_out / PROGRESS, junit_path, stop and stop["kind"] + " timeout")
            summary = junit_summary(junit_path)
            scope = test_scope_summary(summary, [name], args.vendor, interpreter=installed.get("interpreter"))
            collected = installed.get("whole_file_collection") or []
            whole = exact_node_summary(collected, [c.get("exact_node", "") for c in summary["cases"]])["complete"]
            qualifier = selected_test_status(worker_exit if whole and not installed.get("inventory_errors")
                                             and installed.get("worker_error") is None else 1,
                                             summary, scope, installed_path.is_file())
            status = "failed" if stop is not None else unit_status(qualifier)
            reason = ""
            if stop is not None and stop["kind"] == "run":
                reason = (f"unit {name} over its budget of {scaled} s"
                          + (f" ({serial} s serial x {shared} units sharing its GPU)" if shared > 1 else "")
                          + f" (stopped after {stop['elapsed_s']} s"
                          + ("; clipped by the whole-run budget)" if scaled < serial * shared else ")"))
            elif stop is not None:
                reason = f"unit {name}: one test made no progress for {stop['budget_s']} s"
            elif status == "failed":
                reason = (f"unit {name}: {qualifier}, worker exit {worker_exit}, "
                          f"{len(summary['failures'])} failure(s), whole-file collection "
                          + ("complete" if whole else "incomplete"))
            receipt = units.unit_receipt(status=status, seconds=elapsed, scope=scope["scopes"].get(name),
                                         cases=summary["total"], stopped=stop and stop["kind"], reason=reason,
                                         interpreter=installed.get("interpreter"),
                                         natives=units.natives_of(installed), concurrency=shared,
                                         scaled_budget_s=scaled, **common)
            junit = junit_path.read_bytes()
        receipt = units.put_receipt(units_dir, receipt, junit)
        if store:
            units.store_receipt(store, receipt, junit)
        with lock:
            print("UNIT %s %s %.1fs%s%s" % (name, receipt["status"], receipt["seconds"],
                                            (" shared-gpu=%d" % receipt["concurrency"])
                                            if receipt["concurrency"] > 1 else "",
                                            (" " + receipt["reason"]) if receipt["reason"] else ""), flush=True)
            if usage.get("peak_rss_bytes"):
                peaks.append(usage["peak_rss_bytes"])
                print("QUALIFY unit-memory %s peak_rss_mib=%d" % (name, usage["peak_rss_bytes"] // 2**20),
                      flush=True)
            results[name] = dict(unit=name, status=receipt["status"], seconds=receipt["seconds"],
                                 reason=receipt["reason"])

    def take():
        """The next (unit, slot) to start, or None when none is left (or a unit raised)."""
        while True:
            with lock:
                if not pending or errors:
                    return None
                host_need = max(peaks) if peaks else UNIT_MEMORY_BYTES
                free = available() if running[0] else None
                busy_gpus = counted and any(slots.values())
            # the GPU read (nvidia-smi / rocm-smi) runs outside the lock: the other lanes keep their bookkeeping
            now = read_gpus(ids) if busy_gpus else None
            with lock:
                if not pending or errors:
                    return None
                if counted and now is None and any(slots.values()):
                    continue        # a unit started meanwhile: read the GPUs before placing one beside it
                if now:
                    measure(now)
                picked = place(now) if free is None or free >= host_need else None
                if picked is not None:
                    pending.remove(picked[0])
                    running[0] += 1
                    join(*picked)
                    return picked
            time.sleep(admit_poll)

    def lane():
        while True:
            picked = take()
            if picked is None:
                return
            name, slot = picked
            try:
                one(name, slot)
            except BaseException as error:  # noqa: BLE001 - re-raised on the calling thread below
                with lock:
                    errors.append(error)
            finally:
                with lock:
                    running[0] -= 1
                    if slot is not None:
                        slots[slot].remove(name)

    busy = BusySampler(total, lambda: running[0], **(dict(sample=sample) if sample else {}))
    busy.start()
    lanes = [threading.Thread(target=lane, name="qualify-unit-%d" % k, daemon=True) for k in range(workers)]
    try:
        for thread in lanes:
            thread.start()
        for thread in lanes:
            thread.join()
    finally:
        busy.stop()
    if errors:
        raise errors[0]
    return [results[name] for name in selected]


def freeze_committed_tests(git_root, revision, destination):
    """Freeze test bytes independently of the immutable product/wheel witness.

    Read Git blobs directly: an archive may honor export-ignore, and a working
    checkout may have unrelated or uncommitted tests. Neither is an exact test
    source receipt. This function never imports the tests or changes the checkout.
    """
    require(len(revision) == 40 and set(revision) <= set('0123456789abcdef'),
            'test source must be a full commit SHA')
    actual = subprocess.check_output(['git', '-C', str(git_root), 'rev-parse', '--verify',
                                      revision + '^{commit}'], text=True).strip()
    require(actual == revision, 'test source does not name that commit')
    tree = subprocess.check_output(['git', '-C', str(git_root), 'ls-tree', '-r', '-z',
                                    revision, '--', 'bindings/mojolearn/tests'])
    prefix = 'bindings/mojolearn/tests/'
    rows = []
    for record in tree.split(b'\0'):
        if not record:
            continue
        metadata, raw_name = record.split(b'\t', 1)
        mode, kind, oid = metadata.decode().split()
        name = raw_name.decode()
        require(name.startswith(prefix), 'test source path escapes test tree')
        rel = PurePosixPath(name[len(prefix):])
        require(not rel.is_absolute() and '..' not in rel.parts and '\\' not in str(rel),
                'unsafe committed test path')
        require(kind == 'blob' and mode in ('100644', '100755'), 'test source must contain regular files')
        if '__pycache__' not in rel.parts and rel.suffix != '.pyc':
            rows.append((rel, mode, oid))
    require(rows, 'committed test tree is empty')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    process = subprocess.Popen(['git', '-C', str(git_root), 'cat-file', '--batch'],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    hashes = {}
    try:
        for rel, mode, oid in rows:
            process.stdin.write((oid + '\n').encode()); process.stdin.flush()
            header = process.stdout.readline().decode().strip().split()
            require(len(header) == 3 and header[:2] == [oid, 'blob'], 'missing committed test blob')
            size = int(header[2])
            raw = process.stdout.read(size)
            require(len(raw) == size and process.stdout.read(1) == b'\n'
                    and hashlib.sha1(b'blob %d\0' % size + raw).hexdigest() == oid,
                    'committed test blob differs')
            path = destination / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw); path.chmod(int(mode, 8) & 0o777)
            hashes[rel.as_posix()] = hashlib.sha256(raw).hexdigest()
        process.stdin.close()
        error = process.stderr.read().decode()
        require(process.wait(timeout=30) == 0, 'cannot freeze committed tests: ' + error)
    finally:
        if process.poll() is None:
            process.terminate(); process.wait(timeout=5)
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream and not stream.closed:
                stream.close()
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--test-source-commit", help="separate full committed test revision; defaults to the product source")
    parser.add_argument("--git-root", type=Path, help="authoritative object database for an archived frozen source tree")
    parser.add_argument("--wheel", type=Path, action="append", default=[])
    parser.add_argument("--installed-site", type=Path)
    parser.add_argument("--native-overlay", type=Path)
    parser.add_argument("--native-proof", type=Path, action="append", default=[])
    parser.add_argument("--vendor", choices=("cpu", "metal", "cuda", "hip"), required=True)
    parser.add_argument("--numeric-mode", choices=("identical", "fast"), default="identical")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--test-file", choices=tuple(PUBLIC_TESTS), action="append")
    selection.add_argument("--test-node", action="append",
                           help="Exact registered filename::test[parameter] node; repeat for each case")
    parser.add_argument("--dependency", action="append", default=[])
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=RUN_TIMEOUT_S, help="whole test run budget, seconds")
    parser.add_argument("--test-timeout", type=int, default=TEST_TIMEOUT_S,
                        help="longest one test may run (no test event for this long stops the run), seconds")
    parser.add_argument("--unit-plan", type=Path,
                        help="per-unit mode: the JSON plan tools/release_runtime_installed.py writes (budgets, "
                             "closures, units dir, unit store); --timeout stays the outer cap")
    parser.add_argument("--jobs", type=int,
                        help="per-unit mode: units run at once (default: MOJOLEARN_QUALIFY_JOBS, else the "
                             "host's cores, capped by free memory and by the units the GPU memory holds)")
    args = parser.parse_args()
    require(args.unit_plan is None or not args.test_node, "per-unit mode selects whole files")
    selected = selected_files(args.test_file, args.test_node)
    source, out = args.source_root.resolve(), args.out.resolve()
    git_root = (args.git_root or source).resolve()
    require(not out.exists() and not out.is_relative_to(source), "output must be new and outside source")
    require(bool(args.wheel) != bool(args.installed_site), "supply wheels OR installed-site for Linux assembly")
    require(args.numeric_mode != "fast" or args.vendor == "metal", "fast is Apple only")
    out.mkdir(parents=True)
    report = dict(schema="mojolearn.installed-public-native-audit.v1", source_commit=args.source_commit,
                  test_commit=args.test_source_commit or args.source_commit,
                  vendor=args.vendor, numeric_mode=args.numeric_mode, release_qualified=False,
                  coverage_complete=False, native_source_reuse_qualified=False,
                  scope="Selected public operations only; no private-owner or whole-library qualification",
                  source_root=str(source), controller_sha256=digest(__file__), status="running")
    try:
        wheels = args.wheel
        if wheels:
            retained = out / "input-wheels"; retained.mkdir()
            require(len({p.name for p in wheels}) == len(wheels), "duplicate supplied wheel filename")
            for path in wheels:
                shutil.copyfile(path, retained / path.name)
            wheels = [retained / path.name for path in wheels]
        if args.installed_site:
            require(sys.platform.startswith("linux"), "qualification assembly is Linux only; supply existing Mac wheels")
            command = [args.python, str(source / "bindings/linux/qualification_wheels.py"),
                       "--source-root", str(source), "--source-commit", args.source_commit,
                       "--installed-site", str(args.installed_site.resolve()), "--out", str(out / "wheels")]
            if args.native_overlay:
                command += ["--native-overlay", str(args.native_overlay.resolve())]
            run_command("assemble", command, out, cwd=out)
            manifest = json.loads((out / "wheels/qualification-inputs.json").read_text())
            report["assembly_manifest"] = dict(path=str(out / "wheels/qualification-inputs.json"),
                                               sha256=digest(out / "wheels/qualification-inputs.json"))
            wheels = [Path(row["path"]) for row in manifest["wheels"]]
        payload, report["wheels"] = wheel_inventory(wheels)
        report["package_source_hashes"] = source_match(source, args.source_commit, wheels, payload, git_root)
        report["native_assets"] = {name:row for name,row in payload.items()
                                    if name.startswith("mojolearn/") and name.endswith((".so", ".dylib"))}
        report["supplied_native_proofs"] = [dict(path=str(p.resolve()), sha256=digest(p)) for p in args.native_proof]
        report["native_proof_limit"] = "Proof files are retained, not interpreted as successful build or source equivalence. Review them alongside loaded native hashes."
        proofdir = out / "native-proofs"; proofdir.mkdir()
        for i, path in enumerate(args.native_proof):
            shutil.copyfile(path, proofdir / (str(i) + "-" + path.name))
        tests = out / "frozen-tests"
        tree = subprocess.check_output(["git", "-C", str(git_root), "ls-tree", "-r", "-z", args.source_commit])
        committed = {}
        for row in tree.split(b"\0"):
            if row:
                metadata, name = row.split(b"\t", 1)
                committed[name.decode()] = metadata.split()[2].decode()
        (report["requested_native_source_hashes"],
         report["archive_omitted_historical_native_sources"]) = native_source_inventory(
            source, args.source_commit, committed, git_root)
        report["test_hashes"] = freeze_committed_tests(git_root, report["test_commit"], tests)
        report["test_selection_kind"] = "exact-nodes" if args.test_node else "whole-files"
        report["selected_test_nodes"] = args.test_node
        report["selected_public_scope"] = {name:PUBLIC_TESTS[name] for name in selected}
        report["selected_test_applicability"] = test_applicability(selected, args.vendor)
        dependency_files = (unit_plan_dependency_files(json.loads(Path(args.unit_plan).read_text()), selected)
                            if args.unit_plan else selected)
        report["test_dependencies"] = test_dependencies(dependency_files, args.dependency)
        venv = out / "venv"
        run_command("venv", [args.python, "-m", "venv", str(venv)], out, cwd=out)
        python = venv / "bin/python"
        env = test_environment(os.environ, args.vendor, args.numeric_mode)
        report["test_device_overrides"] = {"MOJOLEARN_GENERATION_DEVICE": env["MOJOLEARN_GENERATION_DEVICE"]}
        run_command("install-wheels", [str(python), "-m", "pip", "install", "--no-deps", "--no-cache-dir"]
                    + [str(Path(p).resolve()) for p in wheels], out, cwd=out, env=env)
        run_command("install-test-dependencies", [str(python), "-m", "pip", "install"]
                    + report["test_dependencies"], out, cwd=out, env=env)
        run_command("pip-freeze", [str(python), "-m", "pip", "freeze", "--all"], out, cwd=out, env=env)
        shutil.copyfile(__file__, out / "controller.py")
        if args.unit_plan:
            # Per-unit mode (tools/runtime_qualifier_units.py): one bounded worker per selected file, one
            # receipt per file written the moment it finishes (qualify/units/ and the unit store).
            report["units"] = run_units(args, selected, out=out, tests=tests, python=python, env=env,
                                        payload=payload, test_commit=report["test_commit"])
            report["test_selection_kind"] = "whole-file-units"
            passing = [u for u in report["units"] if u["status"] in ("passed", "not-applicable")]
            report["status"] = ("selected-tests-passed" if len(passing) == len(report["units"])
                                and any(u["status"] == "passed" for u in report["units"])
                                else "selected-tests-not-applicable" if len(passing) == len(report["units"])
                                and report["units"] else "failed-or-incomplete")
            raise _UnitsDone()
        request = dict(out=str(out), tests=str(tests), payload=payload, test_files=selected,
                       test_commit=report["test_commit"],
                       test_nodes=args.test_node,
                       vendor=args.vendor, numeric_mode=args.numeric_mode,
                       generation_device=env["MOJOLEARN_GENERATION_DEVICE"])
        (out / "request.json").write_text(json.dumps(request, indent=2) + "\n")
        (out / "work").mkdir()
        with (out / "tests.log").open("wb") as log:
            worker_exit, stop, elapsed = run_bounded(
                [str(python), str(out / "controller.py"), "--worker", str(out / "request.json")],
                cwd=out / "work", env=env, log=log, progress=out / PROGRESS,
                run_timeout=args.timeout, test_timeout=args.test_timeout)
        report.update(worker_exit=worker_exit, tests_elapsed_s=elapsed,
                      budgets=dict(run_timeout_s=args.timeout, test_timeout_s=args.test_timeout))
        if stop is not None or not (out / "tests.xml").exists():
            # Stopped (or crashed) before pytest wrote its junit: keep what finished.
            partial = partial_junit(out / PROGRESS, out / PARTIAL_JUNIT, stop and stop["kind"] + " timeout")
            report["partial_tests"] = dict(path=PARTIAL_JUNIT, total=partial["total"], passed=partial["passed"],
                                           failed=len(partial["failures"]), skipped=len(partial["skipped"]))
        if stop is not None:
            report["timed_out"] = stop
            raise TimeoutError("%s timeout after %.0f s (budget %d s); %d tests finished, see %s" % (
                stop["kind"], stop["elapsed_s"], stop["budget_s"], report["partial_tests"]["passed"], PARTIAL_JUNIT))
        receipt_path = out / "installed-modules.json"
        receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
        report["pytest_exit"] = receipt.get("pytest_exit")
        report["interpreter"] = receipt.get("interpreter")
        report["whole_file_collection"] = receipt.get("whole_file_collection")
        report["installed_guard_summary"] = dict(binding_count=len(receipt.get("bindings", [])),
                                                  inventory_errors=receipt.get("inventory_errors", []),
                                                  worker_error=receipt.get("worker_error"))
        if (out / "tests.xml").exists():
            report["tests"] = junit_summary(out / "tests.xml")
        report["installed_guard_receipt"] = str(out / "installed-modules.json")
        tests_summary = report.get("tests", {})
        report["test_scope_summary"] = test_scope_summary(tests_summary, selected, args.vendor, args.test_node,
                                                         interpreter=report.get("interpreter"))
        policy = Path(__file__).with_name("runtime_test_applicability.py")
        shutil.copyfile(policy, out / policy.name)
        report["applicability_policy_sha256"] = digest(policy)
        if args.test_node is None:
            require(exact_node_summary(receipt.get("whole_file_collection") or [],
                    [c.get("exact_node", "") for c in tests_summary.get("cases", [])])["complete"]
                    and receipt.get("whole_file_collection"), "executed JUnit differs from whole-file collection")
        scope = report["test_scope_summary"]
        report["status"] = selected_test_status(worker_exit, tests_summary, scope,
                                               (out / "installed-modules.json").is_file())
    except _UnitsDone:
        pass
    except Exception as error:
        report["status"] = "failed-or-incomplete"
        report["error"] = type(error).__name__ + ": " + str(error)
    finally:
        (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k:report.get(k) for k in ("status", "pytest_exit", "release_qualified")}))
    # An entirely inapplicable selection records honest N/A, never a green
    # qualification with zero applicable public operations.
    return 0 if report["status"] == "selected-tests-passed" else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        raise SystemExit(worker(sys.argv[2]))
    raise SystemExit(main())

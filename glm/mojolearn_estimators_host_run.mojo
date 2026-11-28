# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN pieces of `bindings/_mojolearn_estimators_host.mojo`: the
preprocessing address reads, the typed bodies of the host TruncatedSVD
transform and inverse transform, and the native entry-table publications at
module init. Typed Mojo only, no Python import (tools/python_free_dirs.sh).
The door keeps the argument reads and releases the GIL around each body
exactly where it did before; the bodies are moved unchanged, so the bits are
unchanged (lane rs-metrics-estimators, 2026-11-12). The TruncatedSVD
transform and inverse-transform bodies and the decomposition member
publication moved whole to decomposition/mojolearn_decomp_host_run.mojo with
their entries (lane binding-split-2, 2026-11-28)."""
from core.linear_entry_table import LinearEntryKey, linear_table_publish, LINEAR_TABLE_ESTIMATORS
from core.linear_fit_types import LINEAR_FIT_ABI, LINEAR_FIT_OPERATION_COUNT
from glm.linear_member import linear_member_publish
from glm.logistic_member import logistic_member_publish
from core.linear_svm_member import linear_svm_member_publish
from core.linear_boundary_types import LINEAR_PREDICT_ABI
from glm.host.linear_fit_native import linear_fit_host_v1, LINEAR_FIT_HOST_API
from glm.host.linear_predict_native import linear_predict_host_v1
from glm.host.logistic_native_host import LOGISTIC_HOST_API, qn_host_native_v1
from core.estimators_entry_table import EstimatorsEntryKey, estimators_table_publish, ESTIMATORS_TABLE_QN
from core.hostptr import f32_ptr, read_f32
from checks.numerics import GLOBAL_NUMERIC_MODE


def _pp_load(addr: Int, n: Int) raises -> List[Float32]:
    if addr == 0:
        raise Error("preprocessing: null Float32 pointer")
    return read_f32(addr, max(0, n))


def _pp_out(addr: Int) raises -> MutPointer[Float32, MutUntrackedOrigin]:
    if addr == 0:
        raise Error("preprocessing: null Float32 pointer")
    return f32_ptr(addr)


def _publish_linear_entry_table() raises:
    # Native publication only; the existing capsule ABI remains for clients
    # not yet converted. The original descriptor owner has image lifetime.
    var api = LINEAR_FIT_HOST_API.get_or_create_ptr()
    var key = LinearEntryKey(GLOBAL_NUMERIC_MODE, 0)
    linear_table_publish[LINEAR_TABLE_ESTIMATORS](key,
        Int(api[].entries.unsafe_ptr()), [String(LINEAR_FIT_ABI), String(LINEAR_PREDICT_ABI)], [LINEAR_FIT_OPERATION_COUNT, 1], [linear_fit_host_v1, linear_predict_host_v1])
    # The family's member entry (core/member_abi.mojo): Ridge and
    # LinearRegression run as members of a meta-estimator through it.
    linear_member_publish(key.mode, key.vendor, Int(api[].entries.unsafe_ptr()))
    # Lane binding-split-2: the PCA and TruncatedSVD member publication moved with
    # their entries to decomposition/mojolearn_decomp_host_run.mojo
    # `_publish_decomposition_member` (bindings/_mojolearn_decomp_host.mojo's init).


def _publish_estimators_qn_table() raises:
    # The CPU column of the estimators QN table
    # (core/estimators_entry_table.mojo): QNRegressor's owner calls it; the
    # `qn_fit` Python export it replaced is deleted (no caller).
    var api = LOGISTIC_HOST_API.get_or_create_ptr()
    estimators_table_publish[ESTIMATORS_TABLE_QN](EstimatorsEntryKey(Int(GLOBAL_NUMERIC_MODE), 0),
        Int(api[].entries.unsafe_ptr()), qn_host_native_v1)
    # LogisticRegression's member entry (glm/logistic_member.mojo).
    logistic_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(api[].entries.unsafe_ptr()))
    # LinearSVC / LinearSVR's member entry (core/linear_svm_member.mojo; its driver comes from the route).
    linear_svm_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(api[].entries.unsafe_ptr()))

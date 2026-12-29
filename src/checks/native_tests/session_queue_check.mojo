# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH FAMILIES RUN ON THE SESSION'S QUEUE (lane w905; core/session_queue.mojo): a function reads a session's tensor
where it lies only on the queue that wrote it. A family on another queue reads the tensor before it is written on NVIDIA
and AMD whenever the writer is still running, which no comparison of answers shows every time, so the queue itself is
compared here: `ctx_cache_key` (core/ctx_key.mojo) is one number for every copy of one context and another number for
another context of the same GPU.

  1. The process context of every listed slot is the session's context.
  2. A slot that is not listed keeps a context of its own (else case 1 would hold whatever the listing says): a slot of this
     check's, and the core's (KMeans' fold rows, auto-ARIMA, the dummy estimators).
  3. A listed slot's name is of this library's numeric mode: a fast and an identical library of one process never share one.

FAULT ARMS: core/sabotage/w905_slot_unlisted.patch (scipy.fft's slot taken off the listing),
core/sabotage/w999_scaler_slot_unlisted.patch (the scalers') and core/sabotage/w1103b_svm_slot_unlisted.patch (the kernel
SVMs'): case 1 FAILS on every GPU.

RUN OWED: `bash tools/ops/native_testsuite.sh one gpu session_queue_check`."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.core_devctx_slot import CORE_DEVCTX_SLOT
from core.ctx_key import ctx_cache_key
from core.neural_context import process_ctx
from core.science_ctx_slots import (
    BAYES_DIAG_CTX_SLOT, CAUSAL_CTX_SLOT, CHEM_CTX_SLOT, CLUSTER_FN_CTX_SLOT, CONFORMAL_CTX_SLOT, ECG_CTX_SLOT, GEOSTAT_CTX_SLOT,
    LINEXT_CTX_SLOT, MCRISK_CTX_SLOT, NEURALOPS_CTX_SLOT, PMX_CTX_SLOT, PORTFOLIO_CTX_SLOT, RESAMPLE_CTX_SLOT,
    SURVIVAL_FN_CTX_SLOT, TRAINING_CTX_SLOT, TSA_CTX_SLOT,
)
from core.session_context import sequence_ctx
from core.session_queue import (
    ARRAY_CUM_CTX_SLOT, ASTRO_CTX_SLOT, DISTANCE_CTX_SLOT, FFT_CTX_SLOT, GP_CTX_SLOT, IMAGE_CTX_SLOT, OPTIMIZE_CTX_SLOT,
    PKPD_EXPM_CTX_SLOT, PREPROCESSING_CTX_SLOT, SIGNAL_CTX_SLOT, SPECIAL_FN_CTX_SLOT, SPECIAL_LSE_CTX_SLOT,
    SPECIAL_TABLES_CTX_SLOT, SVM_CTX_SLOT, XDECOMP_CTX_SLOT,
)
from core.structured_context import STRUCTURED_CTX_SLOT
from x_prep.store_slot import x_prep_ctx

#: a slot name only this check uses, listed nowhere
comptime _OTHER_CTX: StaticString = "MojolearnSessionQueueCheckContextV3"


def _listed[name: StaticString](session: Int) raises:
    """Cases 1 and 3 for one slot."""
    require(ctx_cache_key(process_ctx[name]()) == session, "the context of " + String(name) + " is not the session's")
    var identical = String(name).find("Identical") != -1
    require(identical == (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL), String(name) + " is not a name of this numeric mode")


def test_every_lending_family_is_on_the_sessions_queue() raises:
    var session = ctx_cache_key(sequence_ctx())
    _listed[STRUCTURED_CTX_SLOT](session)
    _listed[DISTANCE_CTX_SLOT](session)
    _listed[IMAGE_CTX_SLOT](session)
    _listed[ARRAY_CUM_CTX_SLOT](session)
    _listed[ASTRO_CTX_SLOT](session)
    _listed[SPECIAL_TABLES_CTX_SLOT](session)
    _listed[SPECIAL_FN_CTX_SLOT](session)
    _listed[SPECIAL_LSE_CTX_SLOT](session)
    _listed[FFT_CTX_SLOT](session)
    _listed[SIGNAL_CTX_SLOT](session)
    _listed[XDECOMP_CTX_SLOT](session)
    _listed[PKPD_EXPM_CTX_SLOT](session)
    _listed[OPTIMIZE_CTX_SLOT](session)
    _listed[PREPROCESSING_CTX_SLOT](session)
    _listed[SVM_CTX_SLOT](session)
    _listed[GP_CTX_SLOT](session)
    _listed[MCRISK_CTX_SLOT](session)
    _listed[PORTFOLIO_CTX_SLOT](session)
    _listed[NEURALOPS_CTX_SLOT](session)
    _listed[CLUSTER_FN_CTX_SLOT](session)
    _listed[GEOSTAT_CTX_SLOT](session)
    _listed[ECG_CTX_SLOT](session)
    _listed[TSA_CTX_SLOT](session)
    _listed[BAYES_DIAG_CTX_SLOT](session)
    _listed[CAUSAL_CTX_SLOT](session)
    _listed[RESAMPLE_CTX_SLOT](session)
    _listed[CHEM_CTX_SLOT](session)
    _listed[LINEXT_CTX_SLOT](session)
    _listed[TRAINING_CTX_SLOT](session)
    _listed[PMX_CTX_SLOT](session)
    _listed[SURVIVAL_FN_CTX_SLOT](session)
    _listed[CONFORMAL_CTX_SLOT](session)
    require(ctx_cache_key(x_prep_ctx()) == session, "the context of the x_prep programs is not the session's")


def test_another_slot_keeps_its_own_queue() raises:
    var session = ctx_cache_key(sequence_ctx())
    var other = ctx_cache_key(process_ctx[_OTHER_CTX]())
    require(other != session, "a slot that is not listed has the session's context")
    require(ctx_cache_key(process_ctx[_OTHER_CTX]()) == other, "a slot's context changed between two calls")
    # lane w905a: the estimators on the core's slot read no lent array, so they never wait for a session's queued work
    require(ctx_cache_key(process_ctx[CORE_DEVCTX_SLOT]()) != session, "the core's slot has the session's context")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCIENTIFIC FAMILIES' DEVICE CONTEXTS THAT ARE THE SESSION'S ONE (lane w913, 2026-12-25), a leaf: the slot names
(core/neural_context.mojo `process_ctx`) of the families whose functions read a session's tensor where it lies.
core/session_queue.mojo `on_session_queue`, the one list of such slots, takes `on_science_queue` from here; a family's
context function asserts at compile time that its slot is on that list, so a name missing there does not compile. No
state; every compare is made at compile time."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

#: the closed forms, paths and risk measures (mcrisk/device_run.mojo)
comptime MCRISK_CTX_SLOT: StaticString = ("MojolearnMcriskContextIdenticalV3"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnMcriskContextFastV3")
#: the portfolios (portfolio/device.mojo)
comptime PORTFOLIO_CTX_SLOT: StaticString = ("MojolearnPortfolioContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnPortfolioContextFastV1")

#: the graph convolutions, the spectral convolutions and DeepONet (neuralops/device/no_device.mojo)
comptime NEURALOPS_CTX_SLOT: StaticString = ("MojolearnXNeuralopsContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXNeuralopsContextFastV1")

#: the FUNCTIONS of cluster, cluster.vq and cluster.hierarchy (x_cluster/device_ops.mojo `x_cluster_fn_ctx`; lane w913b): a
#: name of theirs, beside the context of the cluster estimators, which read no lent array
comptime CLUSTER_FN_CTX_SLOT: StaticString = ("MojolearnClusterFnContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnClusterFnContextFastV1")

#: variograms and kriging (geostat/device.mojo; lane w923)
comptime GEOSTAT_CTX_SLOT: StaticString = ("MojolearnGeostatContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnGeostatContextFastV1")

#: the ECG beat functions (ecg/qrs_device.mojo; lane w923)
comptime ECG_CTX_SLOT: StaticString = ("MojolearnBiomedEcgContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnBiomedEcgContextFastV1")

#: kpss_test and select_d (tsa/estimator.mojo, tsa/tsa_store.mojo): a name of these two functions' own. HoltWinters, which
#: reads no lent array, keeps the name they shared (holtwinters/estimator.mojo), so it never waits for a session's work
#: (core/session_queue.mojo WITH A SESSION'S WORK STILL QUEUED; lane w923a)
comptime TSA_CTX_SLOT: StaticString = ("MojolearnTsaStationarityContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnTsaStationarityContextFastV1")

#: the convergence diagnostics (bayes/diag_device.mojo): a name of their own. The samplers read no lent array and keep theirs
#: (bayes/device.mojo; lane w923a)
comptime BAYES_DIAG_CTX_SLOT: StaticString = ("MojolearnXBayesDiagContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXBayesDiagContextFastV1")

#: the propensity, overlap and uplift functions and the causal estimators (causal/device.mojo; lane w923), whose one run and
#: its operations they share
comptime CAUSAL_CTX_SLOT: StaticString = ("MojolearnXCausalContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXCausalContextFastV1")

#: resampling and shuffling (resample/estimator.mojo, resample/resample_store.mojo; lane w923)
comptime RESAMPLE_CTX_SLOT: StaticString = ("MojolearnResampleContextIdenticalV3"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnResampleContextFastV3")

#: molecules and their fingerprints (chem/chem_dev.mojo; lane w923)
comptime CHEM_CTX_SLOT: StaticString = ("MojolearnChemContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnChemContextFastV1")

#: the pursuits and the robust linear models (x_linear/linext_device.mojo; lane w923; the x_linear family's other runs ask
#: for the session's context itself, x_linear/device.mojo `linear_ctx`)
comptime LINEXT_CTX_SLOT: StaticString = ("MojolearnLinExtContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnLinExtContextFastV1")

#: the training primitives, the layer functions, the ordered folds and the optimizers (training/; lane w923): one name,
#: because a resident training buffer (training/dev_tensors.mojo) belongs to this context and passes between them
comptime TRAINING_CTX_SLOT: StaticString = ("MojolearnNeuralTrainingContextIdenticalV3"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnNeuralTrainingContextFastV3")

#: the visual predictive check and the prediction distribution errors (pmx/device.mojo; lane w923a: one name a mode, it was
#: one name for both, core/session_queue.mojo ONE NAME A MODE). pharmadev/ asks for the session's context itself
#: (pharmadev/pharmadev_device_run.mojo)
comptime PMX_CTX_SLOT: StaticString = ("MojolearnPmxContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnPmxContextFastV1")

#: the survival FUNCTIONS (survival/: the log-rank tests, the metrics, the elastic-net path, the time-varying functions; lane
#: w928): lane w911 had put them on the core's slot, which lane w905a then took off the session's queue. The fits, the
#: predictions and the residuals of the estimators read no lent array and stay on the core's (survival_device.mojo
#: SURV_DEVCTX_SLOT)
comptime SURVIVAL_FN_CTX_SLOT: StaticString = ("MojolearnSurvivalFnContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnSurvivalFnContextFastV1")

#: the conformal functions and estimators (conformal/device.mojo; lane w928, for the same reason), whose one run they share
comptime CONFORMAL_CTX_SLOT: StaticString = ("MojolearnXConformalContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXConformalContextFastV1")


def on_science_queue(name: StaticString) -> Bool:
    """Whether the process context `name` is one of this file's (module note). Evaluated at compile time."""
    return (name == MCRISK_CTX_SLOT or name == PORTFOLIO_CTX_SLOT or name == NEURALOPS_CTX_SLOT
            or name == CLUSTER_FN_CTX_SLOT or name == GEOSTAT_CTX_SLOT or name == ECG_CTX_SLOT or name == TSA_CTX_SLOT
            or name == BAYES_DIAG_CTX_SLOT or name == CAUSAL_CTX_SLOT or name == RESAMPLE_CTX_SLOT
            or name == CHEM_CTX_SLOT or name == LINEXT_CTX_SLOT or name == TRAINING_CTX_SLOT or name == PMX_CTX_SLOT
            or name == SURVIVAL_FN_CTX_SLOT or name == CONFORMAL_CTX_SLOT)

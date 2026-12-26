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

#: variograms and kriging (geostat/device.mojo; lane w923)
comptime GEOSTAT_CTX_SLOT: StaticString = ("MojolearnGeostatContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnGeostatContextFastV1")

#: the ECG beat functions (ecg/qrs_device.mojo; lane w923)
comptime ECG_CTX_SLOT: StaticString = ("MojolearnBiomedEcgContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnBiomedEcgContextFastV1")

#: the stationarity tests (tsa/estimator.mojo, tsa/tsa_store.mojo; holtwinters/ spells the same name; lane w923)
comptime TSA_CTX_SLOT: StaticString = ("MojolearnTsaContextIdenticalV3"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnTsaContextFastV3")

#: the samplers and the convergence diagnostics (bayes/device.mojo, bayes/diag_device.mojo; lane w923)
comptime BAYES_CTX_SLOT: StaticString = ("MojolearnXBayesContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXBayesContextFastV1")

#: the propensity, overlap and uplift functions and the causal estimators (causal/device.mojo; lane w923)
comptime CAUSAL_CTX_SLOT: StaticString = ("MojolearnXCausalContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXCausalContextFastV1")

#: resampling and shuffling (resample/estimator.mojo, resample/resample_store.mojo; lane w923)
comptime RESAMPLE_CTX_SLOT: StaticString = ("MojolearnResampleContextIdenticalV3"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnResampleContextFastV3")

#: molecules and their fingerprints (chem/chem_dev.mojo; lane w923)
comptime CHEM_CTX_SLOT: StaticString = ("MojolearnChemContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnChemContextFastV1")

#: the pursuits and the robust linear models (x_linear/linext_device.mojo; lane w923; the x_linear family's other runs hold
#: a copy of the session's context themselves, x_linear/device.mojo `linear_ctx`)
comptime LINEXT_CTX_SLOT: StaticString = ("MojolearnLinExtContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnLinExtContextFastV1")

#: the training primitives, the layer functions and the optimizers (training/; lane w923)
comptime TRAINING_CTX_SLOT: StaticString = ("MojolearnNeuralTrainingContextIdenticalV3"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnNeuralTrainingContextFastV3")

#: the visual predictive check and the prediction distribution errors (pmx/device.mojo; one name for both modes, as it was;
#: lane w923). pharmadev/ holds a copy of the session's context itself (pharmadev/pharmadev_device_run.mojo)
comptime PMX_CTX_SLOT: StaticString = "MojolearnPmxContextV1"


def on_science_queue(name: StaticString) -> Bool:
    """Whether the process context `name` is one of this file's (module note). Evaluated at compile time."""
    return (name == MCRISK_CTX_SLOT or name == PORTFOLIO_CTX_SLOT or name == NEURALOPS_CTX_SLOT
            or name == GEOSTAT_CTX_SLOT or name == ECG_CTX_SLOT or name == TSA_CTX_SLOT or name == BAYES_CTX_SLOT
            or name == CAUSAL_CTX_SLOT or name == RESAMPLE_CTX_SLOT or name == CHEM_CTX_SLOT
            or name == LINEXT_CTX_SLOT or name == TRAINING_CTX_SLOT or name == PMX_CTX_SLOT)

# SPDX-License-Identifier: Apache-2.0
"""The neighbors family's rows of the class-name tables: the digest fields
(`_digest_fields`, which holds the mechanism and says what each table means)
and the validation sets (`_sk_validate`), for the k-NN estimators of
`neighbors` and the classes of the neighbors expansion (`_neighbors_*`).
Entered once, at the import of the first of `_neighbors_common` and
`neighbors`, before either defines a class; moved verbatim from those two
files (lane py-algo-a3, 2026-11-28). OneClassSVM and KernelPCA, built on
`_neighbors_common` but of the kernel and decomposition families, keep their
rows where they were."""
from . import _digest_fields, _sk_validate

EXTRA_BY_NAME = {
    # neighbors, outliers, kernel maps, semi-supervised, sparse GP (bindings/neighbors_*_native_door.mojo).
    "LocalOutlierFactor": ("_fit_X", "_fit_dist", "_lrd"),
    "NearestCentroid": ("_codes_classes",),
    # k-NN outside its save format (string class labels; bindings/neighbors_*_native_door.mojo)
    "NearestNeighbors": ("_index",),
    "KNeighborsClassifier": ("_index", "_y_cols", "_label_names", "_classes_list"),
    "KNeighborsRegressor": ("_index", "_y_cols"),
    "KNNImputer": ("_fit_X", "_valid", "_miss_cols"),
    "SkewedChi2Sampler": ("_random_weights",),
    "_LabelPropagationBase": ("_classical_raw_graph",),
    "SVGP": ("_alpha", "_C"),
}

PARAMS_BY_NAME = {
    # stateless transformers: fit records the input width only
    "AdditiveChi2Sampler": ("sample_steps", "sample_interval"),
    # kernel maps whose transform scales the input by these (the fitted hashes / weights do not carry them)
    "PolynomialCountSketch": ("gamma", "degree", "coef0"),
    "SkewedChi2Sampler": ("skewedness",),
    # label propagation: predict builds the kernel between new points and the fitted ones
    "_LabelPropagationBase": ("kernel", "gamma", "n_neighbors"),
    # predict / decision_function / score_samples exist only with novelty=True
    "LocalOutlierFactor": ("novelty",),
    # k-NN: hashed by its save schema; these are for a fitted model the file does not carry (string class
    # labels), which is hashed by rule 3 with the private index and labels of EXTRA_BY_NAME
    "NearestNeighbors": ("n_neighbors", "radius", "metric", "p", "algorithm"),
    "KNeighborsClassifier": ("n_neighbors", "weights", "metric", "p", "algorithm"),
    "KNeighborsRegressor": ("n_neighbors", "weights", "metric", "p", "algorithm"),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME, PARAMS_BY_NAME=PARAMS_BY_NAME)
# `input_tags.sparse = True` (an exact densifying copy), the X finiteness scan here before fit, predict and
# transform, and the scan on the fit too for the fits that take a non-finite X (`_sk_validate`)
_sk_validate.rows(accepts_sparse="""
AdditiveChi2Sampler KNNImputer KNeighborsClassifier KNeighborsRegressor LocalOutlierFactor NearestCentroid
NearestNeighbors PolynomialCountSketch SkewedChi2Sampler
""".split(), scans_x_here="""
AdditiveChi2Sampler KNeighborsClassifier KNeighborsRegressor LocalOutlierFactor NearestCentroid
NearestNeighbors PolynomialCountSketch SkewedChi2Sampler
""".split(), scans_x_at_fit="LabelPropagation LabelSpreading".split())

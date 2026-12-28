# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP's OUTPUT METRIC, THE WORDS (`output_metric`, `output_metric_kwds`): the codes of the embedding space's distances,
the names umap-learn 0.6.1 gives them (its table of distances with gradients; read for behaviour only), what each one
needs, and the one struct a fit carries them in. A leaf: no device, no pointer, no kernel. The arithmetic is
umap/output_metric_cells.mojo; the constructor's reading of the two parameters is umap/manifold_schema.mojo.

Code 0, the euclidean distance, is the layout every fit without the parameter runs, and no statement of this file's
readers is reached by it past one compare a fit."""
from std.math import isfinite

comptime OM_EUCLIDEAN = 0
comptime OM_MANHATTAN = 1
comptime OM_CHEBYSHEV = 2
comptime OM_MINKOWSKI = 3
comptime OM_SEUCLIDEAN = 4
comptime OM_WMINKOWSKI = 5
comptime OM_MAHALANOBIS = 6
comptime OM_CANBERRA = 7
comptime OM_COSINE = 8
comptime OM_CORRELATION = 9
comptime OM_HELLINGER = 10
comptime OM_SOFTMAX_HELLINGER = 11
comptime OM_HAVERSINE = 12
comptime OM_BRAYCURTIS = 13
comptime OM_SYMMETRIC_KL = 14
comptime OM_SPHERICAL_ENERGY = 15
comptime OM_DIAGONAL_ENERGY = 16
comptime OM_GAUSSIAN_ENERGY = 17
comptime OM_HYPERBOLOID = 18
#: one past the last code
comptime OM_COUNT = 19

#: umap-learn's defaults of the two scalar keywords: minkowski's exponent, and the number symmetric_kl adds
comptime OM_DEFAULT_P = 2.0
comptime OM_DEFAULT_Z = 1.0e-11


def om_name(code: Int) -> String:
    """The metric's name (its first spelling). "" for no code."""
    var names: List[String] = [
        "euclidean", "manhattan", "chebyshev", "minkowski", "seuclidean", "wminkowski", "mahalanobis", "canberra",
        "cosine", "correlation", "hellinger", "softmax_hellinger", "haversine", "braycurtis", "symmetric_kl",
        "spherical_gaussian_energy", "diagonal_gaussian_energy", "gaussian_energy", "hyperboloid",
    ]
    if code < 0 or code >= len(names):
        return String("")
    return names[code].copy()


def om_code(name: String) -> Int:
    """The code of a name umap-learn's table holds (its other spellings included), -1 for any other."""
    if name == "l2":
        return OM_EUCLIDEAN
    if name == "l1" or name == "taxicab":
        return OM_MANHATTAN
    if name == "linfinity" or name == "linfty" or name == "linf":
        return OM_CHEBYSHEV
    if name == "standardised_euclidean":
        return OM_SEUCLIDEAN
    if name == "weighted_minkowski":
        return OM_WMINKOWSKI
    for code in range(OM_COUNT):  # small-loop(the nineteen names, once per construction)
        if name == om_name(code):
            return code
    return -1


def om_components(code: Int) -> Int:
    """The one n_components the metric is defined for, 0 when it takes any."""
    if code == OM_HAVERSINE:
        return 2
    if code == OM_SPHERICAL_ENERGY:
        return 3
    if code == OM_DIAGONAL_ENERGY:
        return 4
    if code == OM_GAUSSIAN_ENERGY:
        return 5
    return 0


def om_components_refusal(code: Int, n_components: Int) -> String:
    """umap-learn's words for a metric of another number of components; "" when it takes this one."""
    var needed = om_components(code)
    if needed == 0 or needed == n_components:
        return String("")
    if code == OM_HAVERSINE:
        return String("ValueError: haversine is only defined for 2 dimensional data")
    return "ValueError: output_metric '" + om_name(code) + "' requires n_components=" + String(needed)


def om_keyword(code: Int) -> String:
    """The keyword that holds one value a component (`sigma`, `w`) or a pair of components (`vinv`), "" for none."""
    if code == OM_SEUCLIDEAN:
        return String("sigma")
    if code == OM_WMINKOWSKI:
        return String("w")
    if code == OM_MAHALANOBIS:
        return String("vinv")
    return String("")


def om_scalar_keyword(code: Int) -> String:
    """The keyword that holds one number: `p` or `z`, "" for none."""
    if code == OM_MINKOWSKI or code == OM_WMINKOWSKI:
        return String("p")
    if code == OM_SYMMETRIC_KL:
        return String("z")
    return String("")


def om_values_count(code: Int, n_components: Int) -> Int:
    """How many values `om_keyword` holds for an embedding of n_components columns."""
    if code == OM_MAHALANOBIS:
        return n_components * n_components
    if code == OM_SEUCLIDEAN or code == OM_WMINKOWSKI:
        return n_components
    return 0


@fieldwise_init
struct UmapOutput(Copyable, Movable):
    """THE OUTPUT METRIC OF ONE FIT OR TRANSFORM: its code, its scalar keyword (minkowski's p, symmetric_kl's z, else 0)
    and its values (one a component, or the matrix row by row)."""
    var code: Int
    var arg: Float32
    var values: List[Float32]

    @staticmethod
    def none() -> UmapOutput:
        return UmapOutput(OM_EUCLIDEAN, Float32(0.0), List[Float32]())

    def even(mut self, n_components: Int):
        """mahalanobis' matrix V as its symmetric part (V + V') / 2: e' V e is the same number, and its gradient in e is
        (V + V') e / (2 d), which the layout then reads as one product. A symmetric matrix is left as it is. Once per
        request, on the host of both columns."""
        if self.code != OM_MAHALANOBIS:
            return
        for i in range(n_components):  # small-loop(the metric's own values, at most 32 x 32)
            for j in range(i):
                var mean = Float32(0.5 * (Float64(self.values[i * n_components + j])
                                          + Float64(self.values[j * n_components + i])))
                self.values[i * n_components + j] = mean
                self.values[j * n_components + i] = mean

    def root(self) -> Float32:
        """1 / p, the exponent of a minkowski sum (0 for a metric without p). Once per layout, on the host."""
        if om_scalar_keyword(self.code) != "p":
            return Float32(0.0)
        return Float32(1.0 / Float64(self.arg))

    def slope(self) -> Float32:
        """(1 - p) / p, the exponent of the sum in a minkowski gradient (0 for a metric without p)."""
        if om_scalar_keyword(self.code) != "p":
            return Float32(0.0)
        return Float32((1.0 - Float64(self.arg)) / Float64(self.arg))

    def check(self, n_components: Int) raises:
        """The words of a request, once per fit: a known code, the metric's number of components, its values."""
        if self.code < 0 or self.code >= OM_COUNT:
            raise Error("ValueError: output_metric is neither callable nor a recognised string")
        var refusal = om_components_refusal(self.code, n_components)
        if refusal.byte_length() > 0:
            raise Error(refusal)
        if len(self.values) != om_values_count(self.code, n_components):
            raise Error("ValueError: output_metric '" + om_name(self.code) + "' reads "
                + String(om_values_count(self.code, n_components)) + " values, got " + String(len(self.values)))
        if not isfinite(self.arg) or self.arg < Float32(0.0) or (
                om_scalar_keyword(self.code) == "p" and not (self.arg > Float32(0.0))):
            raise Error("ValueError: output_metric '" + om_name(self.code) + "' keyword is out of range")
        for k in range(len(self.values)):  # small-loop(the metric's own values, once per fit)
            if not isfinite(self.values[k]):
                raise Error("ValueError: output_metric '" + om_name(self.code) + "' values must be finite")

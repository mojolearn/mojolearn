# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE CALL of a function of scipy.optimize.elementwise as its column runs it, a leaf (lane w1235): the program's plan in the
call's word W, the caller's arrays and how they broadcast, the settings, and where the answers go. Made by
optimize/elementwise_entry.mojo; read by elementwise_host.mojo and elementwise_device.mojo."""
from optimize.elementwise_words import EG_AXES
from optimize.points_asked_plan import PointsPlace


@fieldwise_init
struct ElementSource(Copyable, Movable):
    """An array of the caller: its address, a device one where it was lent (`there`), its numbers, whether they are
    float64, and the word of an element's inputs it gives."""

    var address: Int
    var count: Int
    var wide: Bool
    var there: Bool
    var word: Int


struct ElementCall[W: DType](Movable):
    var plan: List[Scalar[Self.W]]
    var slots: Int              # the words of one evaluation
    var work: Int               # the operations of one evaluation
    var args: Int               # the program's inputs after x
    var elements: Int
    var stride: Int             # the words of an element's inputs
    var sources: List[ElementSource]
    var geometry: List[Int64]   # elementwise_words.mojo EG_*
    # a search
    var kind: Int
    var given: Int              # bit k: the solver's own array k was given
    var limit: Int              # maxiter
    var settings: List[Scalar[Self.W]]  # ET_*
    # a gradient
    var minimum: Bool
    var valued: Bool            # a gradient in f(x) was given
    # where the answers go: device addresses where `there`
    var there: Bool
    var found: Int
    var value: Int
    var bracket: Int
    var values: Int             # f at the bracket's points
    var status: Int
    var nit: Int
    var nfev: Int
    var success: Int
    var pulled: Int             # the gradient: args x elements
    # a program that calls functions of the library (one place; none for any other), and the public function's name for a refusal
    var asked: List[PointsPlace]
    var where: String

    def __init__(out self, var plan: List[Scalar[Self.W]], slots: Int, work: Int, args: Int, stride: Int, shape: List[Int]):
        self.plan = plan^
        self.slots = slots
        self.work = work
        self.args = args
        self.stride = stride
        self.sources = List[ElementSource]()
        self.geometry = List[Int64](capacity=1 + EG_AXES)
        self.geometry.append(Int64(len(shape)))
        var elements = 1
        for k in range(EG_AXES):  # small-loop(the axes)
            var extent = shape[k] if k < len(shape) else 1
            self.geometry.append(Int64(extent))
            elements *= extent
        self.elements = elements
        self.kind = 0
        self.given = 0
        self.limit = 0
        self.settings = List[Scalar[Self.W]]()
        self.minimum = False
        self.valued = False
        self.there = False
        self.found = 0
        self.value = 0
        self.bracket = 0
        self.values = 0
        self.status = 0
        self.nit = 0
        self.nfev = 0
        self.success = 0
        self.pulled = 0
        self.asked = List[PointsPlace]()
        self.where = String("")

    def source(mut self, var own: ElementSource, strides: List[Int]):
        """One more array, and its strides along the answer's axes (0 where it repeats)."""
        for k in range(EG_AXES):  # small-loop(the axes)
            self.geometry.append(Int64(strides[k] if k < len(strides) else 0))
        self.sources.append(own^)

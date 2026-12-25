# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SAVED PROGRAM RUN OVER AN ARRAY: THE REQUEST (lane w864, 2026-12-25): what scipy.ndimage's functions of a caller's function
(image/ndi_program_entry.mojo) ask of the optimizers' unit, which has the program evaluator (optimize/program_over.mojo), once
a call through optimize/seam_program_points.mojo. A leaf: no import, no state.

THE TABLE OF A WINDOW (`PT_*`; integers, but for the constant's float64 bits), formed once a call by the asker:
  the array's rank, the elements a window keeps, the constant that continues the array
  for each axis PT_AXIS_WORDS words: the windows along it, its length, its step, how far a window reaches before its first
    element's place, and the place in the table of the axis's EDGE
  for each kept element its place in the window, one word an axis
  the edges: what an axis reads before its first element (as many words as the window reaches there), then after its last: the
    element's offset along the axis (its index times the step), or PT_OUTSIDE where the constant stands
so the asker alone knows the boundary modes, and no table is longer than a window."""

comptime PT_RANK = 0
comptime PT_KEPT = 1
comptime PT_CONSTANT = 2
comptime PT_HEAD = 3
comptime PT_UNITS = 0
comptime PT_LENGTH = 1
comptime PT_STEP = 2
comptime PT_LEAD = 3
comptime PT_EDGE = 4
comptime PT_AXIS_WORDS = 5
comptime PT_OUTSIDE = -1
#: the most axes of an array (image/ndi_body.mojo NDI_MAX_RANK)
comptime PT_MAX_RANK = 8

# ---- what is asked
comptime PROGRAM_WINDOWS = 0  # the program of each window's elements: `units` rows of its answers
comptime PROGRAM_PLACES = 1   # the program of each place of an array of lengths `table`: `wanted` answers, each a column of `units`
comptime PROGRAM_LINES = 2    # the program of each line continued past its ends: as many answers as the line has elements
comptime PROGRAM_ARRAYS = 3   # the program of the whole array and an axis: an array, summed over `axes`
comptime PROGRAM_GROUPS = 4   # the program of each group's elements, however many: one answer each


struct ProgramRequest(Movable):
    """One call. `x`, `places`: the addresses of float64 words the asker holds to the call's end."""
    var what: Int
    var handle: Int       # the UserObjective
    var name: String      # its parameter's name, and the public function's, for a refusal
    var where: String
    var x: Int            # the array's `count` words
    var count: Int
    var units: Int        # the windows, places or lines
    var table: List[Int]
    var args: List[Float64]  # the numbers after the program's own inputs
    var one: Bool         # WINDOWS: the program answers one value
    var most: Int         # WINDOWS: the most windows held at once (0: as many as the memory rule of a launch gives)
    var wanted: Int       # PLACES: the answers of a place
    var step: Int         # LINES: the step of the lines' axis
    var axes: List[Int]   # ARRAYS: the axes, each with its boundary mode's number, and the modes' constant
    var modes: List[Int]
    var constant: Float64
    var stated: Bool      # ARRAYS: a mode or a constant was given that a program must read
    var places: Int       # GROUPS: the elements' positions as float64 words (0: not passed)
    var first: List[Int]  # GROUPS: each group's first element, and how many it has
    var counts: List[Int]
    var values: List[Float64]  # the answers
    var outputs: Int      # the program's answers a unit

    def __init__(out self, what: Int, handle: Int, var name: String, var where: String, x: Int, count: Int, units: Int):
        self.what = what
        self.handle = handle
        self.name = name^
        self.where = where^
        self.x = x
        self.count = count
        self.units = units
        self.table = List[Int]()
        self.args = List[Float64]()
        self.one = False
        self.most = 0
        self.wanted = 1
        self.step = 1
        self.axes = List[Int]()
        self.modes = List[Int]()
        self.constant = 0.0
        self.stated = False
        self.places = 0
        self.first = List[Int]()
        self.counts = List[Int]()
        self.values = List[Float64]()
        self.outputs = 0

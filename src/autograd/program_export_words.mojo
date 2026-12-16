# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A PROGRAM STATE'S EXPORT WORDS (lane untangle-nn, 2026-12-09): `ProgramExport`, moved UNCHANGED out of
autograd/owned_program_member.mojo (which imports it back), so the session store (autograd/session_store.mojo,
SessionSlot.exported) holds it without compiling the program drivers, executors and kernels that module imports
(audit-round3: the hand merge rt4r2-rest re-joined that heavy module to every session-store user). A word module:
std only, no state."""


struct ProgramExport(Copyable, Movable, Defaultable):
    """The words a program state's exports answer views of, kept in its slot so the views outlive the call and the
    views of several exports are valid together (core/member_abi.mojo: until the state's next operation)."""
    var ready: Bool  # Distributed / Partitioned: `tensors` / `counters` hold the state's current gather
    var tensors: List[List[Float32]]  # Program: parameter i at i; owned: 3 i + w (w 0 parameter, 1 / 2 moments)
    var shapes: List[Int]  # rows, cols of each tensor's view
    var scalars: List[Float64]  # SCALARS: [the parameter count]
    var words: List[Int64]  # the graph signature block
    var counters: List[Int64]  # FAMILY+42

    def __init__(out self):
        self.ready = False
        self.tensors = List[List[Float32]]()
        self.shapes = List[Int]()
        self.scalars = List[Float64]()
        self.words = List[Int64]()
        self.counters = List[Int64]()

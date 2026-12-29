# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One beam search of CausalLM.generate on the CPU column's decode loop: its words, a step of it after each forward
(transformer/generation_beams.mojo, the units a GPU's decode program runs), and the model's state arrays taken from the
rows that run on. A GPU's search keeps the same words in its program (transformer/causal_lm_program.mojo)."""
from std.memory import bitcast, unsafe_memcpy
from core.f32_pointer import FP
from transformer.generation_beams import beam_gather_host, beam_state, beam_step_host
from transformer.generation_rules import rules_ban_units


struct CausalSearch(Movable):
    var beams: Int  # 0: no search
    var prompts: Int
    var most: Int
    var early: Int
    var longest: Bool
    var state: List[Int32]
    # the CPU column's own
    var rows: List[Float32]  # the rows state's words
    var ends: Int
    var arrays: List[Int]  # the model's state arrays: address, floats
    var floats: List[Int]
    var held: List[Float32]

    def __init__(out self):
        self.beams = 0
        self.prompts = 0
        self.most = 0
        self.early = 0
        self.longest = False
        self.state = List[Int32]()
        self.rows = List[Float32]()
        self.ends = 0
        self.arrays = List[Int]()
        self.floats = List[Int]()
        self.held = List[Float32]()

    def open(mut self, prompts: Int, beams: Int, most: Int, early: Int, length_penalty: Float64, longest: Bool):
        self.beams = beams
        self.prompts = prompts
        self.most = most
        self.early = early
        self.longest = longest
        self.state = beam_state(prompts, beams, most, length_penalty)

    def open_host(mut self, eos: List[Int]):
        """The rows state of the CPU column's loop: every row active at output position 0."""
        var rows = self.batch()
        self.ends = len(eos)
        self.rows = List[Float32](length=3 * rows + 4 + len(eos), fill=Float32(0))
        for r in range(rows):  # small-loop(the rows' refusal words)
            self.rows[2 * rows + r] = bitcast[DType.float32](Int32(-1))
        for i in range(len(eos)):  # small-loop(the end ids)
            self.rows[3 * rows + 4 + i] = bitcast[DType.float32](Int32(eos[i]))

    def batch(self) -> Int:
        """The model's batch rows: every prompt's beams."""
        return self.prompts * self.beams

    def add_array(mut self, address: Int, floats: Int):
        self.arrays.append(address)
        self.floats.append(floats)
        if len(self.held) < floats:
            self.held.resize(floats, Float32(0))

    def step(mut self, logits: FP, l: Int, v: Int, mut table: List[Int32], penalty: Float64, next: FP) raises -> Bool:
        """The step after a forward: the ids every row runs on with into `next`, the state arrays moved; whether the search
        goes on. A non-finite logit raises."""
        var rows = self.batch()
        var words = FP(unsafe_from_address=Int(self.rows.unsafe_ptr()))
        var state = FP(unsafe_from_address=Int(self.state.unsafe_ptr()))
        var ruled = len(table) > 0
        var rules = FP(unsafe_from_address=Int(table.unsafe_ptr())) if ruled else words
        beam_step_host(logits, l, v, rows // self.beams, self.beams, self.most, words, self.ends, state, rules, ruled,
                       Float32(penalty), rules_ban_units(rules, rows) if ruled else 0, self.early, self.longest, next)
        var refused = Int(bitcast[DType.int32](self.rows[3 * rows + 1]))
        if refused >= 0:
            raise Error("generation: non-finite logit at token " + String(refused))
        var held = FP(unsafe_from_address=Int(self.held.unsafe_ptr()))
        for i in range(len(self.arrays)):  # driver-loop: over the model's state arrays, one gather and one copy each
            var at = FP(unsafe_from_address=self.arrays[i])
            beam_gather_host(at, state, rows // self.beams, self.beams, self.floats[i] // rows, held)
            unsafe_memcpy(dest=at, src=held, count=self.floats[i])
        return bitcast[DType.int32](self.rows[3 * rows]) != 0

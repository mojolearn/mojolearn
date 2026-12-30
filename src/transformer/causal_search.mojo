# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One beam search of CausalLM.generate outside a decode program: its words, and a step of it after each forward of the typed
loop (transformer/causal_host_decode_run.mojo) with the model's state arrays taken from the rows that run on. The CPU
column's step runs on the host pool (transformer/generation_beams.mojo). A GPU column's searches keep the same words in
their program (transformer/causal_lm_program.mojo); a model whose layers sit on several devices has no one program, and its
step is the same launches over the host words the loop has (autograd/generation_beam_ops.mojo `lm_beam_step_run`)."""
from std.memory import bitcast, unsafe_memcpy
from core.entry_table import EntryRef, entry_ref_call, entry_ref_unresolved
from core.f32_pointer import FP, floats_of, ids_of
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from transformer.causal_lm_entry_table_sessions import CAUSAL_SESSION_SEARCH_STEP
from transformer.generation_beams import BeamDraw, BeamScratch, beam_gather_host, beam_state, beam_step_host
from transformer.generation_rules import RULE_COLUMNS, rules_ban_units


struct CausalSearch(Movable):
    var beams: Int  # 0: no search
    var prompts: Int
    var most: Int
    var early: Int
    var longest: Bool
    var draw: BeamDraw
    var state: List[Int32]
    # the typed loop's own
    var rows: List[Float32]  # the rows state's words; a GPU column's: the rules' table and the beam state behind them
    var ends: Int
    var arrays: List[Int]  # the model's state arrays: address, floats
    var floats: List[Int]
    var held: List[Float32]
    var scratch: BeamScratch  # the CPU column's step's
    var entry: EntryRef  # a GPU column's: the model's session entry, and the step's descriptor, made once
    var addresses: List[Int]
    var words: List[Int]
    var cuts: List[Float64]

    def __init__(out self):
        self.beams = 0
        self.prompts = 0
        self.most = 0
        self.early = 0
        self.longest = False
        self.draw = BeamDraw()
        self.state = List[Int32]()
        self.rows = List[Float32]()
        self.ends = 0
        self.arrays = List[Int]()
        self.floats = List[Int]()
        self.held = List[Float32]()
        self.scratch = BeamScratch()
        self.entry = entry_ref_unresolved()
        self.addresses = List[Int]()
        self.words = List[Int]()
        self.cuts = List[Float64]()

    def open(mut self, prompts: Int, beams: Int, most: Int, early: Int, length_penalty: Float64, longest: Bool,
             var draw: BeamDraw):
        self.beams = beams
        self.prompts = prompts
        self.most = most
        self.early = early
        self.longest = longest
        self.draw = draw^
        self.state = beam_state(prompts, beams, most, length_penalty)

    def open_loop(mut self, eos: List[Int], table: List[Int32], entry: EntryRef, v: Int):
        """The rows state of the typed loop: every row active at output position 0. A GPU column's step takes the rules'
        table and the beam state behind it, and its descriptor is made here; the state arrays are added first."""
        var rows = self.batch()
        self.ends = len(eos)
        self.rows = List[Float32](length=3 * rows + 4 + len(eos), fill=Float32(0))
        for r in range(rows):  # small-loop(the rows' refusal words)
            self.rows[2 * rows + r] = bitcast[DType.float32](Int32(-1))
        self.rows[3 * rows + 3] = bitcast[DType.float32](Int32(len(eos)))
        for i in range(len(eos)):  # small-loop(the end ids)
            self.rows[3 * rows + 4 + i] = bitcast[DType.float32](Int32(eos[i]))
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            self.entry = entry
            var at = len(self.rows)
            for i in range(len(table)):  # small-loop(the rules' table, once a search)
                self.rows.append(bitcast[DType.float32](table[i]))
            var state = len(self.rows)
            for i in range(len(self.state)):  # small-loop(the search's words, once a search)
                self.rows.append(bitcast[DType.float32](self.state[i]))
            var ruled = len(table) > 0
            self.addresses = [0, Int(self.rows.unsafe_ptr()), 0]
            self.words = [0, len(self.rows), self.prompts, v, self.beams, self.most, self.early, 1 if self.longest else 0,
                          self.ends, state, at if ruled else 0, rules_ban_units(ids_of(table), rows) if ruled else 0,
                          Int(table[RULE_COLUMNS]) if ruled else 0, 1 if self.draw.sample else 0, self.draw.top_k,
                          Int(self.draw.seed & UInt64(0xFFFFFFFF)), Int(self.draw.seed >> 32)]
            for i in range(len(self.arrays)):  # small-loop(the model's state arrays)
                self.addresses.append(self.arrays[i])
                self.words.append(self.floats[i])
            for i in range(len(self.draw.cuts)):  # small-loop(the CUT_* words)
                self.cuts.append(Float64(self.draw.cuts[i]))
            _ = len(table)  # read through its view above

    def batch(self) -> Int:
        """The model's batch rows: every prompt's beams."""
        return self.prompts * self.beams

    def add_array(mut self, address: Int, floats: Int):
        if floats == 0:  # (an array this kind of layer does not have)
            return
        self.arrays.append(address)
        self.floats.append(floats)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            if len(self.held) < floats:
                self.held.resize(floats, Float32(0))

    def step(mut self, logits: FP, l: Int, v: Int, mut table: List[Int32], next: FP) raises -> Bool:
        """The step after a forward: the ids every row runs on with into `next`, the state arrays moved; whether the search
        goes on. A non-finite logit raises."""
        var rows = self.batch()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var words = floats_of(self.rows)
            var state = ids_of(self.state)
            var ruled = len(table) > 0
            var rules = ids_of(table) if ruled else words
            beam_step_host(logits, l, v, self.prompts, self.beams, self.most, words, self.ends, state, rules, ruled,
                           rules_ban_units(rules, rows) if ruled else 0, self.draw, self.early, self.longest, self.scratch, next)
            self._refuse(rows)
            var held = floats_of(self.held)
            for i in range(len(self.arrays)):  # driver-loop: over the model's state arrays, one gather and one copy each
                var at = FP(unsafe_from_address=self.arrays[i])
                beam_gather_host(at, state, self.prompts, self.beams, self.floats[i] // rows, held)
                unsafe_memcpy(dest=at, src=held, count=self.floats[i])
            _ = len(table)  # read through its view above
        else:
            self.addresses[0] = Int(logits)
            self.addresses[2] = Int(next)
            self.words[0] = rows * l * v
            _ = entry_ref_call(self.entry, CAUSAL_SESSION_SEARCH_STEP, self.addresses, self.words, self.cuts)
            self._refuse(rows)
        return bitcast[DType.int32](self.rows[3 * rows]) != 0

    def _refuse(self, rows: Int) raises:
        var refused = Int(bitcast[DType.int32](self.rows[3 * rows + 1]))
        if refused >= 0:
            raise Error("generation: non-finite logit at token " + String(refused))

    def close_loop(mut self):
        """The search's words back out of a GPU column's rows state, once the loop is done."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var at = len(self.rows) - len(self.state)
            for i in range(len(self.state)):  # small-loop(the search's words, once a search)
                self.state[i] = bitcast[DType.int32](self.rows[at + i])

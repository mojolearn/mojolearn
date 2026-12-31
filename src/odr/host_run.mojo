# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ORTHOGONAL DISTANCE REGRESSION ON THE HOST COLUMN: `OdrHost`, odr/column.mojo's interface over optimize/word_column.mojo `WordHost`, which
holds the words and runs the launches over the host's cores. What is the family's own is an array of the caller turned: SciPy's (lead, n)
into an observation's numbers side by side, and back. HOST ONLY."""
from core.d64_words import dfrom_f32, dto_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from odr.cells import PW
from odr.column import OdrBody, OdrColumn
from optimize.quad_words import QuadArgs
from optimize.word_column import WordHost

comptime _F = MutPointer[Float32, MutUntrackedOrigin]


struct OdrHost(OdrColumn):
    var on: WordHost[OdrBody]

    def __init__(out self, var plans: List[UInt64], var singles: List[Float32], words: Int) raises:
        self.on = WordHost[OdrBody](words, 1)
        self.on.programs(plans^, singles^)

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        self.on.put(at, values^)

    def load(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        self._turned[False, False](at, address, lead, n)

    def give(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        self._turned[False, True](at, address, lead, n)

    def load_words(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        self._turned[True, False](at, address, lead, n)

    def give_words(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        self._turned[True, True](at, address, lead, n)

    def _turned[WIDE: Bool, BACK: Bool](mut self, at: Int, address: Int, lead: Int, n: Int) raises:
        """The one body of the four: (lead, n) numbers at `address`, float32 or (WIDE) float64, and n rows of `lead` words in the column."""
        if lead * n < 1 or address == 0:
            return
        var words = Int(self.on.words.unsafe_ptr())
        var tasks = max(host_predict_task_count_work(n, n * lead), 1)
        var chunk = host_predict_chunk(n, tasks)

        def task(t: Int) {imm words, imm address, imm at, imm lead, imm n, imm chunk}:
            var own = PW(unsafe_from_address=words).unsafe_offset(at)
            for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's observations)
                for j in range(lead):  # its numbers
                    comptime if WIDE and BACK:
                        PW(unsafe_from_address=address)[unsafe_offset=j * n + i] = own[unsafe_offset=i * lead + j]
                    elif WIDE:
                        own[unsafe_offset=i * lead + j] = PW(unsafe_from_address=address)[unsafe_offset=j * n + i]
                    elif BACK:
                        _F(unsafe_from_address=address)[unsafe_offset=j * n + i] = dto_f32(own[unsafe_offset=i * lead + j])
                    else:
                        own[unsafe_offset=i * lead + j] = dfrom_f32(_F(unsafe_from_address=address)[unsafe_offset=j * n + i])

        host_parallelize(task, tasks)

    def run[CELL: Int](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
        self.on.run[CELL](units, slots, singles, work, a)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        return self.on.take(at, count)

    def finish(mut self) raises:
        self.on.finish()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The typed x_prep program of the encoder, imputer, label and selector
owners (lane encprog-typed, 2026-11-12).

`EncProgram` is `_expansion_prep._Prog`'s layout (alloc, scratch, work,
output, put, put_list, put_ints, stage) on native words: the host arena, the
device scratch (stage word SCRATCH_BASE + k), at most one device output
region (stage word OUT_MARK), the stage words and the input records. A
parameter list (`put_floats`, `put_ints`) is program-owned native words (was
a Python array each); a caller buffer is an input record whose Python owner
the door (bindings/prep_encode_native_door.mojo `EncProg`) keeps alive.
The run is the x_prep owner's typed run (bindings/x_prep_native_owner_run.mojo
`xprep_execute`) on `stage_words()`. No Python import
(tools/python_free_dirs.sh)."""
from x_prep.x_prep_native_owner_run import XprepInput
from x_prep.preprocessing_program import prep_program_stage

# `_Prog.output`: below this many words the output is plain arena words.
comptime OUT_MIN_WORDS = 134217728
# The stage word of a program's one device output region, resolved when the
# program runs (past the host arena and the scratch, as `_Prog.output`).
comptime OUT_MARK = -2147483647
# Device scratch word k is the stage word SCRATCH_BASE + k (`_Scratch`, so an
# offset added to a scratch word stays one), resolved past the host arena when
# the program runs. Stage parameters are never below -3, and the span keeps
# the words clear of them; a program needing more scratch keeps the rest as
# arena words (where a word lives moves no bit).
comptime SCRATCH_BASE = -1073741824
comptime SCRATCH_SPAN = 1073740800
comptime INT32_MAX = 2147483647
# Words of one stage record: op, total and the fourteen parameters.
comptime ENC_STAGE_WORDS = 16


struct EncProgram(Movable):
    """One x_prep program: its arena layout (host words, then device
    scratch), its input records, its native parameter lists, its stage words
    and at most one device output region (`_Prog.output`)."""
    var host: Int
    var scratch_size: Int
    var work_on: Bool
    var program: List[Int32]
    var inputs: List[XprepInput]
    var out_words: Int
    #: the words of a dense output that stays with the program (x_prep/prep_scprep_run.mojo `csr_answer_hold`), else -1
    var held_output: Int
    #: [offset, words, slot] of each output that goes into a slot of the resident store in place of the host (lane w999:
    #: a hand-off dst; audit w1095a: the three arrays of a CSR answer; `keep_in_slot`); empty for a program that has none
    var slot_output: List[Int]
    #: the `result_words` arena words at `result_at` that the program's caller answers as a FIT's own training output
    #: (audit w1027a; x_prep/iterimp_run.mojo marks them with `mark_result`), for a runner asked to leave that output in a
    #: slot it makes (x_prep/iterimp_native_runner.mojo, core/member_abi.mojo MEMBER_FIT_OUTPUT_SLOT). 0 words: none.
    #: Every other runner reads neither word
    var result_at: Int
    var result_words: Int
    #: (lane w1132c) `only`: of the arena the [from, to) pairs of `wanted` alone are read by the program's caller
    #: (`bring_home`), so a runner on an image with the range runner brings nothing else home
    var only: Bool
    var wanted: List[Int]
    var inout_ranges: List[Int]
    var consts_f: List[List[Float32]]
    var consts_i: List[List[Int32]]

    def __init__(out self, work_on: Bool):
        self.held_output = -1
        self.slot_output = List[Int]()
        self.result_at = 0
        self.result_words = 0
        self.only = False
        self.wanted = List[Int]()
        self.host = 0
        self.scratch_size = 0
        self.work_on = work_on
        self.program = List[Int32]()
        self.inputs = List[XprepInput]()
        self.out_words = 0
        self.inout_ranges = List[Int]()
        self.consts_f = List[List[Float32]]()
        self.consts_i = List[List[Int32]]()

    def alloc(mut self, words: Int) -> Int:
        # `_Prog.alloc`: host arena words.
        var offset = self.host
        self.host += max(words, 0)
        return offset

    def scratch(mut self, words: Int) -> Int:
        # `_Prog.scratch`: device-only words a stage writes before any reads.
        if self.scratch_size + max(words, 0) >= SCRATCH_SPAN:
            return self.alloc(words)
        var offset = self.scratch_size
        self.scratch_size += max(words, 0)
        return SCRATCH_BASE + offset

    def work(mut self, words: Int) -> Int:
        # `_Prog.work`: device scratch under the `work` change, else arena words.
        if not self.work_on:
            return self.alloc(words)
        return self.scratch(words)

    def output(mut self, words: Int, region: Bool) raises -> Int:
        """`_Prog.output`: below OUT_MIN_WORDS, or when the door found no
        output region on the binding (`region` False: the host column), the output is host words. An output a later stage of
        the program reads and no caller (`held_output`) is where that stage's builder put it."""
        if self.held_output != -1:  # (a host word is not negative, a scratch word far below -1: SCRATCH_BASE)
            return self.held_output
        if words < OUT_MIN_WORDS or not region:
            return self.alloc(words)
        if self.out_words > 0:
            raise Error("x_prep: one output region per program")
        self.out_words = words
        return OUT_MARK

    def input(mut self, words: Int, owner: Int, address: Int = 0) -> Int:
        """A record of `words` arena words: the door's owner `owner`, or a
        program-owned parameter list at `address` (`owner` -1)."""
        var offset = self.alloc(words)
        self.inputs.append(XprepInput(offset, words, address, owner))
        return offset

    def keep_in_slot(mut self, offset: Int, words: Int, slot: Int):
        """The `words` host words of an output at `offset`, behind every input record, stay on the device: the run copies
        them into slot `slot` (x_prep/x_prep_native_owner_run.mojo, a source below -1) and brings none of them home."""
        self.slot_output.append(offset)
        self.slot_output.append(words)
        self.slot_output.append(slot)

    def mark_result(mut self, offset: Int, words: Int):
        """The `words` words at `offset` are the fit's own training output (`result_at`): two words written, nothing
        run. A runner that keeps that output in a slot reads them; an offset that is not arena words (the output
        region's OUT_MARK, device scratch: both negative) is no such output for it."""
        self.result_at = offset
        self.result_words = words

    def bring_home(mut self, offset: Int, words: Int):
        """The program's caller reads the `words` arena words at `offset` after the run, and none that no such call names
        (lane w1132c). A runner without the range runner brings the whole arena all the same."""
        self.only = True
        if words > 0 and offset >= 0:
            self.wanted.append(offset)
            self.wanted.append(offset + words)

    def inout(mut self, offset: Int, words: Int):
        """`_Prog.put(arr, inout=True)`: a stage rewrites these words and the
        caller reads them after the run, so they come back from the device."""
        if words > 0:
            self.inout_ranges.append(offset)
            self.inout_ranges.append(offset + words)

    def put_floats(mut self, values: List[Float64]) -> Int:
        """`_Prog.put_list`: the values rounded to float32 ([0.0] when empty)."""
        var words = List[Float32](length=max(len(values), 1), fill=0.0)
        for i in range(len(values)):  # driver-loop: over a program's parameter words
            words[i] = Float32(values[i])
        var count = len(words)
        # The inner list's buffer does not move when `consts_f` grows.
        var address = Int(words.unsafe_ptr())
        self.consts_f.append(words^)
        return self.input(count, -1, address)

    def put_floats_at(mut self, address: Int, count: Int) -> Int:
        """`put_floats` of `count` Float64 values read in place at `address` (a member's caller hands its words by
        address; lane pyout-w6-L6e): the same rounding into the same program-owned words, no copy before it."""
        var words = List[Float32](length=max(count, 1), fill=0.0)
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # driver-loop: over a program's parameter words
            words[i] = Float32(source[unsafe_offset=i])
        var held = len(words)
        # The inner list's buffer does not move when `consts_f` grows.
        var at = Int(words.unsafe_ptr())
        self.consts_f.append(words^)
        return self.input(held, -1, at)

    def put_ints(mut self, values: List[Int]) -> Int:
        """`_Prog.put_ints`: int32 words ([0] when empty)."""
        var words = List[Int32](length=max(len(values), 1), fill=0)
        for i in range(len(values)):  # driver-loop: over a program's int32 parameter words
            words[i] = Int32(values[i])
        var count = len(words)
        var address = Int(words.unsafe_ptr())
        self.consts_i.append(words^)
        return self.input(count, -1, address)

    def check_bound(self) raises:
        var words = self.host + self.scratch_size + self.out_words
        if words > INT32_MAX:
            raise Error("ValueError: x_prep: this call works on " + String(words) + " 32-bit words at once ("
                + String(words >> 28) + " GB) and its stages number them in 32 bits, at most " + String(INT32_MAX)
                + " (8 GB); give it a smaller input or fewer draws a call")

    def stage_words(self) -> List[Int32]:
        """The stage words with the output region past the host arena and the
        scratch, and the scratch past the host arena (`_Prog.run`)."""
        var host = self.host
        var scratch = self.scratch_size
        var program = self.program.copy()
        for i in range(len(program) // ENC_STAGE_WORDS):  # driver-loop: over the program's stages
            for k in range(2, ENC_STAGE_WORDS):  # small-loop(params: the fixed fourteen-word stage ABI)
                var word = Int(program[i * ENC_STAGE_WORDS + k])
                if word == OUT_MARK:
                    program[i * ENC_STAGE_WORDS + k] = Int32(host + scratch)
                elif word >= SCRATCH_BASE and word < SCRATCH_BASE + SCRATCH_SPAN:
                    program[i * ENC_STAGE_WORDS + k] = Int32(host + word - SCRATCH_BASE)
        return program^


# ---------------------------------------------------------------- typed stage builders
# Lane door-run-split (2026-11-14): the RUN-shaped stage builders that sat in
# the doors taking the Python-holding `EncProg` (bindings/prep_encode_native_door.mojo
# `_sel`, `_bad_rows_stages`; bindings/prep_iterimp_native_door.mojo `_ii_rows`;
# bindings/prep_labels_native_door.mojo `_label_load`'s stage) take the typed
# program here; each door passes `p.prog`. Same allocations in the same order,
# same stage words: the bits do not move.
# x_prep stage codes (_expansion_prep._OPS).
comptime ENC_OP_LAB_LOAD = 119
comptime ENC_OP_UNIQ_SCAN = 121
comptime ENC_OP_II_RCOUNT = 136
comptime ENC_OP_II_RWRITE = 137
comptime ENC_OP_SEL_COUNT = 206
comptime ENC_OP_SEL_SCAN = 207
comptime ENC_OP_SEL_WRITE = 208
comptime ENC_OP_ROWFLAG = 210
# `_p2m_chunks`' minimum rows per chunk (the door's SEL_CHUNKS).
comptime ENC_SEL_CHUNKS = 1024
# `_ii_rows`' minimum rows per chunk (iterimp's II_CH).
comptime ENC_II_CH = 1024


def enc_sel_chunks(n: Int) -> Tuple[Int, Int]:
    # `_p2m_chunks(n)`: (rows a chunk, chunks).
    var ch = max(ENC_SEL_CHUNKS, (n + ENC_SEL_CHUNKS - 1) // ENC_SEL_CHUNKS, (n + 16777215) // 16777216, 1)
    return (ch, max(1, (n + ch - 1) // ch))


def enc_sel(mut prog: EncProgram, xo: Int, n: Int, d: Int, mode: Int, dst: Int) -> Int:
    """`_p2m_sel`: per column of the (n, d) block at xo, the selected rows
    (mode 0: the non-NaN words; 1: the positive rows' indices) ascending at
    dst + j*n. Returns the offset of the d int32 counts."""
    var chunks = enc_sel_chunks(n)
    var ch = chunks[0]
    var nch = chunks[1]
    var cnt = prog.alloc(d * nch)
    var tot = prog.alloc(d)
    prep_program_stage(prog.program, ENC_OP_SEL_COUNT, d * nch, xo, n, d, ch, nch, mode, cnt)
    prep_program_stage(prog.program, ENC_OP_SEL_SCAN, d, cnt, nch, tot)
    prep_program_stage(prog.program, ENC_OP_SEL_WRITE, d * nch, xo, n, d, ch, nch, mode, cnt, dst)
    return tot


def enc_bad_rows_stages(mut prog: EncProgram, codes: Int, n: Int, d: Int, bad: Int, strict: Int) -> Tuple[Int, Int]:
    # `_bad_rows_stages`: (ROWS, TOT) of the rows holding a `bad` code (in a
    # column whose `strict` word is nonzero, when given).
    var flags = prog.alloc(n)
    var rows = prog.alloc(n)
    prep_program_stage(prog.program, ENC_OP_ROWFLAG, n, codes, n, d, bad, strict, flags)
    return (rows, enc_sel(prog, flags, n, 1, 1, rows))


def enc_ii_rows(mut prog: EncProgram, mo: Int, n: Int, dk: Int, j: Int, missing: Bool) -> Tuple[Int, Int]:
    """`_ii_rows`: the ascending rows whose mask word for feature j is (or is
    not) zero, as int32 words, and their count."""
    var ch = max(ENC_II_CH, (n + ENC_II_CH - 1) // ENC_II_CH)
    var nch = (n + ch - 1) // ch
    var cnt = prog.alloc(nch)
    var off = prog.alloc(nch)
    var tot = prog.alloc(1)
    var rows = prog.alloc(n)
    var flag = 1 if missing else 0
    prep_program_stage(prog.program, ENC_OP_II_RCOUNT, nch, mo, n, dk, j, flag, ch, cnt)
    prep_program_stage(prog.program, ENC_OP_UNIQ_SCAN, 1, cnt, nch, off, tot)
    prep_program_stage(prog.program, ENC_OP_II_RWRITE, nch, mo, n, dk, j, flag, ch, off, rows)
    return (rows, tot)


def enc_input(mut prog: EncProgram, words: Int, owner: Int) -> Int:
    """`EncProg.put` of a caller buffer the door holds as owner `owner`: an
    input record of `words` arena words; an empty buffer is no record."""
    if words <= 0:
        return prog.alloc(words)
    return prog.input(words, owner)


# `_cs`: rows a block of the blocked column statistics.
comptime ENC_ROW_BLOCK = 2048
comptime ENC_OP_COL_STATS = 1
comptime ENC_OP_MARK_MISSING = 23
comptime ENC_OP_COLB_PART = 124
comptime ENC_OP_COLB_FOLD = 125
comptime ENC_OP_COLB_SS = 126
comptime ENC_OP_COLB_VAR = 127


def enc_col_stats(mut prog: EncProgram, family_blocked: Bool, xo: Int, n: Int, d: Int, dst: Int, variance: Bool = True):
    """`_cs`: col_stats' six rows of d at `dst`, in x_prep/blocked.mojo's
    blocked order when the image has it (`family_blocked`: the IDENTICAL
    binding's IDN_STATS_BLOCKED word, read by the door), else one thread per
    column; variance False skips the blocked variance pass."""
    # TOMBSTONE: MOJOLEARN_XPREP_BLOCKED (unmeasured run-time arm; the blocked folds are the only route where the image has them) deleted 2026-12-02 by lane/owed-deletions; code recoverable at f40496d988.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XPREP_BLOCKED.patch
    if family_blocked:
        var nb = (n + ENC_ROW_BLOCK - 1) // ENC_ROW_BLOCK
        var part = prog.work(5 * nb * d)
        prep_program_stage(prog.program, ENC_OP_COLB_PART, nb * d, xo, n, d, part, nb)
        prep_program_stage(prog.program, ENC_OP_COLB_FOLD, d, part, nb, d, dst)
        if variance:
            var ss = prog.work(nb * d)
            prep_program_stage(prog.program, ENC_OP_COLB_SS, nb * d, xo, n, d, dst, ss, nb)
            prep_program_stage(prog.program, ENC_OP_COLB_VAR, d, ss, nb, d, dst)
    else:
        prep_program_stage(prog.program, ENC_OP_COL_STATS, d, xo, n, d, dst)


def enc_mark_missing(mut prog: EncProgram, xo: Int, count: Int, mark: Bool, missing: Float64) -> Int:
    """`_mark_missing`: a numeric missing_values marked NaN (mark_missing);
    the input itself when there is nothing to mark (missing_values None or
    NaN: `mark` False)."""
    if not mark:
        return xo
    var words = List[Float64]()
    words.append(missing)
    var value = prog.put_floats(words)
    var marked = prog.alloc(count)
    prep_program_stage(prog.program, ENC_OP_MARK_MISSING, count, xo, count, value, marked)
    return marked


def enc_floats_of(values: List[Int]) -> List[Float64]:
    var words = List[Float64]()
    for i in range(len(values)):  # driver-loop: over parameter words
        words.append(Float64(values[i]))
    return words^


def enc_label_chunk(n: Int) -> Int:
    # `_label_chunk`: max(1024, isqrt(n) + 1) by integer Newton steps.
    var r = n
    if n > 1:
        var y = (r + 1) // 2
        while y < r:  # driver-loop: over integer Newton steps of a row count
            r = y
            y = (y + n // y) // 2
    return max(1024, r + 1)


def enc_label_load(mut prog: EncProgram, n: Int, words: Int, kind: Int, x: Int):
    # `_label_load`'s stage: the float32 word of each of the n labels at
    # `words` (raw words of dtype `kind`) into x (NaN when float32 cannot hold it).
    prep_program_stage(prog.program, ENC_OP_LAB_LOAD, n, words, kind, x)

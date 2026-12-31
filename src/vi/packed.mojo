# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TWO OBJECTS of variational inference as arrays: a Model and a guide are one int32 array each (vi/words.mojo MM_*,
GM_*), which the objects of every language hold and stand for. Host, once a call; no state.

A MODEL IS A SAVED PROGRAM of the latent sites, one input each and in order, and then of the data: it answers the log
density of the data given the sites, or of both together. A draw site is an input with its support (and, declared here, its
prior); an observed site is a term of the program's answer, a law's log density at the data. It is the form the Bayesian
samplers take a caller's target in (bayes/usermodel_body.mojo), with the sites on their own supports in the place of the
real line and any number of them.

WHERE A PROGRAM RUNS is decided here, once, by its size and not by the device. A program that calls no function of the
library runs inside a launch, a thread a particle (usermodel/eval.mojo), where that can not be the slower way: a replay costs
every particle a launch an instruction at least, and a launch costs about what one thread does in UM_RUN terms
(usermodel/stages.mojo), so a program of at most UM_RUN terms an instruction, taken together, is never slower in one thread
than its replay, whatever the particles are. Any other, and every program beside it, is replayed by a session, which runs it
over the whole device (usermodel/replay.mojo): the array then keeps the file's path and not the plan."""
from std.memory import bitcast
from autograd.program_literals import ProgramLiterals
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.member_state_entry import member_state_find
from optimize.asked_programs import AskedProgram, asked_calls
from optimize.fn_shared import opt_objective_packed, opt_objective_plan
from optimize.program_work import program_work
from usermodel.lower import um_plan_header
from usermodel.stages import UM_RUN
from usermodel.words import UH_NIN, UH_NINST, UH_OUTN, UH_SLOTS, uh_in_size
from vi.words import (
    GM_KIND, GM_K, GM_LEN, GM_MAGIC, GM_MAGIC_WORD, GM_NINIT, GM_NOISE, GM_RANK, GM_SCALE, GM_SCORE, GM_UNIFORM, LAW_NONE, MM_DATA_SIZE,
    MM_K, MM_LEN, MM_MAGIC, MM_MAGIC_WORD, MM_NARGIN, MM_SUBSAMPLE, PP_LEN, PS_LEN, SUP_SIMPLEX,
)

comptime _W32 = MutPointer[Int32, MutUntrackedOrigin]


@always_inline
def _bits(v: Float32) -> Int32:
    return bitcast[DType.int32](v)


@always_inline
def _number(w: Int32) -> Float32:
    return bitcast[DType.float32](w)


struct ViSite(Copyable, Movable):
    """A latent site: its support, its numbers, its declared prior's law, and the ends of an interval."""

    var support: Int
    var size: Int
    var law: Int
    var lower: Float32
    var upper: Float32

    def __init__(out self, support: Int, size: Int):
        self.support = support
        self.size = size
        self.law = LAW_NONE
        self.lower = Float32(0)
        self.upper = Float32(1)

    def free(self) -> Int:
        """Its unconstrained numbers."""
        return self.size - 1 if self.support == SUP_SIMPLEX else self.size


def sites_numbers(sites: List[ViSite]) -> Int:
    """The numbers of the sites together."""
    var total = 0
    for k in range(len(sites)):  # small-loop(the sites)
        total += sites[k].size
    return total


def sites_free(sites: List[ViSite]) -> Int:
    """Their unconstrained numbers together."""
    var total = 0
    for k in range(len(sites)):  # small-loop(the sites)
        total += sites[k].free()
    return total


struct ViProgram(Movable):
    """A saved program of a call: the words of its inputs and of its answer, and its plan, or (`replayed`) the path of its file."""

    var given: Bool
    var replayed: Bool
    var inputs: List[Int]
    var outputs: Int
    var path: String
    var plan: List[Float32]

    def __init__(out self):
        self.given = False
        self.replayed = False
        self.inputs = List[Int]()
        self.outputs = 0
        self.path = String("")
        self.plan = List[Float32]()

    def words(self) -> Int:
        """The numbers of its inputs together."""
        var total = 0
        for k in range(len(self.inputs)):  # small-loop(the program's inputs)
            total += self.inputs[k]
        return total

    def singles(self) -> Bool:
        """Whether each of its inputs, and its answer, is one number."""
        for k in range(len(self.inputs)):  # small-loop(the program's inputs)
            if self.inputs[k] != 1:
                return False
        return self.outputs == 1

    def slots(self) -> Int:
        """The scratch words of one evaluation inside a launch."""
        return 0 if len(self.plan) == 0 else um_plan_header(self.plan, UH_SLOTS)

    def pack(self, mut dst: List[Int32]):
        """Behind `dst`: the head (PP_LEN), the inputs' words, the path a byte a word, the plan's words as their bits."""
        dst.append(Int32(1 if self.given else 0))
        dst.append(Int32(1 if self.replayed else 0))
        dst.append(Int32(self.outputs))
        dst.append(Int32(len(self.inputs)))
        dst.append(Int32(self.path.byte_length()))
        dst.append(Int32(len(self.plan)))
        dst.append(Int32(0))
        for k in range(len(self.inputs)):  # small-loop(the program's inputs)
            dst.append(Int32(self.inputs[k]))
        var bytes = self.path.as_bytes()
        for k in range(len(bytes)):  # small-loop(a path's bytes)
            dst.append(Int32(Int(bytes[k])))
        for k in range(len(self.plan)):  # admission: a program's words, once an object
            dst.append(_bits(self.plan[k]))


struct _Reader(Movable):
    """An array being read; `fine` False once it ended early."""

    var words: List[Int32]
    var at: Int
    var fine: Bool

    def __init__(out self, address: Int, count: Int):
        self.words = List[Int32](capacity=max(count, 1))
        self.at = 0
        self.fine = True
        if address != 0 and count > 0:
            self.words.extend(Span(unsafe_ptr=_W32(unsafe_from_address=address), length=count))

    def take(mut self) -> Int32:
        if self.at >= len(self.words):
            self.fine = False
            return Int32(0)
        self.at += 1
        return self.words[self.at - 1]

    def whole(mut self) -> Int:
        return Int(self.take())

    def count(mut self) -> Int:
        """A count of words that follow: none where the array holds fewer."""
        var n = self.whole()
        if n < 0 or n > len(self.words) - self.at:
            self.fine = False
            return 0
        return n

    def done(self) -> Bool:
        return self.fine and self.at == len(self.words)


def _program_read(mut r: _Reader) raises -> ViProgram:
    var made = ViProgram()
    made.given = r.whole() != 0
    made.replayed = r.whole() != 0
    made.outputs = r.whole()
    var inputs = r.count()
    var bytes = r.count()
    var plan = r.count()
    _ = r.take()
    if not r.fine or inputs + bytes + plan > len(r.words) - r.at:
        r.fine = False
        return made^
    for _ in range(inputs):  # small-loop(the program's inputs)
        made.inputs.append(r.whole())
    var text = List[UInt8](capacity=bytes)
    for _ in range(bytes):  # small-loop(a path's bytes)
        text.append(UInt8(r.whole() & 255))
    if bytes > 0:
        made.path = String(from_utf8=Span(text))
    made.plan.reserve(plan)
    for _ in range(plan):  # admission: a program's words, once a call
        made.plan.append(_number(r.take()))
    return made^


# ---------------------------------------------------------------- a program out of its UserObjective


def _named_by_path(handle: Int) raises -> Bool:
    """Whether the UserObjective `handle` was made from a file's path, so that a session can run it."""
    var entry = member_state_find(handle)
    ref record = entry[].record
    for k in range(len(record.keys)):  # small-loop(the specification's named values: one or two)
        if record.keys[k] == "program":
            return record.values[k].kind == SCHEMA_VALUE_TEXT and len(record.values[k].texts) == 0
    return False


def _wide(plan: List[Float32]) -> Bool:
    """Whether a program has more than UM_RUN terms an instruction (module note; optimize/program_work.mojo counts 8 a term)."""
    return program_work(plan) > 8 * UM_RUN * um_plan_header(plan, UH_NINST)


def programs_of(handles: List[Int], names: List[String], where: String) raises -> List[ViProgram]:
    """The programs of one object (a handle 0: not given), all of them as plans, or all replayed (module note). Once an object."""
    var made = List[ViProgram]()
    var replays = False
    for k in range(len(handles)):  # small-loop(the object's programs)
        var own = ViProgram()
        if handles[k] != 0:
            own.given = True
            var wide = ProgramLiterals()
            if opt_objective_packed(handles[k], own.plan, wide):
                if _wide(own.plan) and _named_by_path(handles[k]):
                    replays = True
            elif asked_calls(handles[k]):
                replays = True
            else:
                own.plan = opt_objective_plan(handles[k], where, names[k] + " must be a mojolearn.optimize.UserObjective")
            for i in range(um_plan_header(own.plan, UH_NIN) if len(own.plan) > 0 else 0):  # small-loop(the program's inputs)
                own.inputs.append(um_plan_header(own.plan, uh_in_size(i)))
            own.outputs = um_plan_header(own.plan, UH_OUTN) if len(own.plan) > 0 else 0
        made.append(own^)
    if not replays:
        return made^
    for k in range(len(handles)):  # small-loop(the object's programs: each read from its file)
        if handles[k] == 0:
            continue
        var read_again = AskedProgram(handles[k], names[k], where)
        made[k].replayed = True
        made[k].path = read_again.path.copy()
        made[k].inputs = read_again.inputs.copy()
        made[k].outputs = read_again.outputs
        made[k].plan = List[Float32]()
    return made^


# ---------------------------------------------------------------- the Model


struct ViModel(Movable):
    """A model: its sites with their declared priors, its programs, and what is subsampled."""

    var sites: List[ViSite]
    var data_size: Int
    var subsample: Int
    var prior_loc: List[Float32]    # an unconstrained number each: a declared prior's (0 and 0 where none)
    var prior_scale: List[Float32]
    var density: ViProgram
    var prior: ViProgram

    def __init__(out self):
        self.sites = List[ViSite]()
        self.data_size = 0
        self.subsample = 0
        self.prior_loc = List[Float32]()
        self.prior_scale = List[Float32]()
        self.density = ViProgram()
        self.prior = ViProgram()

    def data_inputs(self) -> List[Int]:
        """The words of each input of the log density behind the sites."""
        var made = List[Int]()
        for k in range(len(self.sites), len(self.density.inputs)):  # small-loop(the program's inputs)
            made.append(self.density.inputs[k])
        return made^

    def packed(self) -> List[Int32]:
        var words = List[Int32](length=MM_LEN, fill=Int32(0))
        words[MM_MAGIC] = Int32(MM_MAGIC_WORD)
        words[MM_K] = Int32(len(self.sites))
        words[MM_NARGIN] = Int32(len(self.density.inputs) - len(self.sites))
        words[MM_DATA_SIZE] = Int32(self.data_size)
        words[MM_SUBSAMPLE] = Int32(self.subsample)
        _sites_put(self.sites, words)
        for i in range(len(self.prior_loc)):  # small-loop(the unconstrained numbers, once an object)
            words.append(_bits(self.prior_loc[i]))
        for i in range(len(self.prior_scale)):  # small-loop(as above)
            words.append(_bits(self.prior_scale[i]))
        self.density.pack(words)
        self.prior.pack(words)
        return words^


def _sites_put(sites: List[ViSite], mut words: List[Int32]):
    for k in range(len(sites)):  # small-loop(the sites)
        words.append(Int32(sites[k].support))
        words.append(Int32(sites[k].size))
        words.append(Int32(sites[k].law))
        words.append(_bits(sites[k].lower))
        words.append(_bits(sites[k].upper))


def _sites_read(mut r: _Reader, count: Int) -> List[ViSite]:
    var sites = List[ViSite]()
    if count < 1 or count * PS_LEN > len(r.words) - r.at:
        r.fine = False
        return sites^
    for _ in range(count):  # small-loop(the sites)
        var site = ViSite(r.whole(), 0)
        site.size = r.whole()
        site.law = r.whole()
        site.lower = _number(r.take())
        site.upper = _number(r.take())
        if site.free() < 1:
            r.fine = False
        sites.append(site^)
    return sites^


def model_of(address: Int, count: Int, where: String) raises -> ViModel:
    """The model an array of `count` words holds."""
    var r = _Reader(address, count)
    var made = ViModel()
    if count >= MM_LEN and r.whole() == MM_MAGIC_WORD:
        var sites = r.whole()
        var behind = r.whole()
        made.data_size = r.whole()
        made.subsample = r.whole()
        made.sites = _sites_read(r, sites)
        var free = sites_free(made.sites) if r.fine else 0
        if 2 * free > len(r.words) - r.at:
            r.fine = False
        elif r.fine:
            for _ in range(free):  # small-loop(the unconstrained numbers, once a call)
                made.prior_loc.append(_number(r.take()))
            for _ in range(free):  # small-loop(as above)
                made.prior_scale.append(_number(r.take()))
            made.density = _program_read(r)
            made.prior = _program_read(r)
        if r.done() and made.density.given and len(made.density.inputs) == sites + behind:
            return made^
    raise Error("TypeError: " + where + ": model must be an infer.Model, or the int32 array one holds")


# ---------------------------------------------------------------- the guide


struct ViGuide(Movable):
    """A guide: its kind, the sites it draws, its start, and a caller's programs."""

    var kind: Int
    var sites: List[ViSite]
    var rank: Int
    var noise: Int
    var uniform: Bool
    var score: Bool
    var scale: Float32
    var init: List[Float32]      # the unconstrained start of an automatic guide, or a caller's guide's parameters
    var draw: ViProgram
    var density: ViProgram

    def __init__(out self, kind: Int):
        self.kind = kind
        self.sites = List[ViSite]()
        self.rank = 0
        self.noise = 0
        self.uniform = False
        self.score = False
        self.scale = Float32(0.1)
        self.init = List[Float32]()
        self.draw = ViProgram()
        self.density = ViProgram()

    def packed(self) -> List[Int32]:
        var words = List[Int32](length=GM_LEN, fill=Int32(0))
        words[GM_MAGIC] = Int32(GM_MAGIC_WORD)
        words[GM_KIND] = Int32(self.kind)
        words[GM_K] = Int32(len(self.sites))
        words[GM_RANK] = Int32(self.rank)
        words[GM_NOISE] = Int32(self.noise)
        words[GM_UNIFORM] = Int32(1 if self.uniform else 0)
        words[GM_SCORE] = Int32(1 if self.score else 0)
        words[GM_NINIT] = Int32(len(self.init))
        words[GM_SCALE] = _bits(self.scale)
        _sites_put(self.sites, words)
        for i in range(len(self.init)):  # small-loop(the start, once an object)
            words.append(_bits(self.init[i]))
        self.draw.pack(words)
        self.density.pack(words)
        return words^


def guide_of(address: Int, count: Int, where: String) raises -> ViGuide:
    """The guide an array of `count` words holds."""
    var r = _Reader(address, count)
    if count >= GM_LEN and r.whole() == GM_MAGIC_WORD:
        var made = ViGuide(r.whole())
        var sites = r.whole()
        made.rank = r.whole()
        made.noise = r.whole()
        made.uniform = r.whole() != 0
        made.score = r.whole() != 0
        var start = r.whole()
        made.scale = _number(r.take())
        made.sites = _sites_read(r, sites)
        if start < 0 or start > len(r.words) - r.at:
            r.fine = False
        if r.fine:
            made.init.reserve(start)
            for _ in range(start):  # small-loop(the start, once a call)
                made.init.append(_number(r.take()))
            made.draw = _program_read(r)
            made.density = _program_read(r)
        if r.done():
            return made^
    raise Error("TypeError: " + where + ": guide must be one of infer's guides (AutoNormal, AutoMultivariateNormal, "
                + "AutoLowRankMultivariateNormal, AutoDelta, AutoLaplaceApproximation, Guide), or the int32 array one holds")


def same_sites(a: List[ViSite], b: List[ViSite]) -> Bool:
    """Whether a guide draws the sites of a model: their number, sizes, supports and ends."""
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the sites)
        if a[k].support != b[k].support or a[k].size != b[k].size or a[k].lower != b[k].lower or a[k].upper != b[k].upper:
            return False
    return True


def sites_copy(sites: List[ViSite]) -> List[ViSite]:
    var made = List[ViSite]()
    for k in range(len(sites)):  # small-loop(the sites)
        made.append(sites[k].copy())
    return made^

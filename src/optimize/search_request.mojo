# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What the functions of the table "mojolearn.optimize.search.v1" read their call through (lane w750, 2026-12-23;
optimize/search_fn_entry.mojo). Python-free, no state; every helper runs once per call.

THE REQUEST (descriptor; borrowed for the call), the layout of the optimize table's functions (optimize/fn_shared.mojo
reads both):
  addresses (SEARCH_FN_ADDRESSES): 0 .. 6 the arrays in the function's order; 7 args (fn_shared.mojo `opt_args`);
    8, 9 the options dict's numbers and keys; 11 the column's family table (the route row's companion:
    optimize/words.mojo), through which minimize's own operations run
  ints (SEARCH_FN_INTS): k the rank of array k, 8 + 8 k .. 15 + 8 k its extents; 64 + k the dtype word of an array the
    schema marks "device_read" (optimize/lent_parts.mojo S_DTYPE), 70 and 71 the count and the dtype word of args given as a
    tensor that stays there (S_ARGS_COUNT, S_ARGS_THERE); 72, 73, 74 programs (UserObjective
    handles, 0: none); 75, 76 the seed and whether it was given; 77 the method; 78 full_output; 82, 83 the options'
    count and keys' bytes; 84 .. the function's own; 90 (S_ANSWERS) 1 from a session on a device that keeps the
    answers of a search which is lent no array there (the schema's "device_answers": core/function_call.mojo
    FUNCTION_KEEPS_THERE writes it; no standalone caller and no CPU library does)
  floats (SEARCH_FN_FLOATS): the function's own"""
from core.device_lent import lent_home
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_mint
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_OPTIMIZE, MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from core.result_store import ResultArray, result_notice_at
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from optimize.fn_shared import (
    OptOptions, S_ARGS, opt_args, opt_args_behind, opt_int, opt_objective_plan, opt_one_value, opt_options, opt_shape, opt_unknown,
    opt_with_args, opt_with_args_laid,
)
from optimize.lent_parts import LentParts, S_DTYPE
from usermodel.lower import um_plan_header
from usermodel.words import UH_D, UH_NCONST, UH_NINST, UH_OUTN, UH_SLOTS

comptime SEARCH_FN_ADDRESSES = 15
comptime SEARCH_FN_INTS = 104
comptime SEARCH_FN_FLOATS = 16
comptime S_TABLE = 11
comptime S_FUN = 72
comptime S_FUN2 = 73
comptime S_FUN3 = 74
comptime S_SEED = 75
comptime S_SEEDED = 76
comptime S_METHOD = 77
comptime S_FULL = 78
comptime S_OWN = 84
#: lane w1278: the searches without a start (differential_evolution, shgo, direct, brute; dual_annealing without x0)
comptime S_ANSWERS = 90

comptime SEARCH_MOST = 16777216  # the largest count a float32 holds with every smaller one
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


struct SearchCall(Movable):
    """One call's words and the name its refusals start with."""

    var a: F5IntPtr
    var q: F5IntPtr
    var f: F5FloatPtr
    var result: Int
    var where: String

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int, name: String):
        self.a = a
        self.q = q
        self.f = f
        self.result = result
        self.where = "mojolearn.optimize." + name

    def given(self, k: Int) -> Bool:
        return self.a[unsafe_offset=k] != 0

    def shape(self, k: Int) raises -> List[Int]:
        return opt_shape(self.q, k)

    def array(self, k: Int) raises -> List[Float32]:
        """Array k's words, copied (the run owns what it uploads); of one on the device, brought home: what the host reads
        of an array the schema marks (a rule on its values, a method that starts from them)."""
        var count = f5_count(self.shape(k))
        if self.lent(k):
            return lent_home(self.a[unsafe_offset=k], count)
        var l = List[Float32](capacity=count)
        l.extend(Span(unsafe_ptr=_F32P(unsafe_from_address=self.a[unsafe_offset=k]), length=count))
        return l^

    @always_inline
    def lent(self, k: Int) -> Bool:
        """Whether array k lies on the device (lane w922; its schema row marks it "device_read")."""
        return on_device(self.q[unsafe_offset=S_DTYPE + k])

    def put(self, k: Int, mut block: List[Float32], mut parts: LentParts, last: Bool = False) raises -> Int:
        """Array k's words behind the block's, or, of one on the device, their place there (optimize/lent_parts.mojo;
        `last`: nothing follows them); where they start."""
        var count = f5_count(self.shape(k))
        if self.lent(k):
            return parts.hold(block, self.a[unsafe_offset=k], count, last)
        var at = len(block)
        block.extend(Span(unsafe_ptr=_F32P(unsafe_from_address=self.a[unsafe_offset=k]), length=count))
        return at

    def refuse(self, text: String) -> Error:
        return Error("ValueError: " + self.where + ": " + text)

    def args(self) raises -> List[Float32]:
        """scipy's args, the numbers every program of the call takes after its variables (empty: none)."""
        return opt_args(self.a, self.q, self.f, S_ARGS)

    def args_behind(self, mut parts: LentParts) raises -> List[Float32]:
        """`args` for a run that reads the ones on the device there (optimize/fn_shared.mojo `opt_args_behind`)."""
        return opt_args_behind(self.a, self.q, self.f, S_ARGS, parts)

    def program(self, slot: Int, name: String, takes_args: Bool = True) raises -> List[Float32]:
        """The plan of the UserObjective in int `slot`, args bound (`takes_args` False: a program that scipy does not hand
        them to)."""
        if self.q[unsafe_offset=slot] == 0:
            raise Error("TypeError: " + self.where + ": no function: give " + name
                        + ", a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")
        var plan = opt_objective_plan(self.q[unsafe_offset=slot], self.where, name + " must be a mojolearn.optimize.UserObjective")
        if not takes_args:
            return plan^
        return opt_with_args(plan^, self.args(), self.where)

    def program_laid(self, slot: Int, name: String, mut bound: LentParts) raises -> List[Float32]:
        """`program` for a run that puts the plan whole into its block: args that lie on the device are zeros in it, and `bound` says
        where they go, from the plan's first word (optimize/fn_shared.mojo `opt_with_args_laid`)."""
        if self.q[unsafe_offset=slot] == 0:
            return self.program(slot, name)  # (its refusal)
        var plan = opt_objective_plan(self.q[unsafe_offset=slot], self.where, name + " must be a mojolearn.optimize.UserObjective")
        var numbers = self.args_behind(bound)
        return opt_with_args_laid(plan^, numbers, self.where, bound)

    def objective_laid(self, slot: Int, name: String, n: Int, mut bound: LentParts) raises -> List[Float32]:
        """`objective` by `program_laid`."""
        var plan = self.program_laid(slot, name, bound)
        self.variables(plan, name, n)
        opt_one_value(plan, self.where, name)
        return plan^

    def needs(self, name: String) raises:
        """A function that another entry will read is given: the refusal names this function and its parameter."""
        if self.q[unsafe_offset=S_FUN] == 0:
            raise Error("TypeError: " + self.where + ": no function: give " + name
                        + ", a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")

    def objective(self, slot: Int, name: String, n: Int) raises -> List[Float32]:
        """A program of n variables that answers one value."""
        var plan = self.program(slot, name)
        self.variables(plan, name, n)
        opt_one_value(plan, self.where, name)
        return plan^

    def variables(self, plan: List[Float32], name: String, n: Int) raises:
        var d = um_plan_header(plan, UH_D)
        if d != n:
            raise self.refuse("the call has " + String(n) + " variables; the program of " + name + " takes " + String(d)
                              + " (the words of its inputs)")

    def starts(self, k: Int, mut batched: Bool, mut count: Int) raises -> Int:
        """x0, array k: one start (n,), or a batch of them (B, n), as minimize takes it. n."""
        if not self.given(k):
            raise Error("TypeError: " + self.where + ": x0 is required")
        var shape = self.shape(k)
        if len(shape) > 2:
            raise self.refuse("x0 must have 1 dimension (or 2, a start a row), got " + String(len(shape)))
        batched = len(shape) == 2
        count = shape[0] if batched else 1
        var n = shape[len(shape) - 1] if len(shape) > 0 else 1
        if n < 1 or count < 1:
            raise self.refuse("x0 is empty")
        return n

    def seed(self) raises -> UInt64:
        """rng, or the table's fixed seed (core/seed_none.mojo)."""
        if self.q[unsafe_offset=S_SEEDED] == 0:
            return seed_of_none(SEED_NONE_SAMPLER, self.where)
        return UInt64(self.q[unsafe_offset=S_SEED])


def plan_slots(plan: List[Float32]) -> Int:
    return um_plan_header(plan, UH_SLOTS)


def plan_values(plan: List[Float32]) -> Int:
    return um_plan_header(plan, UH_OUTN)


def block_put(mut block: List[Float32], words: List[Float32]) -> Int:
    """The words after the block's; where they start."""
    var at = len(block)
    block.extend(Span(words))
    return at


struct SearchOptions(Movable):
    """The options dict read key by key; `finish` is scipy's notice of the keys a method does not take."""

    var given: OptOptions
    var known: List[String]
    var seen: Int
    var where: String

    def __init__(out self, call: SearchCall) raises:
        self.given = opt_options(call.a, call.q)
        self.known = List[String]()
        self.seen = 0
        self.where = call.where

    def number(mut self, key: String, default: Float64) -> Float64:
        self.known.append(key)
        var k = self.given.find(key, self.seen)
        return self.given.values[k] if k >= 0 else default

    def whole(mut self, key: String, default: Int) raises -> Int:
        self.known.append(key)
        var k = self.given.find(key, self.seen)
        if k < 0:
            return default
        var v = opt_int(self.given.values[k], "options['" + key + "']", self.where)
        if v > SEARCH_MOST:
            raise Error("ValueError: " + self.where + ": options['" + key + "'] must be at most 16777216, got "
                        + String(v))
        return v

    def unread(mut self, key: String):
        """A key that sets how scipy differences the function: the derivatives here are exact, so it changes nothing."""
        self.known.append(key)
        _ = self.given.find(key, self.seen)

    def silent(mut self, key: String) raises:
        """disp and its like: a true value asks for printing."""
        if self.number(key, 0.0) != 0.0:
            raise Error("NotImplementedError: " + self.where + ": options['" + key + "'] is not available (nothing is "
                        + "printed: read the result)")

    def finish(self, mut notes: SearchNotes):
        if self.given.given and self.seen != len(self.given.keys):
            notes.add(opt_unknown(self.given, self.known), MEMBER_NOTICE_CATEGORY_OPTIMIZE)


struct SearchNotes(Movable):
    """The notices of one call, each with its category."""

    var texts: List[String]
    var categories: List[Int]

    def __init__(out self):
        self.texts = List[String]()
        self.categories = List[Int]()

    def add(mut self, var text: String, category: Int):
        self.texts.append(text^)
        self.categories.append(category)

    def on_host[DEVICE: Bool](mut self, call: SearchCall, part: String, why: String):
        """A GPU library says which data-sized part ran on the CPU (AGENTS.md "A name runs what it names")."""
        comptime if DEVICE:
            self.add(call.where + ": " + part + " ran on the CPU for this GPU request: " + why,
                     MEMBER_NOTICE_CATEGORY_USER)

    # (lane w996: `scalar_on_host`, bracket's notice of a program that holds an array of data, is gone with what it
    # reported: such a program is evaluated on the library's column, optimize/one_device.mojo)

    def take(mut self, handle: Int) raises:
        """The notices of another function's RESULT (one this call made)."""
        var k = 0
        var category = 0
        var text = String("")
        while result_notice_at(handle, k, category, text):  # small-loop(the notices of one call)
            self.add(text.copy(), category)
            k += 1

    def mint(self, var fields: List[ResultArray], result: Int) raises:
        result_notices_append(fields, self.texts, self.categories)
        f5_mint(fields^, result)

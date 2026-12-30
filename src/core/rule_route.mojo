# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE A QUESTION ABOUT A DERIVATIVE RULE GOES (audit w1106j; autograd/rule_door.mojo THE RULE INTERFACE): the operations'
codes, and `RuleRoute`, what the rule door reads of a question to find who answers it. The question itself and its answer
(`RuleAsk`, `RuleMade`: programs, shapes, values) are autograd's, known here by their addresses alone; so the split library's
form of the door (capi/split/front/autograd/rule_rows.mojo) routes a question without compiling the interface, a rule or the kit.

CARE: words, and three functions of a line; one RuleRoute a question. State: none. Unsafe memory operations: `rule_route_at` (an
address as the struct it is, alive until the door returns: autograd/rule_door.mojo `rule_door_call` holds it), in place of the two
the split form of the door made."""

comptime RULE_OP_FIND = 1
comptime RULE_OP_BUILD = 2
comptime RULE_OP_INLINE = 3
comptime RULE_OP_EXTENT = 4
comptime RULE_OP_UNMET = 5
comptime RULE_OP_FAILED = 6
comptime RULE_OP_WORDS = 7
comptime RULE_OP_MEMBER = 8
comptime RULE_OP_FIT_KEYS = 9
comptime RULE_OP_STATE = 10
comptime RULE_OP_COMPOSED = 11
comptime RULE_OP_TAPE = 12

#: a handle is a rule's number plus (the unit that answered it + 1) times this (0: the single library, or no unit)
comptime RULE_UNIT_STRIDE = 4294967296
#: RULE_OP_WORDS' name for why a backward through a layer whose kept values are gone is refused
comptime RULE_WORDS_NET_MOVED = "@net-moved"
#: core/function_call.mojo's answer to the front's inside question (capi/mojolearn_core_capi.mojo `_function_reads_inside`)
#: asked under this name: 1 + the library unit whose rows hold the function's entry table, 0 in a single library
comptime RULE_UNIT_OF = "@unit"


struct RuleRoute(Movable):
    """One question on its way: its name, the unit its rule's handle names (-1: a single library's, or a question without a
    rule), and the addresses of the asker's RuleAsk and RuleMade. The door fills `answered` (1 + the unit it asked, 0 in a single
    library: the unit of a rule that a FIND found) and `error` (what was raised, which the asker raises again in the same words)."""
    var name: String
    var unit: Int
    var ask: Int
    var made: Int
    var answered: Int
    var error: String

    def __init__(out self, name: String, unit: Int, ask: Int, made: Int):
        self.name = name.copy()
        self.unit = unit
        self.ask = ask
        self.made = made
        self.answered = 0
        self.error = String("")


def rule_route_at(address: Int) -> MutPointer[RuleRoute, MutUntrackedOrigin]:
    """The asker's `RuleRoute` at `address`."""
    return MutPointer[RuleRoute, MutUntrackedOrigin](unsafe_from_address=address)


def rule_number(handle: Int) -> Int:
    """The rule's own number in a handle (-1 for none)."""
    return handle if handle < 0 else handle % RULE_UNIT_STRIDE


def rule_unit(handle: Int) -> Int:
    """The unit that answered a handle, -1 for the single library's or no rule."""
    return -1 if handle < 0 else handle // RULE_UNIT_STRIDE - 1

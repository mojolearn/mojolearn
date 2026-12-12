# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): the kinds' half of checks/native_tests/core10_lock_check.mojo
# (`test_freed_kinds_carry_the_bits`), which made Generator and Sequential through the core's member code in place and
# so compiled the whole member route into a lock-table check (2,960 s, 21.7 GB alone, job 0101). The lock table's own
# cases stay in that file over minted entries; this reads the two kinds' capability mask through the C entry.
"""THE FREED KINDS CARRY THE BITS (lane core10, wave 6 item 5; core/process_lock.mojo "TWO-STATE CALLS"): Generator
(seed 0: core/schema/nn_generator.json "required": true) and Sequential made by name answer MOJOLEARN_GIL_FREE and
MEMBER_STATE_LOCKED in their capability mask (mojolearn_member_capabilities: the kind's own mask, the word the state
table keeps as the record's mask), so a one-state call of either takes its own state's lock, never the process lock.
MEMBER_STATE_LOCKED has no header word: its value is core/member_abi.mojo's (2^37), the mask's bit as the C entry
answers it. Light: two constructions, no fit."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.member import Member
from mojo_api.values import SchemaValue
from mojo_api.capi_extern import SCHEMA_VALUE_INT, CAPI_GIL_FREE, mojolearn_member_capabilities
from mojo_api.capi_pack import capi_check

#: core/member_abi.mojo MEMBER_STATE_LOCKED (2^37): the capability mask's bit of a kind whose states take their own lock
comptime _STATE_LOCKED = 137438953472


def _mask(name: String) raises -> Int:
    """The capability mask of a state of `name` made by name with its required values (a Generator's seed)."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    if name == "Generator":
        keys.append(String("seed"))
        values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(0), String("")))
    var made = Member(name, keys^, values^)
    var mask = List[Int64](length=1, fill=Int64(0))
    capi_check(mojolearn_member_capabilities(made.state_family, made.handle, Int(mask.unsafe_ptr()), 0, 0))
    _ = made.handle  # the state is freed after the question (its Member's last use)
    return Int(mask[0])


def test_freed_kinds_carry_the_bits() raises:
    var names: List[String] = ["Generator", "Sequential"]
    for k in range(len(names)):  # small-loop(the freed kinds)
        var mask = _mask(names[k])
        require((mask & CAPI_GIL_FREE) != 0 and (mask & _STATE_LOCKED) != 0,
                names[k] + " carries MEMBER_GIL_FREE | MEMBER_STATE_LOCKED (mask " + String(mask) + ")")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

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
answers it. Also core11's item 6 (moved from checks/native_tests/core11_check.mojo by the same lane): LSTMRegressor,
LSTMClassifier, Dropout2d and MaxPool2d carry both bits, Conv2d does not carry MEMBER_STATE_LOCKED. Light:
constructions only, no fit."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.member import Member
from mojo_api.values import SchemaValue
from mojo_api.capi_extern import SCHEMA_VALUE_INT, CAPI_GIL_FREE, mojolearn_member_capabilities
from mojo_api.capi_pack import capi_check

#: core/member_abi.mojo MEMBER_STATE_LOCKED (2^37): the capability mask's bit of a kind whose states take their own lock
comptime _STATE_LOCKED = 137438953472


def _int(value: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))


def _mask_of(name: String, var keys: List[String], var values: List[SchemaValue]) raises -> Int:
    """The capability mask of a state of `name` made by name with `keys` / `values` (made, asked, freed)."""
    var made = Member(name, keys^, values^)
    var mask = List[Int64](length=1, fill=Int64(0))
    capi_check(mojolearn_member_capabilities(made.state_family, made.handle, Int(mask.unsafe_ptr()), 0, 0))
    _ = made.handle  # the state is freed after the question (its Member's last use)
    return Int(mask[0])


def test_freed_kinds_carry_the_bits() raises:
    var names: List[String] = ["Generator", "Sequential"]
    for k in range(len(names)):  # small-loop(the freed kinds)
        var keys = List[String]()
        var values = List[SchemaValue]()
        if names[k] == "Generator":
            keys.append(String("seed"))
            values.append(_int(0))
        var mask = _mask_of(names[k], keys^, values^)
        require((mask & CAPI_GIL_FREE) != 0 and (mask & _STATE_LOCKED) != 0,
                names[k] + " carries MEMBER_GIL_FREE | MEMBER_STATE_LOCKED (mask " + String(mask) + ")")


def test_item6_traced_kinds_off_the_process_lock() raises:
    # (core11 item 6; was checks/native_tests/core11_check.mojo, the masks read in place) the recurrent models and the
    # CNN layers that keep no other state's words run under their own lock; the CNN layers that keep a session
    # tensor's words for a later backward (Conv, BatchNorm, BasicBlock) stay
    var both = CAPI_GIL_FREE | _STATE_LOCKED
    var free: List[String] = ["LSTMRegressor", "LSTMClassifier", "Dropout2d"]
    for k in range(len(free)):  # small-loop(the freed kinds)
        require((_mask_of(free[k], List[String](), List[SchemaValue]()) & both) == both, free[k] + " carries both bits")
    var pool_keys: List[String] = ["kernel_size"]
    var pool_values = List[SchemaValue]()
    pool_values.append(_int(2))
    require((_mask_of(String("MaxPool2d"), pool_keys^, pool_values^) & both) == both, "MaxPool2d carries both bits")
    var conv_keys: List[String] = ["in_channels", "out_channels", "kernel_size"]
    var conv_values = List[SchemaValue]()
    for _ in range(3):  # small-loop(three ones)
        conv_values.append(_int(1))
    require((_mask_of(String("Conv2d"), conv_keys^, conv_values^) & _STATE_LOCKED) == 0,
            "Conv2d stays on the process lock (its kept session tensor words)")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

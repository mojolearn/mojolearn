# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CALL'S KEYWORD ARRAYS THAT LIE ON THE DEVICE (lane w1183): the one place a tensor a session lends as a keyword of an
estimator's method (`net.predict(X, h_0=state)`) becomes a slot of the hand-off store, for every family.

  THE CALLER (autograd/member_node.mojo `member_call`) gives such a tensor as an entry of the call's array block under the
  keyword's name, its dtype word marked as the session's own (core/device_array_rule.mojo DEVICE_ARRAY_OWN), its address
  the device record; which keywords, `member_keyword_lent` says, to the session and here alike.
  THE SLOT holds the elements as float32 words, copied device to device once (int32 and float64 ones each rounded once
  there, as the host's cast rounds them), and is freed with the call (`MemberLent`).
  A FIT'S keyword arrays are declared arrays of its block: the entry's address becomes the slot's address word, below 0,
  its dtype float32, and the member reads the word where it reads a host address.
  ANY OTHER METHOD'S are parameters its schema packs into the call's option words: the entry leaves the block and joins the
  named values in the slot form (core/member_lent.mojo THE SLOT FORM), whose header names the slot.
  A SCORE whose X or targets are on the host is computed there: its keyword arrays come home, once each and counted.

COST: a call that is lent no such array has met one compare of its family (capi/mojolearn_core_capi.mojo). No state."""
from core.device_array_rule import DEVICE_ARRAY_OWN, member_keyword_lent
from core.device_route import DeviceRoute
from core.dlpack_in import own_lend_keyword
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_device_io import (
    MemberHandoff, MemberLent, member_handoff_free, member_handoff_home, member_handoff_new, member_x_word, member_y_floats,
)
from core.member_lent import lent_slot
from core.member_predict_dst import member_handoff_narrowed
from core.member_schema_types import SCHEMA_VALUE_ARRAY, SchemaValue

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


struct KeywordSlots(Movable):
    """The addresses and dtype words of a call's array block, its lent entries' in the slot form; empty, and nothing
    allocated, for a block with none."""
    var at: List[Int]
    var dtypes: List[Int64]

    def __init__(out self):
        self.at = List[Int]()
        self.dtypes = List[Int64]()


def _floats(route: DeviceRoute, mut one: MemberLent) raises:
    """The slot of int32 or float64 elements `one` owns replaced by one of float32 words, each rounded once on the device, as
    the host's cast rounds it. One launch, one wait."""
    var made = MemberHandoff()
    if one.slot.dtype == MEMBER_I32:
        made = member_y_floats(route, one.slot.view())
    else:
        made = member_handoff_new(route, one.slot.rows, one.slot.cols)
        member_handoff_narrowed(route, one.slot, member_x_word(made.view()), one.slot.rows * one.slot.cols)
    swap(one.slot, made)
    member_handoff_free(made)


def member_keyword_slots(route: DeviceRoute, family: Int, declares: Bool, there: Bool, names: List[String], arrays: Int,
                         dtypes: Int, mut lent: List[MemberLent], mut keys: List[String], mut values: List[SchemaValue],
                         mut block: KeywordSlots) raises -> Int:
    """The entries `names` of a call's array block (`arrays`, `dtypes`: its words) that a session lent as keywords, each in a
    slot `lent` owns (module note). `declares`: the method's arrays are its block's, whose words are then `block`'s; else the
    keywords join `keys` and `values`. `there` False: the call is computed on the host. Returns how many entries are still
    the block's. Once per call of a family that has such a keyword and is given an array."""
    var left = len(names)
    for i in range(len(names)):  # small-loop(the arrays of one call)
        if (Int(_I64P(unsafe_from_address=dtypes)[unsafe_offset=i]) & DEVICE_ARRAY_OWN) == 0 or not member_keyword_lent(
                family, names[i]):
            continue
        var dtype = MEMBER_F32
        var count = 0
        var cols = 0
        var at = own_lend_keyword(_IntP(unsafe_from_address=arrays)[unsafe_offset=i], names[i], dtype, count, cols)
        lent.append(MemberLent(route, at, count, 1, dtype))
        var k = len(lent) - 1
        if dtype != MEMBER_F32:
            _floats(route, lent[k])
        var word = member_x_word(lent[k].slot.view())
        if declares:
            if len(block.at) == 0:
                for j in range(len(names)):  # small-loop(as above: the block's words, copied once)
                    block.at.append(_IntP(unsafe_from_address=arrays)[unsafe_offset=j])
                    block.dtypes.append(_I64P(unsafe_from_address=dtypes)[unsafe_offset=j])
            block.at[i] = word
            block.dtypes[i] = Int64(MEMBER_F32)
            continue
        keys.append(names[i].copy())
        if there:
            values.append(lent_slot(word, count, cols))
        else:
            var home = member_handoff_home(route, lent[k].slot.view())
            var numbers = List[Float64](capacity=count)
            for j in range(count):  # native input marshaling: one keyword's elements, once per such score
                numbers.append(Float64(home[j]))
            values.append(SchemaValue(SCHEMA_VALUE_ARRAY, numbers^, cols, List[String]()))
        left -= 1
    return left

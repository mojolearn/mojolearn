# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PUBLIC FUNCTION OF THE LIBRARY CALLED BY ITS NAME from inside a family, over the exported C functions (core/verify_c.mojo): its arrays where they lie,
on the device or the host, and its settings. So a family composes another one's function without compiling it. The users are control/ and continuation/.

A leaf: it imports the array block, the descriptors and the C functions' own module. The caller keeps the arrays until the call has returned and frees
the RESULT (`verify_c_result_free`). Once a call; a caller in a loop finds the function once (`found`, `run_of`). No state."""
from core.c_array_block import CArrayBlock
from core.device_array_rule import device_lend_record, device_lend_word
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.member_schema_types import SchemaValue
from core.result_store import result_at
from core.verify_c import verify_c_function_call, verify_c_function_find


struct LibraryCall(Movable):
    """A public function's arrays and settings, being put together."""

    var name: String
    var keys: List[String]
    var values: List[SchemaValue]
    var block: CArrayBlock

    def __init__(out self, name: String):
        self.name = name.copy()
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.block = CArrayBlock()

    def setting(mut self, key: String, var value: SchemaValue):
        self.keys.append(key.copy())
        self.values.append(value^)

    def array(mut self, key: String, address: Int, there: Bool, shape: List[Int], dtype: Int = MEMBER_F32):
        """float32 words (or numbers of MEMBER dtype `dtype`) at `address`, in device memory (there) or the host's; the caller keeps them until the call
        has returned."""
        if there:
            self.block.add_described(key, device_lend_record(address, dtype, shape), device_lend_word(dtype), shape)
        else:
            self.block.add(key, address, dtype, shape)

    def number(mut self, key: String, address: Int):
        """The one float64 number at the host's `address`, which the caller keeps until the call has returned."""
        self.numbers(key, address, 1)

    def numbers(mut self, key: String, address: Int, count: Int):
        """`count` float64 numbers at the host's `address`, likewise."""
        self.block.add(key, address, MEMBER_F64, [count])

    def found(self) raises -> Int:
        """The function's own number, for a caller that runs it in a loop (`run_of`)."""
        return verify_c_function_find(self.name)

    def run(self) raises -> Int:
        """The function's RESULT, which the caller frees."""
        return self.run_of(self.found())

    def run_of(self, function: Int) raises -> Int:
        """`run` of a function that was found before."""
        var handle = verify_c_function_call(function, self.keys, self.values, self.block.keys, self.block.datas,
                                            self.block.ranks, self.block.shapes, self.block.dtypes, 0, 0)
        _ = len(self.block.extents)  # read through their addresses during the call
        _ = len(self.block.descs)
        return handle


def library_field(handle: Int, name: String) raises -> Int:
    """The place of field `name` among a RESULT's."""
    var made = result_at(handle)
    for k in range(len(made[].arrays)):  # small-loop(a RESULT's fields)
        if made[].arrays[k].name == name:
            return k
    raise Error("RuntimeError: mojolearn core: a function of the library answered no '" + name + "'")

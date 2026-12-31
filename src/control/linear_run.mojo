# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR FUNCTIONS OF A CONTROL CALL, COMPOSED OF THE LIBRARY'S OWN (lane w1296): `LinearRun`, one call's matrices on this column's linear
algebra kit (x_decomp/linalg_ops_kit_run.mojo: products, one LU solve, stacking), and its calls of public functions through the library's
exported C functions (core/verify_c.mojo, as metrics/silhouette_forms.mojo makes them), so each is that function's one body on this library's
device and no unit compiles another:

  the Riccati equations       linalg.solve_continuous_are, linalg.solve_discrete_are
  the Lyapunov equations      linalg.solve_continuous_lyapunov, linalg.solve_discrete_lyapunov
  eigenvalues, exponentials   linalg.eigvals, linalg.expm;  a factor  linalg.cholesky;  a quadratic program  optimize.solve_qp

ON THE DEVICE a matrix goes from one to the next by a device copy: the kit's words into a buffer of the call's, lent to the function by address,
and its answer, which stays there, into the kit. Nothing of a matrix comes home but what a function here decides by, and it says which.

LIFETIMES. A lent buffer and a RESULT live until `close`; the caller's host arrays are read in place by the kit. No state outside the call.
UNSAFE MEMORY OPERATIONS: the addresses the kit and the C functions take."""
from std.memory import unsafe_memcpy
from core.c_array_block import CArrayBlock
from core.device_array_rule import device_lend_record, device_lend_word
from core.device_lent import LentAnswers
from core.member_dtypes import MEMBER_F32
from core.member_schema_types import SchemaValue
from core.result_store import result_at
from core.verify_c import verify_c_function_call, verify_c_function_find, verify_c_result_free
from core.entry_table import EntryRef, entry_ref_call
from core.native_descriptor_abi import NativeDescriptorCall
from x_decomp.descriptor_schema import XD_CAPABILITIES
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_SCALE, OP_SUB

comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _FP = MutPointer[Float32, MutUntrackedOrigin]
#: the address slot the route row fills with the column's linear algebra table (control/function_rows_control.mojo)
comptime LIN_FN_XD = 1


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

    def array(mut self, key: String, address: Int, there: Bool, shape: List[Int]):
        """float32 words at `address`, in device memory (there) or the host's; the caller keeps them until the call has returned."""
        if there:
            self.block.add_described(key, device_lend_record(address, MEMBER_F32, shape), device_lend_word(MEMBER_F32), shape)
        else:
            self.block.add(key, address, MEMBER_F32, shape)

    def run(self) raises -> Int:
        """The function's RESULT, which the caller frees."""
        var handle = verify_c_function_call(verify_c_function_find(self.name), self.keys, self.values, self.block.keys, self.block.datas,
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
    raise Error("RuntimeError: mojolearn.control: a function of the library answered no '" + name + "'")


struct LinearRun(Movable):
    var kit: LinKit
    var rooms: LentAnswers
    var results: List[Int]

    def __init__(out self, a: _IP) raises:
        """The kit over the column's table, whose resolved C function the route row put at address LIN_FN_XD."""
        if a[unsafe_offset=LIN_FN_XD] == 0:
            raise Error("RuntimeError: mojolearn control entry: the request names no linear algebra table")
        var table = EntryRef(MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=LIN_FN_XD])[unsafe_offset=0], 0)
        self.kit = LinKit(table, entry_ref_call(table, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]()))
        self.rooms = LentAnswers(True)
        self.results = List[Int]()

    def close(mut self):
        """Every buffer and RESULT of the call given back; never raises."""
        self.kit.close()
        for k in range(len(self.results)):  # small-loop(the call's functions: a handful)
            verify_c_result_free(self.results[k])
        self.results.clear()

    # ---- matrices

    def matrix(mut self, address: Int, there: Bool, rows: Int, cols: Int) raises -> Int:
        return self.kit.lend(address, rows, cols) if there else self.kit.borrow(address, rows, cols)

    def give(mut self, m: Int, address: Int, there: Bool) raises:
        """The matrix's words as the answer at `address`."""
        if address == 0 or self.kit.n(m) == 0:
            return
        if there:
            self.kit.land(m, address)
            return
        var count = self.kit.n(m)
        unsafe_memcpy(dest=_FP(unsafe_from_address=address), src=self.kit.ptr(m), count=count)

    def times(mut self, a: Int, b: Int, ta: Bool = False, tb: Bool = False) raises -> Int:
        return self.kit.mm(a, b, ta=ta, tb=tb)

    def plus(mut self, a: Int, b: Int) raises -> Int:
        return self.kit.ew(OP_ADD, a, b)

    def less(mut self, a: Int, b: Int) raises -> Int:
        return self.kit.ew(OP_SUB, a, b)

    def scaled(mut self, a: Int, by: Float64) raises -> Int:
        return self.kit.ew(OP_SCALE, a, scalar=by)

    def solved(mut self, a: Int, b: Int, words: String) raises -> Int:
        """a^-1 b; `words`: what a singular a is told."""
        var singular = False
        var x = self.kit.gesv(a, b, singular)
        if singular:
            raise Error("LinAlgError: " + words)
        return x

    def beside(mut self, a: Int, b: Int) raises -> Int:
        return self.kit.hstack2(a, b)

    def over(mut self, a: Int, b: Int) raises -> Int:
        """a above b: two runs of words, one behind the other."""
        var rows = self.kit.r(a) + self.kit.r(b)
        var cols = self.kit.c(a)
        var one = self.kit.reshape(a, 1, self.kit.n(a))
        var two = self.kit.reshape(b, 1, self.kit.n(b))
        var both = self.kit.hstack2(one, two)
        return self.kit.reshape(both, rows, cols)

    def rows(mut self, a: Int, first: Int, count: Int) raises -> Int:
        """Rows first .. first + count - 1 of a: one run of its words."""
        var cols = self.kit.c(a)
        var line = self.kit.reshape(a, 1, self.kit.n(a))
        var part = self.kit.take_cols(line, first * cols, (first + count) * cols)
        return self.kit.reshape(part, count, cols)

    # ---- the library's functions

    def lend(mut self, mut call: LibraryCall, key: String, m: Int, shape: List[Int]) raises:
        """The matrix m as array `key` of a call, in `shape`."""
        if self.kit.resident:
            var at = self.rooms.room(self.kit.n(m))
            self.kit.land(m, at)
            call.array(key, at, True, shape)
        else:
            call.array(key, self.kit.addr(m), False, shape)

    def called(mut self, name: String, keys: List[String], matrices: List[Int]) raises -> Int:
        """Function `name` of matrices; its RESULT, held for the call."""
        var call = LibraryCall(name)
        for k in range(len(keys)):  # small-loop(the function's arrays)
            self.lend(call, keys[k], matrices[k], [self.kit.r(matrices[k]), self.kit.c(matrices[k])])
        return self.ran(call)

    def ran(mut self, call: LibraryCall) raises -> Int:
        var handle = call.run()
        self.results.append(handle)
        return handle

    def answer(mut self, handle: Int, name: String, rows: Int, cols: Int) raises -> Int:
        """Field `name` of a RESULT as a rows x cols matrix (a complex64 one: two columns a number)."""
        var made = result_at(handle)
        var k = library_field(handle, name)
        if made[].arrays[k].on_device():
            return self.kit.lend(made[].arrays[k].device_word(0), rows, cols)
        return self.kit.borrow(Int(made[].arrays[k].data.unsafe_ptr()), rows, cols)

    def function(mut self, name: String, keys: List[String], matrices: List[Int], field: String, rows: Int, cols: Int) raises -> Int:
        """`called`, and its one answer."""
        var handle = self.called(name, keys, matrices)
        return self.answer(handle, field, rows, cols)

    def eigenvalues(mut self, a: Int) raises -> Int:
        """linalg.eigvals of a square matrix, (n, 2): real and imaginary parts."""
        var n = self.kit.r(a)
        return self.function(String("linalg.eigvals"), [String("a")], [a], String("w"), n, 2)

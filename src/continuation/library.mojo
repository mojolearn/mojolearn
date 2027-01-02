# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE CONTINUATION ASKS OF THE LIBRARY, by name (core/library_call.mojo), so that no eigenvalue, integrator or Krylov kernel is compiled here:

  linalg.eigvals                       the eigenvalues of a stack of matrices: every point of every branch in one call
  integrate.forward_sensitivity        the orbits of a round: a batch of starts of the scaled equation (continuation/program.mojo `orbit_record`) over
                                       s from 0 to 1, the ends and their derivatives in the starts, each orbit in steps of its own
  sparse.linalg.operator_jacobian      J of a large state by its products, made once; a solve's args= are the point
  sparse.linalg.gmres, .eigs           J x = b, and the eigenvalues of the largest real parts

The matrices of linalg.eigvals are float64; every other array is float32, two a word of the call's own 64-bit arrays. Each is lent where it lies. `Held` owns the RESULTs until the call has ended. No state outside
the call. Unsafe memory operations: the addresses the C functions take."""
from core.library_call import LibraryCall, library_field
from core.member_dtypes import MEMBER_F64, MEMBER_U32
from core.member_schema_types import (
    SCHEMA_VALUE_BOOL, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SchemaValue,
)
from core.result_store import result_at
from core.verify_c import verify_c_free, verify_c_new, verify_c_result_free
from continuation.program import orbit_record, state_record
from usermodel.lower import UmRecord
from usermodel.record_value import um_record_tree


struct Held(Movable):
    """RESULTs of other functions, kept as long as this value."""
    var handles: List[Int]

    def __init__(out self):
        self.handles = List[Int]()

    def __deinit__(deinit self):
        for k in range(len(self.handles)):  # small-loop(a call's functions: a handful)
            verify_c_result_free(self.handles[k])

    def keep(mut self, handle: Int):
        self.handles.append(handle)

    def last_freed(mut self):
        """The last one's words are read no more."""
        verify_c_result_free(self.handles.pop())


def _whole(value: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), String(""))


def _real(value: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, value, String(""))


def _text(var value: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value^)


def _state(value: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_ESTIMATOR, 0.0, Int64(value), String(""))


def _objective(record: UmRecord, mut family: Int) raises -> Int:
    """The state of a UserObjective over the program `record`, which the caller frees (`verify_c_free(family, state)`)."""
    var keys: List[String] = [String("program")]
    var values = List[SchemaValue]()
    values.append(um_record_tree(record))
    return verify_c_new(String("UserObjective"), keys, values, family)


def answer_at(handle: Int, name: String, mut there: Bool) raises -> Int:
    """The address of a RESULT's field; `there`: on the device."""
    var made = result_at(handle)
    var k = library_field(handle, name)
    there = made[].arrays[k].on_device()
    return made[].arrays[k].device_word(0) if there else Int(made[].arrays[k].data.unsafe_ptr())


def eigenvalues_of(mut held: Held, stack: Int, there: Bool, count: Int, n: Int, mut on: Bool) raises -> Int:
    """The address of the eigenvalues of `count` matrices of float64 numbers, complex128, (count, n): two 64-bit words each."""
    var call = LibraryCall(String("linalg.eigvals"))
    call.array(String("a"), stack, there, [count, n, n], MEMBER_F64)
    call.setting(String("dtype"), _text(String("float64")))
    var handle = call.run()
    held.keep(handle)
    return answer_at(handle, String("w"), on)


struct OrbitSolver(Movable):
    """integrate.forward_sensitivity over one scaled equation."""
    var function: Int
    var family: Int
    var state: Int
    var method: String
    var rtol: Float64
    var atol: Float64
    #: the numbers a start holds
    var m: Int

    def __init__(out self, record: UmRecord, n: Int, k: Int, var method: String, rtol: Float64, atol: Float64, where: String) raises:
        var orbit = orbit_record(record, n, k, where)
        self.function = LibraryCall(String("integrate.forward_sensitivity")).found()
        var family = 0
        self.state = _objective(orbit, family)
        self.family = family
        self.method = method^
        self.rtol = rtol
        self.atol = atol
        self.m = n + 1 + k

    def __deinit__(deinit self):
        try:
            verify_c_free(self.family, self.state)
        except:
            pass

    def returns(self, mut held: Held, starts: Int, there: Bool, orbits: Int, mut ends: Int, mut slopes: Int, mut on: Bool) raises:
        """The addresses of y, (orbits, m, 1), and dy, (orbits, m, m, 1), at s = 1."""
        var span: List[Float64] = [0.0, 1.0]
        var at: List[Float64] = [1.0]
        var call = LibraryCall(String("integrate.forward_sensitivity"))
        call.setting(String("fun"), _state(self.state))
        call.setting(String("method"), _text(self.method.copy()))
        call.setting(String("rtol"), _real(self.rtol))
        call.setting(String("atol"), _real(self.atol))
        call.setting(String("wrt"), _text(String("y0")))
        call.numbers(String("t_span"), Int(span.unsafe_ptr()), 2)
        call.array(String("y0"), starts, there, [orbits, self.m])
        call.numbers(String("t_eval"), Int(at.unsafe_ptr()), 1)
        var handle = call.run_of(self.function)
        _ = len(span)  # read through their addresses during the call
        _ = len(at)
        held.keep(handle)
        var both = False
        ends = answer_at(handle, String("y"), on)
        slopes = answer_at(handle, String("dy"), both)


struct LargeSettings(ImplicitlyCopyable, Movable):
    """What gmres and eigs are asked with."""
    var rtol: Float64
    var restart: Int
    var maxiter: Int
    var nev: Int
    #: 0: eigs' own
    var ncv: Int
    var eigs_maxiter: Int

    def __init__(out self):
        self.rtol = 0.0
        self.restart = 0
        self.maxiter = 0
        self.nev = 0
        self.ncv = 0
        self.eigs_maxiter = 0

    def basis(self, n: Int) -> Int:
        """The vectors of eigs' basis, for a state of n numbers: its own choice is max(2 k + 1, 20)."""
        return self.ncv if self.ncv != 0 else min(n, max(2 * self.nev + 1, 20))


struct LargeSolver(Movable):
    """The solves with J of a state too large for an elimination by one thread."""
    var n: Int
    var k: Int
    var gmres: Int
    var eigs: Int
    var operator: List[UInt32]
    var asked: LargeSettings

    def __init__(out self, record: UmRecord, n: Int, k: Int, asked: LargeSettings) raises:
        self.n = n
        self.k = k
        self.asked = asked
        self.gmres = LibraryCall(String("sparse.linalg.gmres")).found()
        self.eigs = LibraryCall(String("sparse.linalg.eigs")).found()
        var family = 0
        var state = _objective(state_record(record), family)
        var point = List[Float32](length=n, fill=Float32(0))  # (every solve gives the point itself)
        var args = List[Float32](length=max(k, 1), fill=Float32(0))
        var call = LibraryCall(String("sparse.linalg.operator_jacobian"))
        call.setting(String("f"), _state(state))
        call.array(String("x"), Int(point.unsafe_ptr()), False, [n])
        if k > 0:
            call.array(String("args"), Int(args.unsafe_ptr()), False, [k])
        self.operator = List[UInt32]()
        try:
            var handle = call.run()
            var made = result_at(handle)
            var field = library_field(handle, String("operator"))
            var words = made[].arrays[field].count()
            var src = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(made[].arrays[field].data.unsafe_ptr()))
            self.operator.reserve(words)
            for i in range(words):  # admission: the operator's words, once a call
                self.operator.append(src[unsafe_offset=i])
            verify_c_result_free(handle)
        finally:
            verify_c_free(family, state)
        _ = len(point)  # read through their addresses during the call
        _ = len(args)

    def _asked(self, name: String, point: Int, there: Bool) -> LibraryCall:
        """A function of the operator at `point`: the state's numbers, then args'."""
        var call = LibraryCall(name)
        call.block.add(String("A"), Int(self.operator.unsafe_ptr()), MEMBER_U32, [len(self.operator)])
        call.array(String("args"), point, there, [self.n + self.k])
        return call^

    def solved(self, mut held: Held, point: Int, b: Int, there: Bool, mut on: Bool) raises -> Int:
        """The address of x with J x = b, n numbers."""
        var call = self._asked(String("sparse.linalg.gmres"), point, there)
        call.array(String("b"), b, there, [self.n])
        call.setting(String("rtol"), _real(self.asked.rtol))
        call.setting(String("restart"), _whole(min(self.asked.restart, self.n)))
        call.setting(String("maxiter"), _whole(self.asked.maxiter))
        var handle = call.run_of(self.gmres)
        held.keep(handle)
        return answer_at(handle, String("x"), on)

    def rightmost(self, mut held: Held, point: Int, there: Bool, mut on: Bool) raises -> Int:
        """The address of the `nev` eigenvalues of the largest real parts, complex64; 0, and nothing held: the iteration did not converge."""
        var call = self._asked(String("sparse.linalg.eigs"), point, there)
        call.setting(String("k"), _whole(self.asked.nev))
        call.setting(String("which"), _text(String("LR")))
        call.setting(String("return_eigenvectors"), SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))
        if self.asked.ncv != 0:
            call.setting(String("ncv"), _whole(self.asked.ncv))
        if self.asked.eigs_maxiter != 0:
            call.setting(String("maxiter"), _whole(self.asked.eigs_maxiter))
        var handle = 0
        try:
            handle = call.run_of(self.eigs)
        except problem:
            if String(problem).find("No convergence") < 0:  # (spectral/sparse_eigs_run.mojo's words; another refusal is the caller's)
                raise problem^
            return 0
        held.keep(handle)
        return answer_at(handle, String("w"), on)

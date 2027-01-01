# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One function of the optimize table called by another (lane w750, 2026-12-23): scipy's older names (fmin, leastsq, brent,
...) and the polishing step of its global searches are minimize, minimize_scalar and least_squares with another
signature, so they build that function's own request (optimize/optimize_fn_entry.mojo's layout), run it as it is and
answer its fields under their names. Python-free, no state; once per call."""
from core.device_write import DEVICE_ARRAY_BIT  # lane w1267: `lend_there` (what `on_device` reads of a dtype word)
from core.device_lent import lent_home, words_home  # lane w1278: one word of an answer that an inner solve left on the device
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_U8
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import RESULT_LAYOUT_DEVICE
from core.result_store import ResultArray, result_at, result_field, result_release
from optimize.fn_shared import A_ARGS, A_RULE_ARGS, F_ARGS, F_RULE_ARGS, I_ARGS, I_RULE_ARGS, S_ARGS, opt_args_there
from optimize.lent_parts import I_ARGS_COUNT, I_ARGS_THERE, I_DTYPE, S_ARGS_COUNT, S_ARGS_THERE, S_DTYPE
from optimize.lsq_fn_entry import OPTIMIZE_FN_LEAST_SQUARES
from optimize.optimize_fn_entry import OPTIMIZE_FN_ADDRESSES, OPTIMIZE_FN_FLOATS, OPTIMIZE_FN_INTS
from optimize.scalar_fn_entry import OPTIMIZE_FN_MINIMIZE_SCALAR
from optimize.seam_inner import seam_optimize_inner
from optimize.search_request import S_TABLE, SearchCall, SearchNotes

comptime _MINIMIZE = 3
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


struct InnerCall(Movable):
    """The request words of one call of the optimize table, and its RESULT once it ran (freed by `done`)."""

    var a: List[Int]
    var q: List[Int]
    var f: List[Float64]
    var keys: List[UInt8]  # the options' keys, joined by chr(31)
    var values: List[Float64]
    var rule_words: List[Float64]  # the constraint program's args, where `rule_args` made them
    var handle: Int

    def __init__(out self):
        self.rule_words = List[Float64]()
        self.a = List[Int](length=OPTIMIZE_FN_ADDRESSES, fill=0)
        self.q = List[Int](length=OPTIMIZE_FN_INTS, fill=0)
        self.f = List[Float64](length=OPTIMIZE_FN_FLOATS, fill=0.0)
        self.keys = List[UInt8]()
        self.values = List[Float64]()
        self.handle = 0

    def array(mut self, slot: Int, call: SearchCall, source: Int):
        """The caller's array `source` as this request's array `slot`."""
        self.a[slot] = call.a[unsafe_offset=source]
        self.q[slot] = call.q[unsafe_offset=source]
        if slot == 0:  # x0, the one array an older name marks "device_read" (lane w922): its dtype word goes with it
            self.q[I_DTYPE] = call.q[unsafe_offset=S_DTYPE + source]
        for k in range(8):  # small-loop(the extents of one array)
            self.q[8 + 8 * slot + k] = call.q[unsafe_offset=8 + 8 * source + k]

    def args(mut self, call: SearchCall):
        """The caller's args as this request's (fn_shared.mojo `opt_args`)."""
        self.a[A_ARGS] = call.a[unsafe_offset=A_ARGS]
        self.f[F_ARGS] = call.f[unsafe_offset=F_ARGS]
        self.q[I_ARGS_THERE] = call.q[unsafe_offset=S_ARGS_THERE]  # (lane w1318: where they lie goes with them)
        self.q[I_ARGS_COUNT] = call.q[unsafe_offset=S_ARGS_COUNT]
        for k in range(9):  # small-loop(the rank and the extents)
            self.q[I_ARGS + k] = call.q[unsafe_offset=S_ARGS + k]

    def rule_args(mut self, call: SearchCall) raises:
        """The caller's consargs as minimize's constraint program's args; None: args (scipy's fmin_cobyla)."""
        var own = call.a[unsafe_offset=A_RULE_ARGS] != 0 or call.q[unsafe_offset=I_RULE_ARGS] != 0  # (an empty tuple has a rank: no args)
        if not own and opt_args_there(call.q, S_ARGS) > 0:
            # (lane w1318: args on the device: the constraint's program is made on the host, so they come home, once, counted)
            var home = call.args()
            for k in range(len(home)):  # admission: args' numbers
                self.rule_words.append(Float64(home[k]))
            self.a[A_RULE_ARGS] = Int(self.rule_words.unsafe_ptr())
            self.q[I_RULE_ARGS] = 1
            self.q[I_RULE_ARGS + 1] = len(home)
            return
        self.a[A_RULE_ARGS] = call.a[unsafe_offset=A_RULE_ARGS if own else A_ARGS]
        self.f[F_RULE_ARGS] = call.f[unsafe_offset=F_RULE_ARGS if own else F_ARGS]
        for k in range(9):  # small-loop(the rank and the extents)
            self.q[I_RULE_ARGS + k] = call.q[unsafe_offset=(I_RULE_ARGS if own else S_ARGS) + k]

    def lend(mut self, slot: Int, words: List[Float32], shape: List[Int]):
        """A list of the caller's as array `slot`; the caller names it again after the run."""
        self.a[slot] = Int(words.unsafe_ptr())
        self.q[slot] = len(shape)
        for k in range(len(shape)):  # small-loop(the extents of one array)
            self.q[8 + 8 * slot + k] = shape[k]

    def lend_there(mut self, address: Int, shape: List[Int]):
        """x0 (array 0) of float32 words that lie at device `address` (lane w1267), in the form a caller's own lent x0
        comes in (`array`: the address, and the dtype word that says where it lies): the entry reads them there (lane
        w922) and leaves on the device what it leaves there for such a call. The caller keeps the words to the run's end."""
        self.a[0] = address
        self.q[0] = len(shape)
        self.q[I_DTYPE] = MEMBER_F32 | DEVICE_ARRAY_BIT
        for k in range(len(shape)):  # small-loop(the extents of one array)
            self.q[8 + k] = shape[k]

    def option(mut self, key: String, value: Float64):
        if len(self.values) > 0:
            self.keys.append(UInt8(31))
        var bytes = key.as_bytes()
        for k in range(len(bytes)):  # small-loop(one key's bytes)
            self.keys.append(bytes[k])
        self.values.append(value)

    def _run(mut self, operation: Int) raises:
        if len(self.values) > 0:
            self.a[8] = Int(self.values.unsafe_ptr())
            self.a[9] = Int(self.keys.unsafe_ptr())
            self.q[82] = len(self.values)
            self.q[83] = len(self.keys)
        var answer = List[Int](length=1, fill=0)
        var aa = Int(self.a.unsafe_ptr())
        var pp = Int(self.q.unsafe_ptr())
        var ff = Int(self.f.unsafe_ptr())
        var at = Int(answer.unsafe_ptr())
        seam_optimize_inner(operation, aa, pp, ff, at)  # (optimize/inner_run.mojo; the optimize unit's in a split library)
        self.handle = answer[0]
        _ = len(self.rule_words)  # read through its address by the run

    def minimize(mut self, call: SearchCall, fun: Int, method: Int) raises:
        """minimize(UserObjective, x0 = array 0, method); the bounds are array 4, (n, 2)."""
        self.a[S_TABLE] = call.a[unsafe_offset=S_TABLE]
        self.args(call)
        self.f[14] = 1.0  # an inner request (optimize_fn_entry.mojo _F_INNER)
        self.q[72] = fun
        self.q[79] = method
        self.f[4] = -1.0  # no built-in objective
        self._run(_MINIMIZE)

    def minimize_scalar(mut self, call: SearchCall, fun: Int, method: Int) raises:
        """minimize_scalar(UserObjective, bracket = array 0, bounds = array 1, method)."""
        self.args(call)
        self.q[72] = fun
        self.q[79] = method
        self._run(OPTIMIZE_FN_MINIMIZE_SCALAR)

    def least_squares_lm(mut self, call: SearchCall, fun: Int, diag: List[Float64], ftol: Float64, xtol: Float64,
                         gtol: Float64, limit: Int) raises:
        """least_squares(UserObjective, x0 = array 0, method='lm'); `diag`: leastsq's scale factors (empty: the
        columns' norms), x_scale's inverse."""
        self.args(call)
        self.q[72] = fun
        self.q[79] = 1
        self.q[84] = limit
        self.f[0] = max(ftol, 2.220446049250313e-16)  # least_squares refuses a smaller one with 'lm'
        self.f[1] = max(xtol, 2.220446049250313e-16)
        self.f[2] = max(gtol, 2.220446049250313e-16)
        for k in range(3):  # small-loop(the three tolerances are given)
            self.q[81 + k] = 1
        self.f[3] = 1.0  # f_scale
        var scale = List[Float64](capacity=len(diag))
        for k in range(len(diag)):  # admission: the scale factors
            scale.append(1.0 / diag[k])
        if len(diag) > 0:
            self.a[10] = Int(scale.unsafe_ptr())
            self.q[77] = 3
            self.q[78] = len(scale)
        self._run(OPTIMIZE_FN_LEAST_SQUARES)
        _ = len(scale)

    # ---- the answer

    def has(self, name: String) raises -> Bool:
        var result = result_at(self.handle)
        for k in range(len(result[].arrays)):  # small-loop(the fields of one result)
            if result[].arrays[k].name == name:
                return True
        return False

    def field(self, name: String, renamed: String) raises -> ResultArray:
        """A field of the answer under the caller's name, moved out of it (each is asked for once): its bytes are not
        copied, and one whose words lie on the device (lane w922) has one owner, not the answer that `done` frees."""
        var result = result_at(self.handle)
        var f = ResultArray(String("@moved"), MEMBER_U8, 1, 0, 0, List[UInt8]())
        swap(f, result[].arrays[result_field(result, name)])
        f.name = renamed.copy()
        return f^

    def whole(self, name: String) raises -> Int:
        """An int32 or a byte scalar of the answer. Lane w1278: of a request whose x0 lies on the device (`lend_there`) the
        function leaves its counts there as int32 words (optimize/row_answers.mojo `wholes`): that one word, the run's own,
        is read with one wait (optimize/asked_walk.mojo `_wholes` reads a batch's the same way). One bit test a read."""
        var result = result_at(self.handle)
        ref f = result[].arrays[result_field(result, name)]
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if f.on_device():
                if (f.dtype & ~RESULT_LAYOUT_DEVICE) != MEMBER_I32:
                    raise Error("RuntimeError: mojolearn core: an inner solve left '" + name + "' on the device in dtype "
                                + String(f.dtype & ~RESULT_LAYOUT_DEVICE) + ", which is no int32")
                return Int(words_home[DType.int32](f.device_word(0), 1)[0])
        if f.dtype == MEMBER_U8:
            return Int(f.data[0])
        return Int(_I32P(unsafe_from_address=Int(f.data.unsafe_ptr()))[unsafe_offset=0])

    def number(self, name: String, k: Int = 0) raises -> Float32:
        """Word k of a float32 field of the answer; of one the function left on the device (lane w1278, as `whole`) that
        word read with one wait."""
        var result = result_at(self.handle)
        ref f = result[].arrays[result_field(result, name)]
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if f.on_device():
                return words_home[DType.float32](f.device_word(0) + 4 * k, 1)[0]
        return _F32P(unsafe_from_address=Int(f.data.unsafe_ptr()))[unsafe_offset=k]

    def there(self, name: String) raises -> Int:
        """The device address of a field's first word (lane w1278); 0 for a field in host memory, and in a CPU library."""
        var result = result_at(self.handle)
        ref f = result[].arrays[result_field(result, name)]
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if f.on_device():
                return f.device_word(0)
        return 0

    def numbers(self, name: String, count: Int) raises -> List[Float32]:
        """The first `count` words of a float32 field of the answer, on the host."""
        var result = result_at(self.handle)
        ref f = result[].arrays[result_field(result, name)]
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if f.on_device():  # (lane w1318: `data` holds no words of such a field. A vector, so counted, as a lent array is)
                return lent_home(f.device_word(0), count)
        var l = List[Float32](capacity=count)
        l.extend(Span(unsafe_ptr=_F32P(unsafe_from_address=Int(f.data.unsafe_ptr())), length=count))
        return l^

    def done(mut self, mut notes: SearchNotes) raises:
        """The answer's notices taken over, the answer freed."""
        notes.take(self.handle)
        result_release(self.handle)
        self.handle = 0

# SPDX-License-Identifier: Apache-2.0
"""The shared steps of the parity_c_* checks, LINKED (lane w22-core, 2026-12-12; helper module, no `main`).

Was src/checks/native_tests/parity_c_common.mojo (lane checks-c, 2026-12-09), which drove the core's member code in
place (core/member_host_door.mojo `member_host_call_result`, core/member_state_ops.mojo `member_state_fit` and
`member_state_outputs`, core/member_digest.mojo, core/member_used.mojo), so every parity_c program compiled most of the
core. Here the same steps, under the same names and with the same arguments and answers, are the C library's entries
reached through the Mojo adapter (mojo_api/member.mojo `Member`), as native.parity_b_common does for the parity_b
checks: the program LINKS the built library (src/mojo_api/LINKING.md) and imports nothing of core/, capi/ or a family
directory.

  THE LAYER-CALL ARGUMENT FORMS. A Sequential is built by its layer METHODS called by name (each an X-less method whose
  query word the C entry takes as flags = query + 1), the keywords by NAME:
      Sequential(input_shape=(3, 4)).linear(4).leaky_relu(0.2)
  is here
      var m = seq_new(ints2(3, 4)); add_ok(m, "linear", kw_int("out_features",4)); add_ok(m, "leaky_relu",
      kw_float("negative_slope", 0.2))
  and `add_refusal` answers the method's refusal words ("" when it was added). `Sequential.layers` is the core's one
  RESULT: field "<i>.0" the layer's name; a code below 9 "<i>.1" arg0, "<i>.2" arg1, "<i>.3" its float; every other
  layer "<i>.1" its six integer arguments and "<i>.2" its float. `layers_of` reads it into a `Layers`.

  ARRAY BLOCKS (contract C54 / C59). A method with an array block takes its arrays in the DECLARED order (or by the
  caller's names: load_state_dict's mapping): `Block` holds their bytes, shapes and dtype words alive for the call, and
  hands them to the adapter's one packer (mojo_api/capi_pack.mojo `CArrays`, any rank; an absent optional array at
  address 0, `repeat` the same caller array at its own address again). An array the call writes in place (an
  optimizer's params, clip_grad_norm_'s grads) is read back from `block.bytes`.

  THE ANSWER. A call keeps every public field of its RESULT in order (`ResultArray`: name, dtype, rank, rows x cols,
  bytes, `shape` above rank 2); a method's SCALAR output the core answers as the call's value word (Sequential.
  train_step's loss: rank 0 in mojolearn_estimator_method_output and no field of that name) is kept as a float64 field
  of that name, as the in-place helper did; a container output ("shape": a tuple of ints) also gets the form field
  "@count <name>" with the item count the core's "@nesting" lists (`container_ints` reads it; `data_names` and the
  state-dict hand-back skip every "@" field).

Rank-3 inputs (n, steps, features) ride as MemberMatrix.steps (the C entry's steps word, flags >> MOJOLEARN_STEPS_SHIFT).
Every helper names its input lists again after the call that read them through an address (AGENTS.md part 6). One step
per call; serial by nature (a state is used from one thread; a Mojo API call is one call at a time per process).
"""
from std.ffi import external_call
from std.os import getenv, remove
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, ResultArray, pb_new, pb_free, pb_attr, f64s, texts_of, count_of, has_words, _adopt, _give_back, _method_words,
    _field,
)
from mojo_api.member import Member, NamedOutputs
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_OP_FIT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
    DEVICE_CPU, VENDOR_CPU, mojolearn_estimator_method_output,
)
from mojo_api.capi_pack import CArrays, c_text, capi_check

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


# ---------------------------------------------------------------------------------------------------------- values


def int_tuple(values: List[Int]) -> SchemaValue:
    """A tuple of ints (the C library's MOJOLEARN_VALUE_INTEGERS: `numbers` the float64 views, `exact` the int64
    elements, read as ints)."""
    var views = List[Float64](capacity=len(values))
    var exact = List[Int64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a tuple argument: a handful)
        views.append(Float64(values[i]))
        exact.append(Int64(values[i]))
    var v = SchemaValue(views^)
    v.exact = exact^
    return v^


def float_tuple(values: List[Float64]) -> SchemaValue:
    """A tuple of floats (MOJOLEARN_VALUE_TUPLE: `numbers` only, so read as floats)."""
    return SchemaValue(values.copy())


def ints1(a: Int) -> List[Int]:
    var out: List[Int] = [a]
    return out^


def ints2(a: Int, b: Int) -> List[Int]:
    var out: List[Int] = [a, b]
    return out^


def ints3(a: Int, b: Int, c: Int) -> List[Int]:
    var out: List[Int] = [a, b, c]
    return out^


def ints4(a: Int, b: Int, c: Int, d: Int) -> List[Int]:
    var out: List[Int] = [a, b, c, d]
    return out^


def put_ints(mut kw: Kw, key: String, values: List[Int]):
    kw.keys.append(key)
    kw.values.append(int_tuple(values))


def put_floats(mut kw: Kw, key: String, values: List[Float64]):
    kw.keys.append(key)
    kw.values.append(float_tuple(values))


def put_handle(mut kw: Kw, key: String, handle: Int):
    """An estimator keyword (a nested Sequential, a layer specification, a BatchSource, a Program): its state handle,
    which the C entry resolves as it resolves every caller's handle (a live state of this library, else refused in
    the core's words)."""
    var handles: List[Int64] = [Int64(handle)]
    kw.keys.append(key)
    kw.values.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]()))


def put_handles(mut kw: Kw, key: String, handles: List[Int]):
    """An estimator-list keyword (Sequential.parallel(*branches), param_groups): the handles in order, unnamed."""
    var words = List[Int64](capacity=len(handles))
    for i in range(len(handles)):  # small-loop(a few branches)
        words.append(Int64(handles[i]))
    kw.keys.append(key)
    kw.values.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, words^, List[String]()))


def kw_int(key: String, v: Int) -> Kw:
    var kw = Kw()
    kw.put_int(key, v)
    return kw^


def kw_float(key: String, v: Float64) -> Kw:
    var kw = Kw()
    kw.put_float(key, v)
    return kw^


def kw_text(key: String, v: String) -> Kw:
    var kw = Kw()
    kw.put_text(key, v)
    return kw^


def kw_bool(key: String, v: Bool) -> Kw:
    var kw = Kw()
    kw.put_bool(key, v)
    return kw^


def kw_ints(key: String, values: List[Int]) -> Kw:
    var kw = Kw()
    put_ints(kw, key, values)
    return kw^


# ---------------------------------------------------------------------------------------------------------- arrays


struct Block(Movable):
    """A method's ARRAY BLOCK in its declared order (module note): each array's bytes, rank, shape and dtype word; an
    absent optional array is address 0. Alive for the call that reads it (`keep` names its lists)."""
    var bytes: List[List[UInt8]]
    var present: List[Bool]
    var ranks: List[Int64]
    var dims: List[List[Int64]]
    var dtypes: List[Int64]
    # the arrays' names (a method whose arrays are named by the caller: load_state_dict's mapping); `named` False: no
    # names passed (the declared order)
    var keys: List[String]
    var named: Bool
    # `repeat`: array i's address is array same_as[i]'s (-1 or absent: its own bytes)
    var same_as: List[Int]

    def __init__(out self):
        self.bytes = List[List[UInt8]]()
        self.present = List[Bool]()
        self.ranks = List[Int64]()
        self.dims = List[List[Int64]]()
        self.dtypes = List[Int64]()
        self.keys = List[String]()
        self.named = False
        self.same_as = List[Int]()

    def count(self) -> Int:
        return len(self.present)

    def name_last(mut self, name: String):
        """Names the array appended last (every earlier unnamed array keeps an empty name)."""
        while len(self.keys) < len(self.present):  # small-loop(the block's arrays)
            self.keys.append(String(""))
        self.keys[len(self.present) - 1] = name.copy()
        self.named = True

    def raw(mut self, data: List[UInt8], dtype: Int, shape: List[Int]):
        """An array given as its bytes and dtype word (a state_dict field handed back)."""
        self.bytes.append(data.copy())
        self.present.append(True)
        self._shape(shape)
        self.dtypes.append(Int64(dtype))

    def _shape(mut self, shape: List[Int]):
        var d = List[Int64](capacity=len(shape))
        for k in range(len(shape)):  # small-loop(an array's rank)
            d.append(Int64(shape[k]))
        self.ranks.append(Int64(len(shape)))
        self.dims.append(d^)

    def f32(mut self, values: List[Float32], shape: List[Int]):
        """A float32 array, row-major, of `shape`."""
        var b = List[UInt8](length=4 * max(len(values), 1), fill=UInt8(0))
        var p = _F32P(unsafe_from_address=Int(b.unsafe_ptr()))
        for i in range(len(values)):  # small-loop(a check's fixture values)
            p[i] = values[i]
        self.bytes.append(b^)
        self.present.append(True)
        self._shape(shape)
        self.dtypes.append(Int64(MEMBER_F32))

    def f64(mut self, values: List[Float32], shape: List[Int]):
        """The same values as a float64 array (an admission that must refuse or convert a float64 input)."""
        var b = List[UInt8](length=8 * max(len(values), 1), fill=UInt8(0))
        var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(b.unsafe_ptr()))
        for i in range(len(values)):  # small-loop(a check's fixture values)
            p[i] = Float64(values[i])
        self.bytes.append(b^)
        self.present.append(True)
        self._shape(shape)
        self.dtypes.append(Int64(MEMBER_F64))

    def i64(mut self, values: List[Int], shape: List[Int]):
        """An int64 array (class indices, lengths, ids), row-major, of `shape`."""
        var b = List[UInt8](length=8 * max(len(values), 1), fill=UInt8(0))
        var p = _I64P(unsafe_from_address=Int(b.unsafe_ptr()))
        for i in range(len(values)):  # small-loop(a check's fixture values)
            p[i] = Int64(values[i])
        self.bytes.append(b^)
        self.present.append(True)
        self._shape(shape)
        self.dtypes.append(Int64(MEMBER_I64))

    def absent(mut self):
        """An optional array not given (address 0 in its declared place)."""
        self.bytes.append(List[UInt8](length=8, fill=UInt8(0)))
        self.present.append(False)
        self.ranks.append(Int64(0))
        self.dims.append(List[Int64]())
        self.dtypes.append(Int64(MEMBER_F32))

    def repeat(mut self, j: Int):
        """Array j again, at ITS address (the same caller array given twice: a parameter named by two groups)."""
        while len(self.same_as) < len(self.present):  # small-loop(the block's arrays)
            self.same_as.append(-1)
        self.bytes.append(List[UInt8](length=8, fill=UInt8(0)))
        self.present.append(True)
        self.ranks.append(self.ranks[j])
        self.dims.append(self.dims[j].copy())
        self.dtypes.append(self.dtypes[j])
        self.same_as.append(j)

    def carrays(self) raises -> CArrays:
        """The block as the adapter's one packer lays it out (any rank; absent: address 0; repeated: the source's
        address), named by its own names (none: the declared order). The bytes stay in this Block, which the caller
        keeps alive past the call (`keep`)."""
        var names = List[String]()
        if self.named:
            for i in range(len(self.present)):  # small-loop(the block's arrays)
                names.append(self.keys[i].copy() if i < len(self.keys) else String(""))
        return self.carrays_named(names)

    def carrays_named(self, names: List[String]) raises -> CArrays:
        """`carrays` under the caller's `names` (a function's array keys: a list array's key once per item)."""
        var datas = List[Int](capacity=len(self.present))
        var shapes = List[List[Int]](capacity=len(self.present))
        var dtypes = List[Int](capacity=len(self.present))
        for i in range(len(self.present)):  # small-loop(the method's arrays: a handful)
            var src = self.same_as[i] if i < len(self.same_as) else -1
            if src >= 0:
                datas.append(Int(self.bytes[src].unsafe_ptr()))
            else:
                datas.append(Int(self.bytes[i].unsafe_ptr()) if self.present[i] else 0)
            var extents = List[Int](capacity=len(self.dims[i]))
            for k in range(len(self.dims[i])):  # small-loop(an array's rank)
                extents.append(Int(self.dims[i][k]))
            shapes.append(extents^)
            dtypes.append(Int(self.dtypes[i]))
        return CArrays(datas=datas, shapes=shapes, dtypes=dtypes, array_keys=names)

    def keep(self):
        """Named after the call: every list the call read through an address stays alive past it (part 6)."""
        _ = len(self.keys)
        _ = len(self.bytes)
        _ = len(self.ranks)
        _ = len(self.dims)
        _ = len(self.dtypes)


# ---------------------------------------------------------------------------------------------------------- calls


def _scalar_outputs(m: Member, method: String) raises -> List[String]:
    """The method's rank-0 outputs (mojolearn_estimator_method_output): the ones the core may answer as the call's
    value word. Once per call (test side)."""
    var cls = c_text(m.estimator())
    var name = c_text(method)
    var count = Array[Int64, 1](fill=Int64(0))
    capi_check(mojolearn_estimator_method_output(Int(cls.unsafe_ptr()), Int(name.unsafe_ptr()), -1, 0, 0,
                                                 Int(count.unsafe_ptr()), 0, 0))
    var out = List[String]()
    for k in range(Int(count[0])):  # small-loop(the method's outputs: a handful)
        var buf = List[UInt8](length=256, fill=UInt8(0))
        var rank = Array[Int64, 1](fill=Int64(-2))
        capi_check(mojolearn_estimator_method_output(Int(cls.unsafe_ptr()), Int(name.unsafe_ptr()), k,
                                                     Int(buf.unsafe_ptr()), 256, 0, 0, Int(rank.unsafe_ptr())))
        if Int(rank[0]) != 0:
            continue
        var n = 0
        while n < len(buf) and buf[n] != 0:  # small-loop(one output name's bytes)
            n += 1
        buf.resize(n, UInt8(0))
        out.append(String(StringSlice(unsafe_from_utf8=Span(buf))))
    _ = len(cls)
    _ = len(name)
    return out^


def field_at(fields: List[ResultArray], name: String) -> Int:
    """The index of field `name`, -1 when absent."""
    for i in range(len(fields)):  # small-loop(a result's fields: a handful to a few dozen)
        if fields[i].name == name:
            return i
    return -1


def _answer_fields(answer: NamedOutputs, scalars: List[String]) raises -> List[ResultArray]:
    """Every public field of the call's RESULT in order, then each rank-0 output the RESULT does not hold as the call's
    value word (float64), then "@count <p>" for every container prefix the core's "@nesting" lists."""
    var out = List[ResultArray]()
    var names = answer.names()
    for k in range(len(names)):  # small-loop(the answer's fields)
        out.append(_field(names[k], answer.dtype_of(names[k]), answer.shape_of(names[k]), answer.bytes_of(names[k])))
    for k in range(len(scalars)):  # small-loop(the method's scalar outputs: one or none)
        if field_at(out, scalars[k]) >= 0:
            continue
        var bytes = List[UInt8](length=8, fill=UInt8(0))
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = answer.value
        out.append(ResultArray(scalars[k].copy(), MEMBER_F64, 0, 1, 0, bytes^))
    var asked = List[String]()
    for k in range(len(names)):  # small-loop(the answer's fields)
        var cut = names[k].find(".")
        while cut >= 0:  # small-loop(one name's dotted prefixes: its depth)
            var prefix = String(names[k][byte=0:cut])
            var seen = False
            for q in range(len(asked)):  # small-loop(the prefixes asked so far)
                seen = seen or asked[q] == prefix
            if not seen:
                asked.append(prefix.copy())
                var n = answer.count(prefix)
                if n >= 0:
                    var word = List[UInt8](length=8, fill=UInt8(0))
                    _I64P(unsafe_from_address=Int(word.unsafe_ptr()))[] = Int64(n)
                    out.append(ResultArray("@count " + prefix, MEMBER_I64, 0, 1, 0, word^))
            cut = names[k].find(".", cut + 1)
    return out^


def _block_call(handle: Int, method: String, x: MemberMatrix, y: MemberMatrix, kw: Kw, block: Block,
                want_state: Bool, value_scalars: Bool = True) raises -> List[ResultArray]:
    """THE ONE CALL: method `method` by name (its op and query from mojolearn_estimator_method) with X / Y views of any
    dtype (MemberMatrix(): none; `x.steps` a rank-3 X), the keywords by name and the array block, through the adapter's
    whole admit call (one mojolearn_member_call_named). `want_state`: the call's one NEW state (the last RESULT field's
    (family, handle) pair) kept as the rank-0 int64 field "@state", owned by the check. `value_scalars` False: the
    RESULT's fields only, no rank-0 output made from the value word (an output the schema marks absent_is_none, as
    an optimizer step's total_norm: absent from the RESULT is None, which the adapters read it as)."""
    var m = _adopt(handle)
    var kept = List[ResultArray]()
    try:
        var words = _method_words(m, method)
        var scalars = _scalar_outputs(m, method) if value_scalars else List[String]()
        var numbers = List[Int64]()
        var made = List[Int]()
        var answer = m._admit(words[0], words[2], x, y, MemberMatrix(), kw.keys, kw.values, block.carrays(),
                              List[Bool](), List[String](), want_state, numbers, made)
        kept = _answer_fields(answer, scalars)
        if want_state:
            require(len(made) >= 2 and made[0] != 0, m.estimator() + "." + method + " made no state")
            var word = List[UInt8](length=8, fill=UInt8(0))
            _I64P(unsafe_from_address=Int(word.unsafe_ptr()))[] = Int64(made[0])
            kept.append(ResultArray(String("@state"), MEMBER_I64, 0, 1, 0, word^))
    finally:
        _give_back(m)
    block.keep()
    return kept^


def pc_call(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int, steps: Int, kw: Kw,
            mut block: Block, seq: Bool = False) raises -> List[ResultArray]:
    """Method `method` of the state by its schema name, with X (rows 0: none; a rank-3 X when steps > 1, or when `seq`
    and steps >= 1: a (B, 1, d) sequence, as the C API's steps word carries extents[1] of any rank-3 X; steps 0 or 1
    without `seq` is a 2-D X), the keywords and the array block (empty: none); the kept RESULT fields."""
    var xm = MemberMatrix()
    if rows > 0:
        xm = MemberMatrix(Int(x.unsafe_ptr()), rows, cols, MEMBER_F32)
        if steps > 1 or (seq and steps == 1):
            xm.steps = steps
    var kept = _block_call(handle, method, xm, MemberMatrix(), kw, block, False)
    _ = len(x)
    return kept^


def pc_call_raw(handle: Int, method: String, x_addr: Int, x_dtype: Int, rows: Int, cols: Int, steps: Int,
                y_addr: Int, y_rows: Int, y_cols: Int, kw: Kw, mut block: Block) raises -> List[ResultArray]:
    """`pc_call` with X of any dtype at an address (a float64 or uint16 X the admission must refuse or convert) and a
    float32 Y view (a block's backward grad_output; y_rows 0: none; its steps are X's, the one steps word of the C
    call). The caller keeps both buffers alive."""
    var xm = MemberMatrix(x_addr, rows, cols, x_dtype) if rows > 0 else MemberMatrix()
    if rows > 0 and steps > 1:
        xm.steps = steps
    var ym = MemberMatrix(y_addr, y_rows, y_cols, MEMBER_F32) if y_rows > 0 else MemberMatrix()
    return _block_call(handle, method, xm, ym, kw, block, False)


def pc_call_result(handle: Int, method: String, kw: Kw, mut block: Block) raises -> List[ResultArray]:
    """`pc_call` with no X, answering the RESULT's fields only (`_block_call` value_scalars False): a method whose
    rank-0 output is absent_is_none (an optimizer step's total_norm with no max_norm) answers no field for None."""
    return _block_call(handle, method, MemberMatrix(), MemberMatrix(), kw, block, False, False)


def call_state(handle: Int, method: String, kw: Kw) raises -> Int:
    """A method whose output is a NEW STATE (allocate_state, decode_session, capture, load_program): its handle, which
    the C entry minted (the one mint behind it). The caller frees it."""
    var block = Block()
    var fields = _block_call(handle, method, MemberMatrix(), MemberMatrix(), kw, block, True)
    var at = field_at(fields, String("@state"))
    require(at >= 0, method + " made no state")
    # (lane w31-bc: read into a local, then `fields` named again: Mojo frees a local at its last named use, so the
    # address taken in the read was dead before the dereference and the freed bytes were sent as the "handle", which
    # the core refused as no live state: blocks2 / transformer / program checks, AGENTS.md part 6)
    # (named `minted`, not `handle`: a `var` of the argument's name is a redefinition the compiler refuses)
    var minted = Int(_I64P(unsafe_from_address=Int(fields[at].data.unsafe_ptr()))[])
    _ = len(fields)
    return minted


@fieldwise_init
struct MemberUsed(Copyable, Movable):
    """What a state runs on (mojolearn_member_used): device (1 cpu / 0 gpu), vendor (0 cpu / 1 metal / 2 cuda / 3 hip),
    mode (1 identical / 0 fast)."""
    var device: Int
    var vendor: Int
    var mode: Int


def used_of(handle: Int) raises -> MemberUsed:
    """What the state runs on (vendor_used / numeric_mode_used)."""
    var m = _adopt(handle)
    var words = m.used()
    _give_back(m)
    return MemberUsed(words[0], words[1], words[2])


def pc_call_refusal(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int, steps: Int, kw: Kw,
                    mut block: Block) raises -> String:
    """The call's refusal words, "" when it answered."""
    try:
        _ = pc_call(handle, method, x, rows, cols, steps, kw, block)
    except error:
        return String(error)
    return String("")


def call0(handle: Int, method: String, kw: Kw) raises -> List[ResultArray]:
    """An X-less, array-less method (a layer method, configure, state_dict, save, ...)."""
    var none = List[Float32]()
    var block = Block()
    return pc_call(handle, method, none, 0, 0, 0, kw, block)


def call0_refusal(handle: Int, method: String, kw: Kw) raises -> String:
    try:
        _ = call0(handle, method, kw)
    except error:
        return String(error)
    return String("")


def pc_fit(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int, y: List[Float32], y_cols: Int,
           codes: List[Int32], kw: Kw, mut block: Block) raises:
    """Fit on X (rows x cols float32; steps > 1: rank 3) and targets: int32 `codes` (one per row, or a (rows, y_cols)
    matrix of token targets) when given, else a float32 `y` of y_cols columns (empty: none), handed AS GIVEN (the C
    entry routes y by the fit's schema); the fit keywords and its array block (empty: none). One
    mojolearn_member_call_named with op FIT."""
    var xm = MemberMatrix()
    if rows > 0:
        xm = MemberMatrix(Int(x.unsafe_ptr()), rows, cols, MEMBER_F32)
        if steps > 1:
            xm.steps = steps
    var ym = MemberMatrix()
    if len(codes) > 0:
        ym = MemberMatrix(Int(codes.unsafe_ptr()), len(codes) // max(y_cols, 1), max(y_cols, 1), MEMBER_I32)
    elif len(y) > 0:
        ym = MemberMatrix(Int(y.unsafe_ptr()), len(y) // max(y_cols, 1), max(y_cols, 1), MEMBER_F32)
    var m = _adopt(handle)
    try:
        var numbers = List[Int64]()
        var made = List[Int]()
        var answer = m._admit(MEMBER_OP_FIT, -1, xm, ym, MemberMatrix(), kw.keys, kw.values, block.carrays(),
                              List[Bool](), List[String](), False, numbers, made)
        _ = answer.value
    finally:
        _give_back(m)
    _ = len(x)
    _ = len(y)
    _ = len(codes)
    block.keep()


def pc_fit_refusal(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int, y: List[Float32], y_cols: Int,
                   codes: List[Int32], kw: Kw, mut block: Block) raises -> String:
    try:
        pc_fit(handle, x, rows, cols, steps, y, y_cols, codes, kw, block)
    except error:
        return String(error)
    return String("")


def fit_y(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int, y: List[Float32], y_cols: Int,
          epochs: Int, batch: Int, seed: Int) raises:
    """fit(X, y, epochs=, batch_size=, seed=) on float32 targets (batch 0: the default)."""
    var kw = Kw()
    kw.put_int("epochs", epochs)
    if batch > 0:
        kw.put_int("batch_size", batch)
    kw.put_int("seed", seed)
    var block = Block()
    pc_fit(handle, x, rows, cols, steps, y, y_cols, List[Int32](), kw, block)


def fit_codes(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int, codes: List[Int32], epochs: Int,
              batch: Int, seed: Int) raises:
    """fit(X, labels, ...) on int32 class labels."""
    var kw = Kw()
    kw.put_int("epochs", epochs)
    if batch > 0:
        kw.put_int("batch_size", batch)
    kw.put_int("seed", seed)
    var block = Block()
    pc_fit(handle, x, rows, cols, steps, List[Float32](), 0, codes, kw, block)


def fit_y_refusal(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int, y: List[Float32],
                  y_cols: Int) raises -> String:
    """fit(X, y, epochs=1)'s refusal words, "" when it fitted."""
    try:
        fit_y(handle, x, rows, cols, steps, y, y_cols, 1, 0, 0)
    except error:
        return String(error)
    return String("")


def predict(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int) raises -> List[Float64]:
    """predict(X): its values widened to float64."""
    var kw = Kw()
    var block = Block()
    var out = pc_call(handle, String("predict"), x, rows, cols, steps, kw, block)
    require(len(out) > 0, "predict answered no field")
    return f64s(out[0])


def predict_lengths(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int, steps: Int,
                    lengths: List[Int]) raises -> List[Float64]:
    """predict / predict_proba(X, lengths=...) (the method's array block: [0] lengths, [1] graph, [2] graph_weight)."""
    var block = Block()
    block.i64(lengths, ints1(len(lengths)))
    var out = pc_call(handle, method, x, rows, cols, steps, Kw(), block)
    require(len(out) > 0, method + " answered no field")
    return f64s(out[0])


def fit_lengths(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int, y: List[Float32], y_cols: Int,
                codes: List[Int32], lengths: List[Int], epochs: Int, batch: Int, seed: Int) raises:
    """fit(X, y, epochs=, batch_size=, seed=, lengths=) (the fit's array block: [0] lengths)."""
    var kw = Kw()
    kw.put_int("epochs", epochs)
    if batch > 0:
        kw.put_int("batch_size", batch)
    kw.put_int("seed", seed)
    var block = Block()
    block.i64(lengths, ints1(len(lengths)))
    pc_fit(handle, x, rows, cols, steps, y, y_cols, codes, kw, block)


def predict_field(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int, steps: Int,
                  kw: Kw) raises -> ResultArray:
    var block = Block()
    var out = pc_call(handle, method, x, rows, cols, steps, kw, block)
    require(len(out) > 0, method + " answered no field")
    return out[0].copy()


# ---------------------------------------------------------------------------------------------------------- results


def field_values(fields: List[ResultArray], name: String) raises -> List[Float64]:
    var at = field_at(fields, name)
    require(at >= 0, "no field " + name)
    return f64s(fields[at])


def field_text(fields: List[ResultArray], name: String) raises -> String:
    var at = field_at(fields, name)
    require(at >= 0, "no field " + name)
    var texts = texts_of(fields[at])
    if len(texts) == 0:
        return String("")
    return texts[0].copy()


def container_ints(fields: List[ResultArray], name: String) raises -> List[Int]:
    """A method output the core answers as a CONTAINER (Session.shape a tuple of ints): the items "<name>.<i>" in
    order, their count the "@nesting" declaration of `name` (kept by the call as "@count <name>")."""
    var at_count = field_at(fields, "@count " + name)
    require(at_count >= 0, "no container " + name)
    var n = Int(_I64P(unsafe_from_address=Int(fields[at_count].data.unsafe_ptr()))[])
    var out = List[Int](capacity=n)
    for i in range(n):  # small-loop(a container's items: a tensor's rank)
        var at = field_at(fields, name + "." + String(i))
        require(at >= 0, "container " + name + " has no item " + String(i))
        out.append(Int(f64s(fields[at])[0]))
    return out^


def data_names(fields: List[ResultArray]) -> List[String]:
    """The fields' names in order, the "@..." form fields left out (a state_dict's keys)."""
    var out = List[String]()
    for i in range(len(fields)):  # small-loop(a result's fields)
        if not fields[i].name.startswith("@"):
            out.append(fields[i].name.copy())
    return out^


def shape_of(r: ResultArray) -> List[Int]:
    """A field's extents: rank 0 [], rank 1 [rows], rank 2 [rows, cols], rank 3+ its `shape`."""
    var out = List[Int]()
    if r.rank == 0:
        return out^
    if len(r.shape) > 0:
        for k in range(len(r.shape)):  # small-loop(a field's rank)
            out.append(r.shape[k])
        return out^
    out.append(r.rows)
    if r.rank >= 2:
        out.append(r.cols)
    return out^


def same_ints(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a few ints)
        if a[i] != b[i]:
            return False
    return True


def shown_ints(a: List[Int]) -> String:
    var text = String("(")
    for i in range(len(a)):  # small-loop(a few ints)
        if i > 0:
            text += ", "
        text += String(a[i])
    return text + ")"


def all_finite(values: List[Float64]) -> Bool:
    for i in range(len(values)):  # small-loop(a check's output values)
        var v = values[i]
        if not (v == v) or v > 1.7976931348623157e308 or v < -1.7976931348623157e308:
            return False
    return True


def refused_with(said: String, words: String, what: String) raises:
    """`said` must be a refusal holding `words` (the old test's `match=`)."""
    require(said.byte_length() > 0, what + ": not refused (want '" + words + "')")
    require(has_words(said, words), what + ": refused '" + said + "', want '" + words + "'")


def accepted(said: String, what: String) raises:
    require(said.byte_length() == 0, what + ": refused '" + said + "'")


# ---------------------------------------------------------------------------------------------------------- Sequential


def seq_new(input_shape: List[Int]) raises -> Int:
    """Sequential(numeric_mode='identical', input_shape=...) (empty input_shape: None)."""
    var kw = Kw()
    kw.put_text("numeric_mode", "identical")
    if len(input_shape) > 0:
        put_ints(kw, "input_shape", input_shape)
    return pb_new(String("Sequential"), kw)


def seq_new_refusal(kw: Kw) raises -> String:
    var handle = 0
    try:
        handle = pb_new(String("Sequential"), kw)
    except error:
        return String(error)
    pb_free(handle)
    return String("")


def add_refusal(handle: Int, method: String, kw: Kw) raises -> String:
    """Layer method `method` with its keywords: the refusal words, "" when the layer was added."""
    return call0_refusal(handle, method, kw)


def add_ok(handle: Int, method: String, kw: Kw) raises:
    var said = add_refusal(handle, method, kw)
    require(said.byte_length() == 0, method + " refused: " + said)


def add0(handle: Int, method: String) raises:
    add_ok(handle, method, Kw())


def compile_refusal(handle: Int, kw: Kw) raises -> String:
    # lane w640 (S6): compile renamed configure (this copy had kept the old name)
    return call0_refusal(handle, String("configure"), kw)


def _loss_class(loss: String) raises -> String:
    """The loss class of an old loss name (lane w650, S6: configure takes a loss object of mojolearn.nn); a class name
    (ending in Loss) is itself (lane w655)."""
    if loss.endswith("Loss"):
        return loss.copy()
    # lane w655 (task O): the rest of the old names (tools/ops/once/configure_objects_rewrite.py LOSSES)
    var names: List[String] = ["l1", "smooth_l1", "huber", "bce", "soft_margin", "multilabel_soft_margin", "kl_div",
                               "ctc", "poisson_nll", "hinge_embedding", "multi_margin"]
    var classes: List[String] = ["L1Loss", "SmoothL1Loss", "HuberLoss", "BCELoss", "SoftMarginLoss",
                                 "MultiLabelSoftMarginLoss", "KLDivLoss", "CTCLoss", "PoissonNLLLoss",
                                 "HingeEmbeddingLoss", "MultiMarginLoss"]
    for i in range(len(names)):  # small-loop(eleven names)
        if loss == names[i]:
            return classes[i].copy()
    if loss == "mse":
        return String("MSELoss")
    if loss == "cross_entropy":
        return String("CrossEntropyLoss")
    if loss == "bce_with_logits":
        return String("BCEWithLogitsLoss")
    if loss == "dice":
        return String("DiceLoss")
    if loss == "dice_ce":
        return String("DiceCELoss")
    if loss == "nll":
        return String("NLLLoss")
    if loss == "token_cross_entropy":
        return String("TokenCrossEntropyLoss")
    raise Error("parity_c_common: no loss class for '" + loss + "'")


def _optimizer_class(optimizer: String) raises -> String:
    """The optimizer class of an old optimizer name; a class name (a capital first letter) is itself (lane w655: a
    check that gives configure another object as its optimizer names that object's class)."""
    var head = optimizer.as_bytes()
    if len(head) > 0 and head[0] >= UInt8(65) and head[0] <= UInt8(90):
        return optimizer.copy()
    if optimizer == "adam":
        return String("Adam")
    if optimizer == "adamw":
        return String("AdamW")
    if optimizer == "sgd" or optimizer == "momentum":
        return String("SGD")  # (lane w655: 'momentum' is SGD with momentum, 0.9 unless given: `configure_refusal`)
    # lane w655 (task O): the other optimizers the old compile(optimizer=...) named, for `configure_refusal`
    var names: List[String] = ["rmsprop", "adagrad", "lamb", "adafactor", "adamax", "nadam", "radam", "adadelta",
                               "lion"]
    var classes: List[String] = ["RMSprop", "Adagrad", "LAMB", "Adafactor", "Adamax", "NAdam", "RAdam", "Adadelta",
                                 "Lion"]
    for i in range(len(names)):  # small-loop(nine names)
        if optimizer == names[i]:
            return classes[i].copy()
    raise Error("parity_c_common: no optimizer class for '" + optimizer + "'")


def configure_refusal(handle: Int, loss: String, loss_kw: Kw, optimizer: String, opt_kw: Kw, extra: Kw) raises -> String:
    """`configure_sched_refusal` with no scheduler."""
    return configure_sched_refusal(handle, loss, loss_kw, optimizer, opt_kw, String(""), Kw(), extra)


def configure_sched_refusal(handle: Int, loss: String, loss_kw: Kw, optimizer: String, opt_kw: Kw, schedule: String,
                            sched_kw: Kw, extra: Kw) raises -> String:
    """configure(<loss class `loss`>(**loss_kw), <optimizer class of `optimizer`>(**opt_kw), <schedule class
    `schedule`>(**sched_kw) or none for "", **extra): the refusal words, "" when the model was configured (lane w655,
    task O: the object form of every old compile(loss=..., optimizer=..., lr=..., schedule=..., <option>=...) call of
    the parity_c_* checks; `loss` and `schedule` are class names or the old loss names `_loss_class` maps; the loss's
    own options, such as reduction, go to the loss object, lr to the optimizer object, a schedule's to the schedule
    object, configure's own keywords in `extra`). The objects are freed after the call (configure reads their words
    once). AdamW gets weight_decay=0.0 unless `opt_kw` gives it, as `compile_ok`; 'momentum' is SGD with momentum
    0.9 unless given, the old compile's default."""
    var loss_handle = 0
    try:
        loss_handle = pb_new(_loss_class(loss), loss_kw)
    except error:
        return String(error)  # the loss object's own refusal (its options are its constructor's now)
    var okw = opt_kw.copy()
    var wd_given = False
    var momentum_given = False
    for i in range(len(okw.keys)):  # small-loop(a few keywords)
        if okw.keys[i] == "weight_decay":
            wd_given = True
        elif okw.keys[i] == "momentum":
            momentum_given = True
    if optimizer == "adamw" and not wd_given:
        okw.put_float("weight_decay", 0.0)
    if optimizer == "momentum" and not momentum_given:
        okw.put_float("momentum", 0.9)  # the old compile(optimizer='momentum') default
    var opt_handle = 0
    try:
        opt_handle = pb_new(_optimizer_class(optimizer), okw)
    except error:
        pb_free(loss_handle)
        return String(error)
    var sched_handle = 0
    if schedule.byte_length() > 0:
        # lane w690: lane w662 makes every schedule over its optimizer (torch's StepLR(optimizer, step_size, ...)), the
        # same optimizer configure is given (a schedule over another is refused); the schedule's rate is the
        # optimizer's lr (no base_lr / peak_lr: CyclicLR's base_lr / max_lr and OneCycleLR's max_lr stay). A check that
        # hands configure another object as its scheduler (an optimizer class: "scheduler takes a learning-rate
        # schedule ...") makes it without the keyword, so configure's own refusal is what it judges.
        var skw = Kw()
        # (the two schedules of torch.optim.lr_scheduler whose names do not end in LR are named here: made without its
        # optimizer, CosineAnnealingWarmRestarts was refused for that argument, never for its own)
        if schedule.endswith("LR") or schedule == "ReduceLROnPlateau" or schedule == "CosineAnnealingWarmRestarts":
            put_handle(skw, "optimizer", opt_handle)
        for i in range(len(sched_kw.keys)):  # small-loop(a few keywords)
            skw.keys.append(sched_kw.keys[i])
            skw.values.append(sched_kw.values[i].copy())
        try:
            sched_handle = pb_new(schedule, skw)
        except error:
            pb_free(opt_handle)
            pb_free(loss_handle)
            return String(error)
    var kw = Kw()
    put_handle(kw, "loss", loss_handle)
    put_handle(kw, "optimizer", opt_handle)
    if sched_handle != 0:
        put_handle(kw, "scheduler", sched_handle)
    for i in range(len(extra.keys)):  # small-loop(configure's own keywords)
        kw.keys.append(extra.keys[i])
        kw.values.append(extra.values[i].copy())
    var said = compile_refusal(handle, kw)
    if sched_handle != 0:
        pb_free(sched_handle)
    pb_free(opt_handle)
    pb_free(loss_handle)
    return said


def compile_ok(handle: Int, loss: String, optimizer: String, lr: Float64) raises:
    """configure(<loss object>, <optimizer object>(lr=lr)) (lane w650, S6: the objects made by name, handed over by
    handle, freed after the call: configure reads their words once). AdamW gets weight_decay=0.0, the old default."""
    var loss_handle = pb_new(_loss_class(loss), Kw())
    var opt_kw = kw_float("lr", lr)
    if optimizer == "adamw":
        opt_kw.put_float("weight_decay", 0.0)
    if optimizer == "momentum":
        # audit w673: the old 'momentum' is SGD with momentum 0.9 (its None default); SGD(lr) alone is plain 'sgd'
        opt_kw.put_float("momentum", 0.9)
    var opt_handle = pb_new(_optimizer_class(optimizer), opt_kw)
    var kw = Kw()
    put_handle(kw, "loss", loss_handle)
    put_handle(kw, "optimizer", opt_handle)
    var said = compile_refusal(handle, kw)
    pb_free(opt_handle)
    pb_free(loss_handle)
    require(said.byte_length() == 0, "configure(" + loss + ", " + optimizer + ") refused: " + said)


struct Layers(Movable):
    """`Sequential.layers` as the core answers it (module note)."""
    var names: List[String]
    var args: List[List[Int]]   # six integer arguments (code >= 9), or [arg0, arg1]
    var floats: List[Float64]

    def __init__(out self):
        self.names = List[String]()
        self.args = List[List[Int]]()
        self.floats = List[Float64]()

    def count(self) -> Int:
        return len(self.names)


def layers_of(handle: Int) raises -> Layers:
    var fields = call0(handle, String("layers"), Kw())
    var out = Layers()
    var i = 0
    while field_at(fields, String(i) + ".0") >= 0:  # driver-loop: over the model's layers
        var p = String(i)
        out.names.append(field_text(fields, p + ".0"))
        var a = List[Int]()
        if field_at(fields, p + ".3") >= 0:
            a.append(Int(field_values(fields, p + ".1")[0]))
            a.append(Int(field_values(fields, p + ".2")[0]))
            out.floats.append(field_values(fields, p + ".3")[0])
        else:
            var six = field_values(fields, p + ".1")
            for k in range(len(six)):  # small-loop(six arguments)
                a.append(Int(six[k]))
            out.floats.append(field_values(fields, p + ".2")[0])
        out.args.append(a^)
        i += 1
    return out^


def names_are(got: Layers, want: List[String], what: String) raises:
    var ok = len(got.names) == len(want)
    if ok:
        for i in range(len(want)):  # small-loop(a model's layers)
            if got.names[i] != want[i]:
                ok = False
    if not ok:
        var text = String("[")
        for i in range(len(got.names)):  # small-loop(a model's layers)
            text += got.names[i] + " "
        require(False, what + ": layers " + text + "]")


def same_layers(a: Layers, b: Layers) -> Bool:
    """`a.layers == b.layers` of the old tests: the names, the arguments and the floats, record for record."""
    if len(a.names) != len(b.names):
        return False
    for i in range(len(a.names)):  # small-loop(a model's layers)
        if a.names[i] != b.names[i] or a.floats[i] != b.floats[i] or not same_ints(a.args[i], b.args[i]):
            return False
    return True


def same_model_layers(a: Int, b: Int) raises -> Bool:
    return same_layers(layers_of(a), layers_of(b))


def spec_new(name: String, kw: Kw) raises -> Int:
    """A layer specification (Conv3d, ConvTranspose2d, ConvTranspose3d, Upsample, AFNO2D) made by name."""
    return pb_new(name, kw)


def add_spec_refusal(handle: Int, spec: Int) raises -> String:
    """Sequential.append(<layer object>): the specification's handle as append's `module` (lane w640, S4: was
    add(kind))."""
    var kw = Kw()
    put_handle(kw, "module", spec)
    return call0_refusal(handle, String("append"), kw)


def state_dict(handle: Int) raises -> List[ResultArray]:
    """state_dict(): one field per tensor ('<layer>.weight' / '.bias' ...), the "@" form fields left in."""
    return call0(handle, String("state_dict"), Kw())


def state_names(handle: Int) raises -> List[String]:
    return data_names(state_dict(handle))


def state_shape(handle: Int, name: String) raises -> List[Int]:
    var fields = state_dict(handle)
    var at = field_at(fields, name)
    require(at >= 0, "state_dict has no " + name)
    return shape_of(fields[at])


def load_state_refusal(handle: Int, fields: List[ResultArray]) raises -> String:
    """load_state_dict(state) with `state` a state_dict's fields handed back as the mapping (each field a named array
    of its own dtype and shape; the "@..." fields left out): the refusal words, "" when it loaded."""
    var block = Block()
    for i in range(len(fields)):  # small-loop(a model's tensors)
        if fields[i].name.startswith("@"):
            continue
        block.raw(fields[i].data, fields[i].dtype, shape_of(fields[i]))
        block.name_last(fields[i].name)
    var none = List[Float32]()
    return pc_call_refusal(handle, String("load_state_dict"), none, 0, 0, 0, Kw(), block)


def load_state(handle: Int, fields: List[ResultArray]) raises:
    var said = load_state_refusal(handle, fields)
    require(said.byte_length() == 0, "load_state_dict refused: " + said)


def params_of(handle: Int) raises -> List[Float64]:
    """params_ (the flat parameter vector) through the attribute read."""
    return pb_attr(handle, String("params_"))


def digest_of(handle: Int) raises -> String:
    """The state's digest (the `digest_` of the old door; mojolearn_member_digest)."""
    var m = _adopt(handle)
    var out = String("")
    try:
        out = m.digest()
    finally:
        _give_back(m)
    return out^


def attr_or_empty(handle: Int, name: String) raises -> List[Float64]:
    """A fitted attribute, or empty when the core refuses it (not fitted / not held)."""
    try:
        return pb_attr(handle, name)
    except:
        return List[Float64]()


def step_block(x: List[Float32], x_shape: List[Int], y: List[Float32], y_codes: List[Int],
               y_shape: List[Int]) -> Block:
    """train_step / train_steps / loss_and_grads / evaluate's array block: X, y (float32, or int64 class indices
    when `y_codes` is given), lengths and target_lengths absent."""
    var block = Block()
    block.f32(x, x_shape)
    if len(y_codes) > 0:
        block.i64(y_codes, y_shape)
    else:
        block.f32(y, y_shape)
    block.absent()
    block.absent()
    return block^


def step_call(handle: Int, method: String, x: List[Float32], x_shape: List[Int], y: List[Float32],
              y_codes: List[Int], y_shape: List[Int], seed: Int) raises -> List[ResultArray]:
    """train_step / train_steps / loss_and_grads / evaluate(X, y, seed=seed) (seed < 0: not given)."""
    var block = step_block(x, x_shape, y, y_codes, y_shape)
    var kw = Kw()
    if method != "evaluate":
        kw.put_int("seed", seed)
    var none = List[Float32]()
    return pc_call(handle, method, none, 0, 0, 0, kw, block)


def step_refusal(handle: Int, method: String, x: List[Float32], x_shape: List[Int], y: List[Float32],
                 y_codes: List[Int], y_shape: List[Int], seed: Int) raises -> String:
    try:
        _ = step_call(handle, method, x, x_shape, y, y_codes, y_shape, seed)
    except error:
        return String(error)
    return String("")


def scratch_path(name: String) -> String:
    """A per-process scratch file (the training checks' form: TMPDIR, the pid, the name)."""
    var base = getenv("TMPDIR", "/tmp")
    return base + "/mojolearn-parity-c-" + String(external_call["getpid", Int32]()) + "-" + name


def drop_file(path: String):
    try:
        remove(path)
    except:
        pass


def save_model(handle: Int, path: String, optimizer: Bool = True) raises:
    """Sequential.save(path, optimizer=...) (lane w685: the one writer; save_checkpoint was optimizer=True, export was
    optimizer=False). The keyword is sent only when False, as a caller who keeps the default writes it."""
    var kw = kw_text("path", path)
    if not optimizer:
        kw.put_bool("optimizer", False)
    _ = call0(handle, String("save"), kw)


def load_model(path: String) raises -> Int:
    """Sequential.load(path) (a named constructor of the schema; lane w685: from_checkpoint, its second name,
    removed)."""
    var kw = kw_text("path", path)
    kw.put_text("numeric_mode", "identical")
    return pb_new(String("Sequential.load"), kw)


# ---------------------------------------------------------------------------------------------------------- data


def grid(n: Int, step: Int, modulus: Int, denom: Int) -> List[Float32]:
    """n small dyadic values ((i * step) mod modulus - modulus / 2) / denom: a deterministic fixture."""
    var v = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture)
        v[i] = Float32((i * step) % modulus - modulus // 2) / Float32(denom)
    return v^


def labels(n: Int, classes: Int) -> List[Int32]:
    var v = List[Int32](length=n, fill=Int32(0))
    for i in range(n):  # small-loop(fixture)
        v[i] = Int32((i * 7 + i // 3) % classes)
    return v^


def same64(a: List[Float64], b: List[Float64]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a check's values)
        if a[i] != b[i]:
            return False
    return True

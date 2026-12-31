# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF scipy.spatial.transform (lane w1000, 2026-12-28): the table "mojolearn.rotation.functions.v1"
(astro/function_rows_rotation.mojo routes it; core/schema/functions/spatial_transform.json describes it and its objects
Rotation, Slerp, RotationSpline and RigidTransform). A rotation is given and answered as its quaternion (.., 4), a transform
as its matrix (.., 4, 4), float64.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (ROTATION_FN_ADDRESSES): 0 .. 3 the arrays, float64; 4, 5 texts; 6 a shape or axes (int64); 7 a list of arrays
  ints (ROTATION_FN_INTS): 9 k .. 9 k + 8 array k's rank and extents; 36, 37 the texts' bytes; 38 the function's first flag
    (normalize, assume_valid, degrees, canonical, inverse, return_indices, return_sensitivity), 39 its second (scalar_first,
    degrees, suppress_warnings); 40 num, 41 given; 42 the seed, 43 given; 44 the order; 45 .. 53 the shape's or axes' rank
    and extents; 54 copy, which either value meets: an answer's numbers are always its own; 55 .. 58 the dtypes of arrays
    0 .. 3 (a list's items have theirs in its table), float64, or with the device bit float32 or float64 where the array lies on
    the device: the call then answers there (astro/rotation_run.mojo)
  floats: 0 the exponent, or the tolerance
THE RESULT: the schema's fields.

A concatenation moves the caller's words into the answer and computes nothing, so it runs no step (on the device where an item
lies there). Everything else runs on the column (astro/rotation_run.mojo). Once per call; no state."""
from astro.rotation_body import (
    RT_APPLY, RT_APPROX, RT_AS_DAVENPORT, RT_AS_EULER, RT_AS_MATRIX, RT_AS_MRP, RT_AS_QUAT, RT_AS_ROTVEC, RT_FROM_DAVENPORT,
    RT_FROM_EULER, RT_FROM_MATRIX, RT_FROM_MRP, RT_FROM_QUAT, RT_FROM_ROTVEC, RT_GROUP, RT_IDENTITY, RT_INVERSE, RT_LOCKED,
    RT_MAGNITUDE, RT_MULTIPLY, RT_NO_ERROR, RT_OWN, RT_POWER, RT_RANDOM, RT_REDUCE, RT_RIGID, RT_RIGID_APPLY, RT_RIGID_AS_DUAL,
    RT_RIGID_AS_EXP, RT_RIGID_FROM_DUAL, RT_RIGID_FROM_EXP, RT_RIGID_FROM_MATRIX, RT_RIGID_INVERSE, RT_RIGID_MULTIPLY,
    RT_RIGID_POWER, RT_RIGID_SPLIT, RT_SLERP, RT_SPLINE_AT, RT_TIMES,
)
from astro.rotation_math import D64_DEG
from astro.rotation_run import RotationCall, align_of, lead_of, mean_of, product_of, spline_of, with_tail, words_field
from core.d64_words import D64_ONE, D64_ZERO, dmul, dv, dw
from core.device_write import on_device
from core.fn_array_list import fn_array_list
from core.fn_entry_kit import FN_F64, FnArray, FnIntPtr, fields_mint, fn_array, fn_floats, fn_ints, fn_lent, fn_shape_text, fn_text
from core.fn_words import fn_given
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import ResultArray, result_notices_append
from core.result_words import result_words
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.step_run import StepInts

comptime ROTATION_FN_ABI = "mojolearn.rotation.functions.v1"
comptime ROTATION_FN_FROM_QUAT = 0
comptime ROTATION_FN_FROM_MATRIX = 1
comptime ROTATION_FN_FROM_ROTVEC = 2
comptime ROTATION_FN_FROM_MRP = 3
comptime ROTATION_FN_FROM_EULER = 4
comptime ROTATION_FN_FROM_DAVENPORT = 5
comptime ROTATION_FN_AS_QUAT = 6
comptime ROTATION_FN_AS_MATRIX = 7
comptime ROTATION_FN_AS_ROTVEC = 8
comptime ROTATION_FN_AS_MRP = 9
comptime ROTATION_FN_AS_EULER = 10
comptime ROTATION_FN_AS_DAVENPORT = 11
comptime ROTATION_FN_MULTIPLY = 12
comptime ROTATION_FN_INV = 13
comptime ROTATION_FN_POWER = 14
comptime ROTATION_FN_MAGNITUDE = 15
comptime ROTATION_FN_APPROX_EQUAL = 16
comptime ROTATION_FN_APPLY = 17
comptime ROTATION_FN_MEAN = 18
comptime ROTATION_FN_REDUCE = 19
comptime ROTATION_FN_CONCATENATE = 20
comptime ROTATION_FN_IDENTITY = 21
comptime ROTATION_FN_RANDOM = 22
comptime ROTATION_FN_CREATE_GROUP = 23
comptime ROTATION_FN_ALIGN_VECTORS = 24
comptime ROTATION_FN_SLERP = 25
comptime ROTATION_FN_SPLINE = 26
comptime ROTATION_FN_SPLINE_AT = 27
comptime ROTATION_FN_RIGID_FROM_MATRIX = 28
comptime ROTATION_FN_RIGID_FROM_ROTATION = 29
comptime ROTATION_FN_RIGID_FROM_TRANSLATION = 30
comptime ROTATION_FN_RIGID_FROM_COMPONENTS = 31
comptime ROTATION_FN_RIGID_FROM_EXP = 32
comptime ROTATION_FN_RIGID_FROM_DUAL = 33
comptime ROTATION_FN_RIGID_AS_EXP = 34
comptime ROTATION_FN_RIGID_AS_DUAL = 35
comptime ROTATION_FN_RIGID_AS_COMPONENTS = 36
comptime ROTATION_FN_RIGID_MULTIPLY = 37
comptime ROTATION_FN_RIGID_INV = 38
comptime ROTATION_FN_RIGID_POWER = 39
comptime ROTATION_FN_RIGID_APPLY = 40
comptime ROTATION_FN_RIGID_MEAN = 41
comptime ROTATION_FN_RIGID_CONCATENATE = 42
comptime ROTATION_FN_RIGID_IDENTITY = 43
comptime ROTATION_FN_OPERATION_COUNT = 44
#: (the operations as text: the generator's entry check and tools/ops/check_hand_numbers.py)
comptime ROTATION_FN_OPERATIONS = "0 rotation_from_quat -;1 rotation_from_matrix -;2 rotation_from_rotvec -;3 rotation_from_mrp -;4 rotation_from_euler -;5 rotation_from_davenport -;6 rotation_as_quat -;7 rotation_as_matrix -;8 rotation_as_rotvec -;9 rotation_as_mrp -;10 rotation_as_euler -;11 rotation_as_davenport -;12 rotation_multiply -;13 rotation_inv -;14 rotation_power n;15 rotation_magnitude -;16 rotation_approx_equal atol;17 rotation_apply -;18 rotation_mean -;19 rotation_reduce -;20 rotation_concatenate -;21 rotation_identity -;22 rotation_random -;23 rotation_create_group -;24 rotation_align_vectors -;25 slerp -;26 rotation_spline -;27 rotation_spline_evaluate -;28 rigid_transform_from_matrix -;29 rigid_transform_from_rotation -;30 rigid_transform_from_translation -;31 rigid_transform_from_components -;32 rigid_transform_from_exp_coords -;33 rigid_transform_from_dual_quat -;34 rigid_transform_as_exp_coords -;35 rigid_transform_as_dual_quat -;36 rigid_transform_as_components -;37 rigid_transform_multiply -;38 rigid_transform_inv -;39 rigid_transform_power n;40 rigid_transform_apply -;41 rigid_transform_mean -;42 rigid_transform_concatenate -;43 rigid_transform_identity -"
comptime ROTATION_FN_ADDRESSES = 8
comptime ROTATION_FN_INTS = 59
comptime ROTATION_FN_FLOATS = 1

comptime _FLAG = 38
comptime _FLAG2 = 39
comptime _ORDER = 44
comptime _SHAPE = 45
comptime _DTYPES = 55


def _array(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> FnArray:
    return fn_array(a, q, k, 9 * k, _DTYPES + k)


def _wanted(x: FnArray, name: String, tail: List[Int]) raises:
    """x has the last axes `tail` (one or two)."""
    var ok = x.rank() >= len(tail)
    for k in range(len(tail)):  # small-loop(the last axes)
        ok = ok and x.dims[x.rank() - len(tail) + k] == tail[k]
    if not ok:
        var text = String("(...")
        for k in range(len(tail)):  # small-loop(the last axes)
            text += ", " + String(tail[k])
        raise Error("ValueError: Expected `" + name + "` to have shape " + text + "), got " + fn_shape_text(x.dims) + ".")


def _done(var field: ResultArray) raises -> Int:
    var fields = List[ResultArray]()
    fields.append(field^)
    return fields_mint(fields^)


def _same[STEP: Int](x: FnArray, given: List[Int], answer: List[Int], var name: String, work: Int, flag: Int = 0, second: Int = 0,
                     refusal: String = "") raises -> Int:
    """A step with an item a rotation: x with the last axes `given` into the last axes `answer`."""
    var lead = lead_of(x, len(given))
    var c = RotationCall()
    var at = c.operand(x)
    var count = product_of(lead)
    var into = c.more(count * product_of(answer))
    c.send()
    c.step[STEP](count, work, StepInts(at, 0, 0, into, flag, second))
    if refusal.byte_length() > 0:
        var bad = c.refused()
        if bad >= 0:
            raise Error(refusal.replace("{item}", String(bad)))
    return _done(c.answer(name^, into, with_tail(lead, answer)))


def _pair[STEP: Int](x: FnArray, y: FnArray, x_tail: Int, y_tail: Int, answer: List[Int], var name: String, work: Int,
                     refusal: String, flag: Int = 0) raises -> Int:
    """A step over two operands that broadcast."""
    var c = RotationCall()
    var first = c.operand(x)
    var second = c.operand(y)
    var lead = c.over(lead_of(x, x_tail), lead_of(y, y_tail), refusal)
    var count = product_of(lead)
    var into = c.more(count * product_of(answer))
    c.send()
    c.step[STEP](count, work, StepInts(first, second, 0, into, flag))
    return _done(c.answer(name^, into, with_tail(lead, answer)))


def _no_broadcast(x: List[Int], y: List[Int], first: String, second: String) -> String:
    return "ValueError: Cannot broadcast " + fn_shape_text(x) + " " + first + " to " + fn_shape_text(y) + " " + second + "."


# ---------------------------------------------------------------- Euler and Davenport angles


struct _Sequence(Copyable, Movable):
    """An Euler sequence: its axes in base 4, the first lowest."""
    var count: Int
    var axes: Int
    var intrinsic: Bool

    def __init__(out self, seq: String, exactly: Int) raises:
        var bytes = seq.as_bytes()
        self.count = len(bytes)
        self.axes = 0
        self.intrinsic = self.count > 0 and Int(bytes[0]) < 97
        if exactly > 0 and self.count != exactly:
            raise Error("ValueError: Expected 3 axes, got " + seq + ".")
        if self.count < 1 or self.count > 3:
            raise Error("ValueError: Expected axis specification to be a non-empty string of up to 3 characters, got " + seq)
        for k in range(self.count):  # small-loop(at most three axes)
            var axis = Int(bytes[k]) - (88 if self.intrinsic else 120)  # 'X' or 'x'
            if axis < 0 or axis > 2:
                raise Error("ValueError: Expected axes from `seq` to be from ['x', 'y', 'z'] or ['X', 'Y', 'Z'], got " + seq)
            if k > 0 and axis == (self.axes >> (2 * (k - 1))) & 3:
                raise Error("ValueError: Expected consecutive axes to be different, got " + seq)
            self.axes |= axis << (2 * k)


def _extrinsic(order: String) raises -> Bool:
    if order == "e" or order == "extrinsic":
        return True
    if order == "i" or order == "intrinsic":
        return False
    raise Error("ValueError: order should be 'e'/'extrinsic' for extrinsic sequences or 'i'/'intrinsic' for intrinsic sequences, got "
                + order)


def _angles_done(mut c: RotationCall, into: Int, lead: List[Int], quiet: Bool) raises -> Int:
    var fields = List[ResultArray]()
    fields.append(c.answer("angles", into, with_tail(lead, [3])))
    if not quiet and c.word(RT_LOCKED) != 0:
        var text = String("Gimbal lock detected. Setting third angle to zero since it is not possible to uniquely determine all angles.")
        result_notices_append(fields, [text], [MEMBER_NOTICE_CATEGORY_USER])
    return fields_mint(fields^)


def _from_euler(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var seq = _Sequence(fn_text(a[unsafe_offset=4], q[unsafe_offset=36]), 0)
    var x = _array(a, q, 0)
    if x.rank() == 0:  # (one angle of a sequence of one)
        x.dims = [1]
    var last = x.dims[x.rank() - 1]
    if last != seq.count:
        raise Error("ValueError: Expected last dimension of `angles` to match number of sequence axes specified, got " + String(last) + ".")
    var lead = lead_of(x, 1)
    var c = RotationCall()
    var at = c.operand(x)
    var count = product_of(lead)
    var into = c.more(4 * count)
    c.send()
    c.step[RT_FROM_EULER](count, 900, StepInts(at, 0, 0, into, seq.count, seq.axes, 1 if seq.intrinsic else 0, q[unsafe_offset=_FLAG]))
    return _done(c.answer("quat", into, with_tail(lead, [4])))


def _as_euler(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var seq = _Sequence(fn_text(a[unsafe_offset=4], q[unsafe_offset=36]), 3)
    var x = _array(a, q, 0)
    _wanted(x, "quat", [4])
    var lead = lead_of(x, 1)
    var c = RotationCall()
    var at = c.operand(x)
    var count = product_of(lead)
    var into = c.more(3 * count)
    c.send()
    c.step[RT_AS_EULER](count, 900, StepInts(at, 0, 0, into, 3, seq.axes, 1 if seq.intrinsic else 0, q[unsafe_offset=_FLAG]))
    return _angles_done(c, into, lead, q[unsafe_offset=_FLAG2] != 0)


def _davenport(a: FnIntPtr, q: FnIntPtr, back: Bool) raises -> Int:
    """from_davenport(axes, order, angles, degrees), or `back`: as_davenport(quat, axes, order, degrees)."""
    var extrinsic = 1 if _extrinsic(fn_text(a[unsafe_offset=4], q[unsafe_offset=36])) else 0
    var axes = _array(a, q, 1 if back else 0)
    if axes.rank() < 1 or axes.dims[axes.rank() - 1] != 3:
        raise Error("ValueError: Axes must be vectors of length 3.")
    if axes.rank() == 1:
        axes.dims = [1, 3]
    var many = axes.dims[axes.rank() - 2]
    var other = _array(a, q, 0 if back else 1)
    if back:
        _wanted(other, "quat", [4])
        if many != 3:
            raise Error("ValueError: Expected 3 axes, got " + fn_shape_text(axes.dims) + ".")
    else:
        if many < 1 or many > 3:
            raise Error("ValueError: Expected up to 3 axes, got " + String(many))
        if other.rank() == 0:
            other.dims = [1]
        if other.dims[other.rank() - 1] != many:
            raise Error("ValueError: Expected `angles` to match number of axes, got " + fn_shape_text(other.dims) + " angles and "
                        + fn_shape_text(axes.dims) + " axes.")
    var c = RotationCall()
    var axes_lead = lead_of(axes, 2)
    var other_lead = lead_of(other, 1)
    var refusal = String("ValueError: Expected `")
    refusal += "axes` to match number of rotations" if back else "angles` to match number of axes"
    refusal += ", got " + fn_shape_text(axes.dims) + " axes and " + fn_shape_text(other.dims)
    refusal += " rotations." if back else " angles."
    # (each array is lent by its own call: a conditional expression would copy an FnArray)
    var first: Int
    var second: Int
    if back:
        first = c.operand(other)
        second = c.operand(axes)
    else:
        first = c.operand(axes)
        second = c.operand(other)
    var lead = c.over(other_lead, axes_lead, refusal) if back else c.over(axes_lead, other_lead, refusal)
    var count = product_of(lead)
    var into = c.more((3 if back else 4) * count)
    c.send()
    var words = StepInts(first, second, 0, into, many, extrinsic, q[unsafe_offset=_FLAG])
    if back:
        c.step[RT_AS_DAVENPORT](count, 1500, words)
    else:
        c.step[RT_FROM_DAVENPORT](count, 1200, words)
    if c.refused() >= 0:
        raise Error("ValueError: Consecutive axes must be orthogonal.")
    if back:
        return _angles_done(c, into, lead, q[unsafe_offset=_FLAG2] != 0)
    return _done(c.answer("quat", into, with_tail(lead, [4])))


# ---------------------------------------------------------------- shapes, groups, draws


def _shape_asked(a: FnIntPtr, q: FnIntPtr) raises -> List[Int]:
    """`num` and `shape` of identity and random: one rotation, num of them, or a shape."""
    var got = List[Int]()
    if a[unsafe_offset=6] != 0:
        if fn_given(q, 41):
            raise Error("ValueError: Only one of `num` or `shape` can be specified.")
        var x = fn_array(a, q, 6, _SHAPE, -1)
        if x.rank() > 1:
            raise Error("ValueError: mojolearn.spatial.transform: shape is a number or a list of numbers")
        var src = fn_lent[DType.int64](x.address, x.count())
        for k in range(len(src)):  # small-loop(a shape's axes)
            got.append(Int(src[k]))
    elif fn_given(q, 41):
        got.append(q[unsafe_offset=40])
    var total = 1
    for k in range(len(got)):  # small-loop(a shape's axes)
        if got[k] < 0 or (got[k] > 0 and total > (1 << 31) // got[k]):
            raise Error("ValueError: mojolearn.spatial.transform: a shape of " + fn_shape_text(got) + " is not made")
        total *= max(got[k], 1)
    return got^


def _made[STEP: Int](lead: List[Int], tail: List[Int], var name: String, word: Int) raises -> Int:
    """Items made from their number alone."""
    var c = RotationCall()
    var count = product_of(lead)
    var into = c.more(count * product_of(tail))
    c.send()
    c.step[STEP](count, 1200, StepInts(0, 0, 0, into, word))
    return _done(c.answer(name^, into, with_tail(lead, tail)))


def _group(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """create_group: 'I', 'O' and 'T' in the reference's order, 'Cn' and 'Dn' about an axis."""
    var group = fn_text(a[unsafe_offset=4], q[unsafe_offset=36])
    var axis_text = fn_text(a[unsafe_offset=5], q[unsafe_offset=37])
    var axis = -1
    if axis_text == "x" or axis_text == "X":
        axis = 0
    elif axis_text == "y" or axis_text == "Y":
        axis = 1
    elif axis_text == "z" or axis_text == "Z":
        axis = 2
    if axis < 0:
        raise Error("ValueError: `axis` must be one of x, y, z, X, Y, Z")
    if group == "I" or group == "O" or group == "T":
        var table = List[Float64]()
        var half = 0.5
        for k in range(4):  # small-loop(the unit quaternions)
            for j in range(4):
                table.append(1.0 if j == k else 0.0)
        for k in range(8):  # small-loop(the turns of a third about the diagonals of a cube)
            table.append(half)
            table.append(half if (k & 2) != 0 else -half)
            table.append(half if (k & 1) != 0 else -half)
            table.append(-half if k >= 4 else half)
        if group == "O":
            var c = 0.7071067811865476  # sqrt(2) / 2
            var z = 0.0
            table.extend([c, z, z, c, z, c, z, c, z, z, c, c, z, z, -c, c, z, -c, z, c, -c, z, z, c, z, c, c, z, z, -c, c, z,
                          c, z, c, z, -c, z, c, z, c, c, z, z, -c, c, z, z])
        if group == "I":
            var a5 = 0.5
            var b5 = 0.3090169943749474  # 1 / (2 phi)
            var c5 = 0.8090169943749475  # phi / 2
            # the 12 even orders of (0, a, b, c), four signs each; in the first three dozens the reference takes two orders in
            # turn, two signs at a time, and then the third
            var orders: List[Int] = [
                1, 2, 3, 0, 1, 3, 0, 2, 1, 0, 2, 3, 2, 1, 0, 3, 2, 3, 1, 0, 2, 0, 3, 1,
                3, 1, 2, 0, 3, 2, 0, 1, 3, 0, 1, 2, 0, 1, 3, 2, 0, 2, 1, 3, 0, 3, 2, 1]
            var sizes: List[Float64] = [0.0, a5, b5, c5]
            for line in range(48):  # small-loop(the turns the cube's diagonals and axes do not give)
                var dozen = line // 12
                var r = line % 12
                var order = 3 * dozen + (r // 4 if dozen == 3 else (2 if r >= 8 else (r // 2) % 2))
                var signs = r % 4 if dozen == 3 or r >= 8 else r % 2 + (2 if r >= 4 else 0)
                var met = 0
                for j in range(4):  # small-loop(a quaternion)
                    var which = orders[4 * order + j]
                    var value = sizes[which]
                    if which != 0:  # (the second and the third number that is not 0 have the signs)
                        if (met == 1 and (signs & 2) != 0) or (met == 2 and (signs & 1) != 0):
                            value = -value
                        met += 1
                    table.append(value)
        var c = RotationCall()
        for k in range(len(table)):  # small-loop(a table of at most 240 numbers)
            _ = c.number(dw(table[k]))
        var count = len(table) // 4
        var into = c.more(4 * count)
        c.send()
        c.step[RT_FROM_QUAT](count, 100, StepInts(0, 0, 0, into, 1))
        return _done(c.answer("quat", into, [count, 4]))
    var bytes = group.as_bytes()
    var order = 0
    var ok = len(bytes) > 1 and len(bytes) < 11 and (group.startswith("C") or group.startswith("D"))
    for k in range(1, len(bytes)):  # small-loop(the order's digits)
        var digit = Int(bytes[k]) - 48
        ok = ok and digit >= 0 and digit <= 9
        order = 10 * order + digit if ok else 0
    if not ok:
        raise Error("ValueError: `group` must be one of 'I', 'O', 'T', 'Dn', 'Cn'")
    if order < 1:
        raise Error("ValueError: Group order must be positive")
    var count = 2 * order if group.startswith("D") else order
    var c = RotationCall()
    var into = c.more(4 * count)
    c.send()
    c.step[RT_GROUP](count, 500, StepInts(0, 0, 0, into, order, axis))
    return _done(c.answer("quat", into, [count, 4]))


def _concatenated(a: FnIntPtr, tail: List[Int], var name: String) raises -> Int:
    """The rotations or transforms one after the other: the words moved, nothing computed."""
    var items = fn_array_list(a[unsafe_offset=7])
    var words = List[UInt64]()
    var lead = List[Int]()
    var total = 0
    var there = False
    for k in range(len(items)):  # driver-loop: over the arrays given
        _wanted(items[k], name, tail)
        var here = lead_of(items[k], len(tail))
        if len(here) == 0:
            here.append(1)
        if k == 0:
            lead = here.copy()
        for j in range(1, max(len(here), len(lead))):  # small-loop(the axes after the first)
            if len(here) != len(lead) or here[j] != lead[j]:
                raise Error("ValueError: mojolearn.spatial.transform: the shapes to concatenate differ after their first axis")
        total += here[0]
        there = there or on_device(items[k].dtype)
    if len(items) == 0:
        raise Error("ValueError: need at least one array to concatenate")
    lead[0] = total
    if there:  # (the items one behind another in the call's arena on the device are the answer)
        var c = RotationCall()
        for k in range(len(items)):  # driver-loop: over the arrays given
            _ = c.operand(items[k])
        c.send()
        return _done(c.answer(name^, 0, with_tail(lead, tail)))
    for k in range(len(items)):  # driver-loop: over the arrays given
        words.extend(fn_lent[DType.uint64](items[k].address, items[k].count()))
    return _done(words_field(name^, with_tail(lead, tail), words))


# ---------------------------------------------------------------- the rest


def _axes_of(a: FnIntPtr, q: FnIntPtr) raises -> List[Int]:
    var got = List[Int]()
    if a[unsafe_offset=6] != 0:
        var x = fn_array(a, q, 6, _SHAPE, -1)
        if x.rank() > 1:
            raise Error("ValueError: `axis` must be None, int, or tuple of ints.")
        var src = fn_lent[DType.int64](x.address, x.count())
        for k in range(len(src)):  # small-loop(the axes)
            got.append(Int(src[k]))
    return got^


def _reduce(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var x = _array(a, q, 0)
    _wanted(x, "quat", [4])
    var sides = List[FnArray]()
    var given = List[Bool]()
    for k in range(1, 3):  # small-loop(the left and the right rotations)
        var y = _array(a, q, k)
        given.append(y.given())
        if y.given():
            _wanted(y, "left" if k == 1 else "right", [4])
        sides.append(y^)
    if x.rank() > 2 or sides[0].rank() > 2 or sides[1].rank() > 2:
        raise Error("ValueError: mojolearn.spatial.transform.rotation_reduce: rotations with more than 1 leading dimension are not supported.")
    var lead = lead_of(x, 1)
    var count = product_of(lead)
    var c = RotationCall()
    var at = c.operand(x)
    var places = List[Int]()
    var counts = List[Int]()
    for k in range(2):  # small-loop(the left and the right rotations)
        if given[k]:
            places.append(c.operand(sides[k]))
            counts.append(sides[k].count() // 4)
            if counts[k] == 0:
                raise Error("ValueError: mojolearn.spatial.transform.rotation_reduce: a group of no rotation reduces nothing")
        else:  # (none: the rotation that does nothing)
            places.append(c.number(D64_ZERO))
            _ = c.number(D64_ZERO)
            _ = c.number(D64_ZERO)
            _ = c.number(D64_ONE)
            counts.append(1)
    var into = c.more(4 * count)
    c.send(2 * count)
    c.step[RT_REDUCE](count, 60 * counts[0] * counts[1],
                      StepInts(at, places[0], places[1], into, counts[0], counts[1], RT_OWN + 1))
    var fields = List[ResultArray]()
    fields.append(c.answer("quat", into, with_tail(lead, [4])))
    if q[unsafe_offset=_FLAG] != 0 and c.there() and count > 0:
        for k in range(2):  # small-loop(the left and the right choices)
            if given[k]:
                fields.append(c.choices_kept("left_best" if k == 0 else "right_best", RT_OWN + 1 + k, count))
    elif q[unsafe_offset=_FLAG] != 0:
        var both = c.held[0].ints(RT_OWN + 1, 2 * count)
        for k in range(2):  # small-loop(the left and the right choices)
            if given[k]:
                var choice = List[Int64](length=count, fill=Int64(0))
                for r in range(count):  # native data loop (the answer's numbers)
                    choice[r] = Int64(both[2 * r + k])
                fields.append(result_words("left_best" if k == 0 else "right_best", choice))
    return fields_mint(fields^)


def _track(times: FnArray, rotations: FnArray, spline: Bool) raises:
    """The times and the rotations of an interpolator: as many of one as of the other, the times ascending."""
    _wanted(rotations, "rotations", [4])
    if rotations.rank() > 2:
        raise Error("ValueError: Rotations with more than 1 leading dimension are not supported.")
    if rotations.rank() < 2 or rotations.dims[0] < 2:
        raise Error("ValueError: `rotations` must be a sequence of at least 2 rotations.")
    if times.rank() != 1:
        if spline:
            raise Error("ValueError: `times` must be 1-dimensional.")
        raise Error("ValueError: Expected times to be specified in a 1 dimensional array, got " + String(times.rank()) + " dimensions.")
    if times.dims[0] != rotations.dims[0]:
        raise Error("ValueError: Expected number of rotations to be equal to number of timestamps given, got "
                    + String(rotations.dims[0]) + " rotations and " + String(times.dims[0]) + " timestamps.")


def _asked_times(x: FnArray) raises -> List[Int]:
    if x.rank() > 1:
        raise Error("ValueError: `times` must be at most 1-dimensional.")
    return x.dims.copy()


def _slerp(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var times = _array(a, q, 0)
    var rotations = _array(a, q, 1)
    var asked = _array(a, q, 2)
    _track(times, rotations, False)
    var lead = _asked_times(asked)
    var n = times.dims[0]
    var c = RotationCall()
    var t_at = c.operand(times)
    var q_at = c.operand(rotations)
    var x_at = c.operand(asked)
    var count = product_of(lead)
    var into = c.more(4 * count)
    c.send()
    c.step[RT_TIMES](n - 1, 4, StepInts(t_at))
    if c.refused() >= 0:
        raise Error("ValueError: Times must be in strictly increasing order.")
    c.step[RT_SLERP](count, 1000, StepInts(t_at, q_at, x_at, into, n))
    if c.refused() >= 0:
        var held = c.held[0].words(t_at, n)  # (for the refusal's words alone)
        raise Error("ValueError: Interpolation times must be within the range [" + String(dv(held[0])) + ", " + String(dv(held[n - 1]))
                    + "], both inclusive.")
    return _done(c.answer("quat", into, with_tail(lead, [4])))


def _spline(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var times = _array(a, q, 0)
    var rotations = _array(a, q, 1)
    _track(times, rotations, True)
    return _done(spline_of(times, rotations))


def _spline_at(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var times = _array(a, q, 0)
    var rotations = _array(a, q, 1)
    var asked = _array(a, q, 2)
    var coefficients = _array(a, q, 3)
    _track(times, rotations, True)
    var order = q[unsafe_offset=_ORDER]
    if order < 0 or order > 2:
        raise Error("ValueError: `order` must be 0, 1 or 2.")
    var n = times.dims[0]
    if coefficients.rank() != 3 or coefficients.dims[0] != 3 or coefficients.dims[1] != n - 1 or coefficients.dims[2] != 3:
        raise Error("ValueError: Expected `coeff` to have shape (3, " + String(n - 1) + ", 3), got " + fn_shape_text(coefficients.dims) + ".")
    var lead = _asked_times(asked)
    var c = RotationCall()
    var t_at = c.operand(times)
    var q_at = c.operand(rotations)
    var x_at = c.operand(asked)
    var k_at = c.operand(coefficients)
    var count = product_of(lead)
    var size = 4 if order == 0 else 3
    var into = c.more(size * count)
    c.send()
    c.step[RT_SPLINE_AT](count, 1500, StepInts(t_at, k_at, x_at, into, n, order, q_at))
    return _done(c.answer("values", into, with_tail(lead, [size])))


def _approx(a: FnIntPtr, q: FnIntPtr, given: Float64) raises -> Int:
    var x = _array(a, q, 0)
    var y = _array(a, q, 1)
    _wanted(x, "quat", [4])
    _wanted(y, "other", [4])
    var own = fn_given(q, 41)
    var c = RotationCall()
    var first = c.operand(x)
    var second = c.operand(y)
    var degrees = q[unsafe_offset=_FLAG] != 0
    var limit = c.number(dw(1e-8) if not own else (dmul(dw(given), D64_DEG) if degrees else dw(given)))
    var lead = c.over(lead_of(x, 1), lead_of(y, 1), "ValueError: Expected broadcastable shapes in both rotations, got "
                      + fn_shape_text(lead_of(x, 1)) + " rotations in first and " + fn_shape_text(lead_of(y, 1)) + " rotations in second object.")
    var count = product_of(lead)
    var into = c.more(count)
    c.send()
    c.step[RT_APPROX](count, 400, StepInts(first, second, limit, into))
    var fields = List[ResultArray]()
    fields.append(c.flags("equal", into, lead))
    if degrees and not own:
        var text = String("atol must be set to use the degrees flag, defaulting to 1e-8 radians.")
        result_notices_append(fields, [text], [MEMBER_NOTICE_CATEGORY_USER])
    return fields_mint(fields^)


def _rigid(a: FnIntPtr, q: FnIntPtr, rotation: Int, translation: Int) raises -> Int:
    """The transforms of rotations (array `rotation`) and translations (array `translation`), either absent as -1."""
    var c = RotationCall()
    var turn = FnArray(0, FN_F64, List[Int]())
    var move = FnArray(0, FN_F64, List[Int]())
    var turn_at = -1
    var move_at = -1
    var turn_lead = List[Int]()
    var move_lead = List[Int]()
    if rotation >= 0:
        turn = _array(a, q, rotation)
        _wanted(turn, "rotation", [4])
        turn_at = c.operand(turn)
        turn_lead = lead_of(turn, 1)
    if translation >= 0:
        move = _array(a, q, translation)
        _wanted(move, "translation", [3])
        move_at = c.operand(move)
        move_lead = lead_of(move, 1)
    var lead = c.over(turn_lead, move_lead, _no_broadcast(turn_lead, move_lead, "rotations", "translations"))
    var count = product_of(lead)
    var into = c.more(16 * count)
    c.send()
    c.step[RT_RIGID](count, 60, StepInts(turn_at, move_at, 0, into))
    return _done(c.answer("matrix", into, with_tail(lead, [4, 4])))


def _rigid_from_matrix(x: FnArray, normalize: Bool) raises -> Int:
    _wanted(x, "matrix", [4, 4])
    var lead = lead_of(x, 2)
    var count = product_of(lead)
    var c = RotationCall()
    var at = c.operand(x)
    var into = c.more(16 * count)
    c.send()
    c.step[RT_RIGID_FROM_MATRIX](count, 4000, StepInts(at, 0, 0, into, 1 if normalize else 0))
    var row = c.word(RT_OWN)
    if row != Int(RT_NO_ERROR):
        raise Error("ValueError: Expected last row of transformation matrix " + String(row) + " to be exactly [0, 0, 0, 1]")
    var bad = c.refused()
    if bad >= 0:
        raise Error(String(_NOT_POSITIVE).replace("{item}", String(bad)))
    return _done(c.answer("matrix", into, with_tail(lead, [4, 4])))


comptime _NOT_POSITIVE = "ValueError: Non-positive determinant (left-handed or null coordinate frame) in rotation matrix {item}."


def _rigid_split(x: FnArray) raises -> Int:
    var lead = lead_of(x, 2)
    var count = product_of(lead)
    var c = RotationCall()
    var at = c.operand(x)
    var move = c.more(3 * count)
    var turn = c.more(4 * count)
    c.send()
    c.step[RT_RIGID_SPLIT](count, 100, StepInts(at, 0, 0, move, turn))
    var fields = List[ResultArray]()
    fields.append(c.answer("translation", move, with_tail(lead, [3])))
    fields.append(c.answer("rotation", turn, with_tail(lead, [4])))
    return fields_mint(fields^)


def _power[STEP: Int](x: FnArray, n: Float64, tail: List[Int], var name: String) raises -> Int:
    var lead = lead_of(x, len(tail))
    var count = product_of(lead)
    var c = RotationCall()
    var at = c.operand(x)
    var by = c.number(dw(n))
    var into = c.more(count * product_of(tail))
    c.send()
    c.step[STEP](count, 1200, StepInts(at, by, 0, into))
    return _done(c.answer(name^, into, with_tail(lead, tail)))


def _rotation(operation: Int, a: FnIntPtr, q: FnIntPtr, given: Float64) raises -> Int:
    """The operations on rotations."""
    var flag = q[unsafe_offset=_FLAG]
    var second = q[unsafe_offset=_FLAG2]
    if operation == ROTATION_FN_FROM_EULER:
        return _from_euler(a, q)
    if operation == ROTATION_FN_AS_EULER:
        return _as_euler(a, q)
    if operation == ROTATION_FN_FROM_DAVENPORT or operation == ROTATION_FN_AS_DAVENPORT:
        return _davenport(a, q, operation == ROTATION_FN_AS_DAVENPORT)
    if operation == ROTATION_FN_CONCATENATE:
        return _concatenated(a, [4], "quat")
    if operation == ROTATION_FN_IDENTITY:
        return _made[RT_IDENTITY](_shape_asked(a, q), [4], "quat", 0)
    if operation == ROTATION_FN_RANDOM:
        var seed = q[unsafe_offset=42] if fn_given(q, 43) else Int(seed_of_none(SEED_NONE_SAMPLER, "Rotation.random"))
        return _made[RT_RANDOM](_shape_asked(a, q), [4], "quat", seed)
    if operation == ROTATION_FN_CREATE_GROUP:
        return _group(a, q)
    if operation == ROTATION_FN_SLERP:
        return _slerp(a, q)
    if operation == ROTATION_FN_SPLINE:
        return _spline(a, q)
    if operation == ROTATION_FN_SPLINE_AT:
        return _spline_at(a, q)
    if operation == ROTATION_FN_APPROX_EQUAL:
        return _approx(a, q, given)
    if operation == ROTATION_FN_REDUCE:
        return _reduce(a, q)
    var x = _array(a, q, 0)
    if operation == ROTATION_FN_ALIGN_VECTORS:
        var y = _array(a, q, 1)
        for k in range(2):  # small-loop(a and b)
            var dims = x.dims.copy() if k == 0 else y.dims.copy()
            if len(dims) < 1 or len(dims) > 2 or dims[len(dims) - 1] != 3 or dims[0] == 0:
                raise Error("ValueError: Expected input `" + String("a" if k == 0 else "b") + "` to have shape (3,) or (N, 3), got "
                            + fn_shape_text(dims))
        if x.count() != y.count():
            raise Error("ValueError: Expected inputs `a` and `b` to have same shapes, got " + fn_shape_text(x.dims) + " and "
                        + fn_shape_text(y.dims) + " respectively.")
        return fields_mint(align_of(x, y, _array(a, q, 2), flag != 0))
    if operation == ROTATION_FN_FROM_MATRIX:
        _wanted(x, "matrix", [3, 3])
        return _same[RT_FROM_MATRIX](x, [3, 3], [4], "quat", 4000, flag, 0, _NOT_POSITIVE)
    if operation == ROTATION_FN_FROM_ROTVEC:
        _wanted(x, "rot_vec", [3])
        return _same[RT_FROM_ROTVEC](x, [3], [4], "quat", 400, flag)
    if operation == ROTATION_FN_FROM_MRP:
        _wanted(x, "mrp", [3])
        return _same[RT_FROM_MRP](x, [3], [4], "quat", 40)
    _wanted(x, "quat", [4])
    var lead = lead_of(x, 1)
    if operation == ROTATION_FN_FROM_QUAT:
        return _same[RT_FROM_QUAT](x, [4], [4], "quat", 40, flag, second, "ValueError: Found zero norm quaternions in `quat`.")
    if operation == ROTATION_FN_AS_QUAT:
        return _same[RT_AS_QUAT](x, [4], [4], "quat", 8, flag, second)
    if operation == ROTATION_FN_AS_MATRIX:
        return _same[RT_AS_MATRIX](x, [4], [3, 3], "matrix", 40)
    if operation == ROTATION_FN_AS_ROTVEC:
        return _same[RT_AS_ROTVEC](x, [4], [3], "rotvec", 400, flag)
    if operation == ROTATION_FN_AS_MRP:
        return _same[RT_AS_MRP](x, [4], [3], "mrp", 20)
    if operation == ROTATION_FN_INV:
        return _same[RT_INVERSE](x, [4], [4], "quat", 8)
    if operation == ROTATION_FN_MAGNITUDE:
        return _same[RT_MAGNITUDE](x, [4], List[Int](), "angles", 200)
    if operation == ROTATION_FN_POWER:
        return _power[RT_POWER](x, given, [4], "quat")
    if operation == ROTATION_FN_MEAN:
        return _done(mean_of(x, _array(a, q, 1), _axes_of(a, q), a[unsafe_offset=6] == 0, False, "quat"))
    var y = _array(a, q, 1)
    if operation == ROTATION_FN_MULTIPLY:
        _wanted(y, "other", [4])
        var other = lead_of(y, 1)
        return _pair[RT_MULTIPLY](x, y, 1, 1, [4], "quat", 40, "ValueError: Cannot broadcast " + fn_shape_text(lead) + " rotations in first to "
                                  + fn_shape_text(other) + " rotations in second object.")
    if operation == ROTATION_FN_APPLY:
        if y.rank() < 1 or y.dims[y.rank() - 1] != 3:
            raise Error("ValueError: Expected input of shape (..., 3), got " + fn_shape_text(y.dims) + ".")
        return _pair[RT_APPLY](x, y, 1, 1, [3], "vectors", 80, _no_broadcast(lead, lead_of(y, 1), "rotations", "vectors"), flag)
    raise Error("RuntimeError: mojolearn rotation entry: unknown operation " + String(operation))


def _transform(operation: Int, a: FnIntPtr, q: FnIntPtr, given: Float64) raises -> Int:
    """The operations on rigid transforms."""
    var flag = q[unsafe_offset=_FLAG]
    if operation == ROTATION_FN_RIGID_FROM_ROTATION:
        return _rigid(a, q, 0, -1)
    if operation == ROTATION_FN_RIGID_FROM_TRANSLATION:
        return _rigid(a, q, -1, 0)
    if operation == ROTATION_FN_RIGID_FROM_COMPONENTS:
        return _rigid(a, q, 1, 0)
    if operation == ROTATION_FN_RIGID_CONCATENATE:
        return _concatenated(a, [4, 4], "matrix")
    if operation == ROTATION_FN_RIGID_IDENTITY:
        return _made[RT_IDENTITY](_shape_asked(a, q), [4, 4], "matrix", 1)
    var x = _array(a, q, 0)
    if operation == ROTATION_FN_RIGID_FROM_MATRIX:
        return _rigid_from_matrix(x, flag != 0)
    if operation == ROTATION_FN_RIGID_FROM_EXP:
        _wanted(x, "exp_coords", [6])
        return _same[RT_RIGID_FROM_EXP](x, [6], [4, 4], "matrix", 900)
    if operation == ROTATION_FN_RIGID_FROM_DUAL:
        _wanted(x, "dual_quat", [8])
        return _same[RT_RIGID_FROM_DUAL](x, [8], [4, 4], "matrix", 120, q[unsafe_offset=_FLAG2])
    _wanted(x, "matrix", [4, 4])
    if operation == ROTATION_FN_RIGID_AS_EXP:
        return _same[RT_RIGID_AS_EXP](x, [4, 4], [6], "exp_coords", 1000)
    if operation == ROTATION_FN_RIGID_AS_DUAL:
        return _same[RT_RIGID_AS_DUAL](x, [4, 4], [8], "dual_quat", 120, q[unsafe_offset=_FLAG2])
    if operation == ROTATION_FN_RIGID_AS_COMPONENTS:
        return _rigid_split(x)
    if operation == ROTATION_FN_RIGID_INV:
        return _same[RT_RIGID_INVERSE](x, [4, 4], [4, 4], "matrix", 40)
    if operation == ROTATION_FN_RIGID_POWER:
        return _power[RT_RIGID_POWER](x, given, [4, 4], "matrix")
    if operation == ROTATION_FN_RIGID_MEAN:
        return _done(mean_of(x, _array(a, q, 1), _axes_of(a, q), a[unsafe_offset=6] == 0, True, "matrix"))
    var y = _array(a, q, 1)
    if operation == ROTATION_FN_RIGID_MULTIPLY:
        _wanted(y, "other", [4, 4])
        return _pair[RT_RIGID_MULTIPLY](x, y, 2, 2, [4, 4], "matrix", 100, _no_broadcast(lead_of(x, 2), lead_of(y, 2), "transforms", "transforms"))
    if operation == ROTATION_FN_RIGID_APPLY:
        _wanted(y, "vector", [3])
        return _pair[RT_RIGID_APPLY](x, y, 2, 1, [3], "vectors", 40, _no_broadcast(lead_of(x, 2), lead_of(y, 1), "transforms", "vectors"), flag)
    raise Error("RuntimeError: mojolearn rotation entry: unknown operation " + String(operation))


def rotation_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                         sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.rotation.functions.v1" (module note)."""
    try:
        if na != ROTATION_FN_ADDRESSES or np != ROTATION_FN_INTS or nf != ROTATION_FN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn rotation entry: the request layout differs")
        var a = fn_ints(aa)
        var q = fn_ints(pp)
        var given = fn_floats(ff)[unsafe_offset=0]
        fn_ints(result)[unsafe_offset=0] = (_rotation(operation, a, q, given) if operation < ROTATION_FN_RIGID_FROM_MATRIX
                                            else _transform(operation, a, q, given))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""READING IDL .sav FILES (scipy.io's readsav), by the public description of the format that its users keep (C. Markwardt, "Unofficial
Format Specification for the IDL SAVE File"): the vendor publishes none.

THE FILE. Two characters SR and two bytes, 0 and 4, or 0 and 6 where each record is packed; then records, every number with its
greatest byte first and every part padded to four bytes. A record is its type, where the next one begins (the low and the high half of
a 64-bit number) and four bytes more; in a packed file the rest of it is a zlib stream. READ: a variable (type 2) and a value of the
heap (16), each a name or a number, what it is, the word 7 and the numbers; up to the end mark (6). The other records say who wrote the
file, or hold compiled routines and system variables: passed over.

WHAT A VALUE IS: a type code and flags, 4 an array, 32 a structure. An array states its bytes, its elements and its extents, the first
the fastest; a structure its fields, each a place, a type and flags, then their names, the extents of the array ones and the
description of the structures inside; one named before may stand by its name alone. An int16 takes four bytes, its own the last two;
bytes are packed behind their count.

THE ANSWER, by the grammar of core/result_array.mojo: `variables` maps each name, in lower case, to its value: a number, a text, or an
array in row-major order, its axes the file's the other way about, as SciPy gives them. An array of texts is a line of them, of more
axes lists of lines. A structure is a mapping of its fields, each with the structure's own axes in front (one row where IDL has one
structure): what the columns of SciPy's record array hold. A pointer is the value it points to, an array of them a list; a null
pointer and an undefined variable are an empty list, SciPy's None.

REFUSED IN WORDS: pointers that go round or deeper than _DEEPEST. An object is read as the structure behind it.

Where a row of structures begins is known only when the one before it has been read (texts have no fixed size), so the rows are read
one after another; the numbers of an array are turned over the host's cores, and packed records are unpacked side by side. No state."""
from std.collections import Dict
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64, FN_I32, FN_I64, FN_U32, FN_U8, fn_item_bytes
from core.host_column import host_items
from core.member_dtypes import MEMBER_I16, MEMBER_U16, MEMBER_U64
from core.result_array import result_shaped
from core.result_keys import answer_text_key
from formats.formats_io import mi_i32, mi_i64, mi_inflate, mi_u32
from formats.io_mat_read import mat_stored_bytes
from formats.io_words import IoAnswer
from formats.text_parts import io_text

#: how deep structures and pointers are followed, and how many values behind pointers one file may ask for
comptime _DEEPEST = 64
comptime _POINTED_MOST = 1 << 20
#: the most fields of a structure, with those of the structures inside it
comptime _LEAVES_MOST = 1 << 16

comptime _VARIABLE = 2
comptime _END = 6
comptime _HEAP = 16

comptime _BYTE = 1
comptime _INT = 2
comptime _TEXT = 7
comptime _POINTER = 10
comptime _OBJECT = 11
comptime _UINT = 12

comptime _FLAG_SYSTEM = 2
comptime _FLAG_ARRAY = 4
comptime _FLAG_STRUCTURE = 32


def _refused(text: String) -> Error:
    return Error("ValueError: mojolearn.io.readsav: " + text)


# ---------------------------------------------------------------- the words


def _need(at: Int, bytes: Int, stop: Int) raises:
    if bytes < 0 or bytes > stop - at:
        raise _refused("the file ends inside a record")


def _long(data: List[UInt8], mut at: Int, stop: Int) raises -> Int:
    _need(at, 4, stop)
    at += 4
    return mi_i32(data, at - 4, True)


def _padded(at: Int) -> Int:
    return (at + 3) // 4 * 4


def _string(data: List[UInt8], mut at: Int, stop: Int) raises -> String:
    """A name: its length, its characters, the padding."""
    var n = _long(data, at, stop)
    if n <= 0:
        return String()
    _need(at, n, stop)
    var text = io_text(data, at, at + n)
    at = _padded(at + n)
    return text^


def _text_value(data: List[UInt8], mut at: Int, stop: Int) raises -> String:
    """A text among the values: its length stands twice, of an empty one once."""
    if _long(data, at, stop) <= 0:
        return String()
    return _string(data, at, stop)


def _dtype_of(code: Int) raises -> Int:
    """The numbers of an IDL type; -1 for texts and pointers."""
    if code == _BYTE:
        return FN_U8
    if code == _INT:
        return MEMBER_I16
    if code == 3:
        return FN_I32
    if code == 4:
        return FN_F32
    if code == 5:
        return FN_F64
    if code == 6:
        return FN_C64
    if code == 9:
        return FN_C128
    if code == _UINT:
        return MEMBER_U16
    if code == 13:
        return FN_U32
    if code == 14:
        return FN_I64
    if code == 15:
        return MEMBER_U64
    if code == _TEXT or code == _POINTER or code == _OBJECT:
        return -1
    raise _refused("a value has the type " + String(code) + ", which is none of IDL's")


# ---------------------------------------------------------------- what a value is


struct _Extents(Copyable, Movable):
    """An array's extents, the last the fastest, and its elements; of a single value none, and 1."""
    var count: Int
    var dims: List[Int]

    def __init__(out self):
        self.count = 1
        self.dims = List[Int]()


def _extents(data: List[UInt8], mut at: Int, stop: Int) raises -> _Extents:
    """An array's description: 8 with 32-bit counts, 18 with 64-bit ones."""
    var form = _long(data, at, stop)
    if form != 8 and form != 18:
        raise _refused("an array's description begins with " + String(form))
    var wide = form == 18
    var got = _Extents()
    _need(at, 32 if wide else 24, stop)
    var axes: Int
    var held = 8
    if wide:  # (8 bytes, the bytes, the elements)
        got.count = mi_i64(data, at + 16, True)
        at += 24
        axes = _long(data, at, stop)
        at += 8
    else:  # (4 bytes, the bytes, the elements, the axes, 8 bytes, how many extents stand here)
        got.count = mi_i32(data, at + 8, True)
        axes = mi_i32(data, at + 12, True)
        at += 24
        held = _long(data, at, stop)
    if axes < 1 or axes > 8 or held < axes or held > 8:
        raise _refused("an array has " + String(axes) + " axes of " + String(held))
    var given = List[Int]()
    var count = 1
    for k in range(held):  # small-loop(the extents: at most 8)
        if wide:
            _ = _long(data, at, stop)
        var n = _long(data, at, stop)
        if k < axes:
            if n < 1 or count > 140737488355328 // n:
                raise _refused("an extent of " + String(n) + " is no array's")
            given.append(n)
            count *= n
    if count != got.count:
        raise _refused("an array of " + String(got.count) + " elements has the extents of " + String(count))
    for k in range(axes):  # small-loop(the axes)
        got.dims.append(given[axes - 1 - k])
    return got^


struct _Field(Copyable, Movable):
    """One field of a structure."""
    var name: String
    var code: Int
    var flags: Int
    var extents: _Extents
    var inside: Int  #: the description of the structure it is, -1 for another value

    def __init__(out self, code: Int, flags: Int):
        self.name = String()
        self.code = code
        self.flags = flags
        self.extents = _Extents()
        self.inside = -1


struct _Form(Copyable, Movable):
    """A structure's description."""
    var name: String
    var fields: List[_Field]
    var leaves: Int  #: its fields that are no structures, with those of the structures inside

    def __init__(out self, var name: String):
        self.name = name^
        self.fields = List[_Field]()
        self.leaves = 0


def _form(mut forms: List[_Form], data: List[UInt8], mut at: Int, stop: Int, depth: Int) raises -> Int:
    """A structure's description, among `forms`; those inside it are read by this function again."""
    if depth > _DEEPEST:
        raise _refused("structures are nested more than " + String(_DEEPEST) + " deep")
    var start = _long(data, at, stop)
    if start != 9:
        raise _refused("a structure's description begins with " + String(start))
    var name = _string(data, at, stop)
    var known = _long(data, at, stop)
    var count = _long(data, at, stop)
    _ = _long(data, at, stop)  # (its bytes in IDL's memory)
    if (known & 1) != 0:  # by its name alone: the last one described under it
        for k in range(len(forms) - 1, -1, -1):  # small-loop(the structures described so far)
            if forms[k].name == name:
                return k
        raise _refused("the structure '" + name + "' is used and described nowhere")
    if count < 0 or count > (stop - at) // 12:
        raise _refused("the file ends inside a structure's description")
    var made = _Form(name^)
    for _ in range(count):  # small-loop(the fields)
        var place = _long(data, at, stop)
        if place == -1:
            _need(at, 8, stop)
            at += 8
        var code = _long(data, at, stop)
        var flags = _long(data, at, stop)
        made.fields.append(_Field(code, flags))
    for k in range(count):  # small-loop(the fields)
        made.fields[k].name = _string(data, at, stop).lower()
        for j in range(k):  # small-loop(those before it)
            if made.fields[j].name == made.fields[k].name:
                raise _refused("a structure has the field '" + made.fields[k].name + "' twice")
    for k in range(count):  # small-loop(the fields)
        if (made.fields[k].flags & _FLAG_ARRAY) != 0:
            made.fields[k].extents = _extents(data, at, stop)
    for k in range(count):  # small-loop(the fields)
        if (made.fields[k].flags & _FLAG_STRUCTURE) != 0:
            var inside = _form(forms, data, at, stop, depth + 1)
            made.fields[k].inside = inside
            made.leaves += forms[inside].leaves
        else:
            _ = _dtype_of(made.fields[k].code)
            made.leaves += 1
        if made.leaves > _LEAVES_MOST:  # (a description by name may double what it names, again and again)
            raise _refused("a structure has more than " + String(_LEAVES_MOST) + " fields with those inside it")
    if (known & 6) != 0:  # a class: its name, and those it inherits from, described again
        _ = _string(data, at, stop)
        var above = _long(data, at, stop)
        if above < 0 or above > (stop - at) // 4:
            raise _refused("the file ends inside a class's description")
        for _ in range(above):  # small-loop(the classes above it)
            _ = _string(data, at, stop)
        for _ in range(above):  # small-loop(the classes above it)
            _ = _form(forms, data, at, stop, depth + 1)
    forms.append(made^)
    return len(forms) - 1


struct _Held(Copyable, Movable):
    """A variable, or a value of the heap: what it is and where its numbers stand."""
    var name: String
    var number: Int  #: on the heap: what a pointer to it holds
    var field: _Field
    var there: Bool  #: False: an undefined variable
    var at: Int
    var stop: Int

    def __init__(out self, var name: String, number: Int, var field: _Field, stop: Int):
        self.name = name^
        self.number = number
        self.field = field^
        self.there = False
        self.at = stop
        self.stop = stop


struct _Sav(Movable):
    """The file: its bytes, unpacked, the structures it describes, its variables and its heap."""
    var data: List[UInt8]
    var forms: List[_Form]
    var variables: List[_Held]
    var heap: List[_Held]
    var places: Dict[Int, Int]  #: from what a pointer holds to the place in `heap`
    var pointed: Int  #: the values behind pointers read so far

    def __init__(out self, var data: List[UInt8]) raises:
        self.data = data^
        self.forms = List[_Form]()
        self.variables = List[_Held]()
        self.heap = List[_Held]()
        self.places = Dict[Int, Int]()
        self.pointed = 0
        var at = 4
        while True:  # driver-loop: over the records
            _need(at, 16, len(self.data))
            var kind = mi_i32(self.data, at, True)
            if kind == _END:
                break
            var next = _next(self.data, at)
            if kind == _VARIABLE or kind == _HEAP:
                self.hold(kind, at + 16, next)
            at = next

    def hold(mut self, kind: Int, start: Int, stop: Int) raises:
        """One record of a value: described now, for a later one may name its structure, and read when it is asked for."""
        var at = start
        var name = String()
        var number = 0
        if kind == _VARIABLE:
            name = _string(self.data, at, stop).lower()
        else:
            number = _long(self.data, at, stop)
            _ = _long(self.data, at, stop)
        var code = _long(self.data, at, stop)
        var flags = _long(self.data, at, stop)
        if (flags & _FLAG_SYSTEM) != 0:  # (IDL's own variables, !P and the like)
            return
        var field = _Field(code, flags)
        if (flags & (_FLAG_STRUCTURE | _FLAG_ARRAY)) != 0:
            field.extents = _extents(self.data, at, stop)
        if (flags & _FLAG_STRUCTURE) != 0:
            field.inside = _form(self.forms, self.data, at, stop, 0)
        var one = _Held(name^, number, field^, stop)
        if code != 0:
            if _long(self.data, at, stop) != 7:
                raise _refused("the numbers of '" + one.name + "' do not begin where they should")
            one.there = True
            one.at = at
        if kind == _VARIABLE:
            self.variables.append(one^)
        else:
            self.places[number] = len(self.heap)
            self.heap.append(one^)


def _next(data: List[UInt8], at: Int) raises -> Int:
    """Where the record after the one at `at` begins."""
    var next = mi_u32(data, at + 4, True) + (mi_u32(data, at + 8, True) << 32)
    if next < at + 16 or next > len(data):
        raise _refused("a record ends at byte " + String(next) + ", outside the file")
    return next


# ---------------------------------------------------------------- a packed file


def _unpacked(data: List[UInt8]) raises -> List[UInt8]:
    """The file with every record as an unpacked file has it."""
    var starts = List[Int]()
    var stops = List[Int]()
    var at = 4
    while True:  # driver-loop: over the records
        _need(at, 16, len(data))
        if mi_i32(data, at, True) == _END:
            break
        starts.append(at)
        at = _next(data, at)
        stops.append(at)
    var n = len(starts)
    var bodies = List[List[UInt8]](length=n, fill=List[UInt8]())
    var why = List[String](length=n, fill=String())

    def one(k: Int) {mut bodies, mut why, imm data, imm starts, imm stops}:
        var own = List[UInt8](capacity=max(stops[k] - starts[k] - 16, 1))
        own.extend(Span(data)[starts[k] + 16 : stops[k]])
        try:
            bodies[k] = mi_inflate(own, 0, 15, "a record of the .sav file")
        except problem:
            why[k] = String(problem)

    host_items(one, n, 32 * len(data))
    var file: List[UInt8] = [UInt8(83), UInt8(82), UInt8(0), UInt8(4)]
    for k in range(n):  # driver-loop: over the records, in order
        if why[k].byte_length() > 0:
            raise Error(why[k])
        var next = _padded(len(file) + 16 + len(bodies[k]))
        file.extend(Span(data)[starts[k] : starts[k] + 4])
        _put_big(file, next & 0xFFFFFFFF)
        _put_big(file, next >> 32)
        _put_big(file, 0)
        file.extend(Span(bodies[k]))
        file.resize(next, UInt8(0))
    _put_big(file, _END)
    file.resize(len(file) + 12, UInt8(0))
    return file^


def _put_big(mut file: List[UInt8], word: Int):
    for b in range(4):  # small-loop(a word's bytes)
        file.append(UInt8((word >> (24 - 8 * b)) & 255))


# ---------------------------------------------------------------- the values


struct _Column(Copyable, Movable):
    """One value of the answer while the file is read: numbers, the least byte first, texts, or the numbers pointers hold."""
    var path: String
    var code: Int
    var dims: List[Int]
    var bytes: List[UInt8]
    var texts: List[String]
    var pointers: List[Int]

    def __init__(out self, var path: String, code: Int, var dims: List[Int]):
        self.path = path^
        self.code = code
        self.dims = dims^
        self.bytes = List[UInt8]()
        self.texts = List[String]()
        self.pointers = List[Int]()


def _take(mut column: _Column, data: List[UInt8], f: _Field, mut at: Int, stop: Int) raises:
    """The value, or the array of them, that stands at `at`, behind what the column has."""
    var array = (f.flags & _FLAG_ARRAY) != 0
    var count = f.extents.count
    if f.code == _BYTE:  # packed, behind their count
        if _long(data, at, stop) != count:
            raise _refused("the bytes of a value are not as many as its extents")
        _need(at, count, stop)
        column.bytes.extend(Span(data)[at : at + count])
        at = _padded(at + count)
        return
    var dtype = _dtype_of(f.code)
    if dtype < 0:
        if count > (stop - at) // 4:
            raise _refused("the file ends inside an array")
        for _ in range(count):  # small-loop(texts, or pointers: each where the one before it ends)
            if f.code == _TEXT:
                column.texts.append(_text_value(data, at, stop))
            else:
                column.pointers.append(_long(data, at, stop))
        return
    var short = f.code == _INT or f.code == _UINT  # (two bytes at the end of four)
    var item = fn_item_bytes(dtype)
    var stored = 4 if short else item
    if count > (stop - at) // stored:
        raise _refused("the file ends inside an array")
    if short:
        if array:
            var halves = List[UInt8](length=2 * count, fill=UInt8(0))
            var start = at

            def one(i: Int) {mut halves, imm data, imm start}:
                halves[2 * i] = data[start + 4 * i + 3]
                halves[2 * i + 1] = data[start + 4 * i + 2]

            host_items(one, count, 2 * count)
            column.bytes.extend(Span(halves))
        else:
            column.bytes.append(data[at + 3])
            column.bytes.append(data[at + 2])
    else:
        var word = item // 2 if dtype == FN_C64 or dtype == FN_C128 else item  # (a complex number is two of them)
        if array:
            var turned = mat_stored_bytes(data, at, count * (item // word), word, True)
            column.bytes.extend(Span(turned)[0 : count * item])
        else:
            for w in range(item // word):  # small-loop(a number, or its two parts)
                for b in range(word):  # small-loop(its bytes)
                    column.bytes.append(data[at + w * word + word - 1 - b])
    at += stored * count


def _columns(mut answer: IoAnswer, mut columns: List[_Column], forms: List[_Form], form: Int, path: String, dims: List[Int]) raises:
    """An empty column for every field of a structure and of those inside it, in the order the numbers stand in the file."""
    if len(forms[form].fields) == 0:
        answer.nesting.as_empty_mapping(path)
    for k in range(len(forms[form].fields)):  # small-loop(the fields)
        ref f = forms[form].fields[k]
        var own = dims.copy()
        for d in range(len(f.extents.dims)):  # small-loop(the field's own axes)
            own.append(f.extents.dims[d])
        if len(own) > 8:
            raise _refused("the field '" + f.name + "' has " + String(len(own)) + " axes with those of its structures; at most 8 are answered")
        var name = path + "." + answer_text_key(f.name)
        if f.inside >= 0:
            _columns(answer, columns, forms, f.inside, name, own)
        else:
            columns.append(_Column(name^, f.code, own^))


def _rows(mut columns: List[_Column], first: Int, forms: List[_Form], form: Int, count: Int, data: List[UInt8], mut at: Int, stop: Int) raises:
    """The rows of an array of structures, into its columns from number `first` on; those of a structure inside by this function
    again (its depth is that of the description, which `_form` bounds)."""
    if forms[form].leaves == 0:
        return
    if count > (stop - at) // 4:
        raise _refused("the file ends inside an array of structures")
    for _ in range(count):  # the rows, in order (module note)
        var c = first
        for k in range(len(forms[form].fields)):  # small-loop(the fields)
            ref f = forms[form].fields[k]
            if f.inside >= 0:
                _rows(columns, c, forms, f.inside, f.extents.count, data, at, stop)
                c += forms[f.inside].leaves
            else:
                _take(columns[c], data, f, at, stop)
                c += 1


def _item_paths(mut answer: IoAnswer, path: String, dims: List[Int]) -> List[String]:
    """The path of every item of lists of lists of the extents `dims`, the last the fastest."""
    var paths: List[String] = [path.copy()]
    for d in range(len(dims)):  # small-loop(the axes)
        var deeper = List[String]()
        for p in range(len(paths)):  # small-loop(the lists of one depth)
            answer.nesting.as_list(paths[p], dims[d])
            for i in range(dims[d]):  # small-loop(a list's items)
                deeper.append(paths[p] + "." + String(i))
        paths = deeper^
    return paths^


def _texts_put(mut answer: IoAnswer, column: _Column) raises:
    """One text, a line of them, or lists of lines."""
    var axes = len(column.dims)
    if axes == 0:
        answer.text(column.path, column.texts[0])
        return
    var before = column.dims.copy()
    var width = before.pop()
    var paths = _item_paths(answer, column.path, before)
    for p in range(len(paths)):  # small-loop(the lines)
        var line = List[String](capacity=max(width, 1))
        for i in range(width):  # small-loop(a line's texts)
            line.append(column.texts[p * width + i])
        answer.texts(paths[p], line)


def _value(mut answer: IoAnswer, path: String, mut file: _Sav, held: _Held, depth: Int) raises:
    """A variable, or a value of the heap, as the fields under `path`; what its pointers point to by this function again."""
    if depth > _DEEPEST:
        raise _refused("pointers go round, or more than " + String(_DEEPEST) + " deep, at '" + path + "'")
    if not held.there:
        answer.nesting.as_list(path, 0)
        return
    var columns = List[_Column]()
    var at = held.at
    if held.field.inside >= 0:
        _columns(answer, columns, file.forms, held.field.inside, path, held.field.extents.dims)
        _rows(columns, 0, file.forms, held.field.inside, held.field.extents.count, file.data, at, held.stop)
    else:
        columns.append(_Column(path.copy(), held.field.code, held.field.extents.dims.copy()))
        _take(columns[0], file.data, held.field, at, held.stop)
    for c in range(len(columns)):  # driver-loop: over the value, or the structure's fields
        ref column = columns[c]
        if column.code == _TEXT:
            _texts_put(answer, column)
            continue
        if column.code != _POINTER and column.code != _OBJECT:
            var bytes = column.bytes.copy() if len(column.bytes) >= 8 else _eight(column.bytes)
            answer.put(result_shaped(column.path.copy(), _dtype_of(column.code), column.dims, bytes^))
            continue
        var paths = _item_paths(answer, column.path, column.dims)
        for p in range(len(paths)):  # driver-loop: over the pointers
            var target = file.places.get(column.pointers[p], -1) if column.pointers[p] != 0 else -1
            if target < 0:
                answer.nesting.as_list(paths[p], 0)  # a null pointer, or one to a value that was freed
                continue
            file.pointed += 1
            if file.pointed > _POINTED_MOST:
                raise _refused("the pointers lead to more than " + String(_POINTED_MOST) + " values")
            var there = file.heap[target].copy()
            _value(answer, paths[p], file, there, depth + 1)


def _eight(bytes: List[UInt8]) -> List[UInt8]:
    """A field's bytes are eight at least (core/result_array.mojo)."""
    var got = bytes.copy()
    got.resize(8, UInt8(0))
    return got^


def sav_read(mut answer: IoAnswer, var data: List[UInt8]) raises:
    """readsav: the mapping `variables`; of a variable that stands twice, the last."""
    if len(data) < 4 or data[0] != UInt8(83) or data[1] != UInt8(82):
        raise _refused("Invalid SIGNATURE: the file does not begin with SR")
    if data[2] != UInt8(0) or (data[3] != UInt8(4) and data[3] != UInt8(6)):
        raise _refused("Invalid RECFMT: " + String(Int(data[2])) + " " + String(Int(data[3])) + " is no form of the file that is read")
    if data[3] == UInt8(6):
        var plain = _unpacked(data)
        swap(data, plain)
    var file = _Sav(data^)
    var found = 0
    for k in range(len(file.variables)):  # driver-loop: over the variables
        var last = True
        for j in range(k + 1, len(file.variables)):  # small-loop(those after it)
            last = last and file.variables[j].name != file.variables[k].name
        if not last:
            continue
        found += 1
        var one = file.variables[k].copy()
        _value(answer, "variables." + answer_text_key(one.name), file, one, 0)
    if found == 0:
        answer.nesting.as_empty_mapping("variables")

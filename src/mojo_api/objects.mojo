# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MOJO ADAPTER'S OBJECTS THAT HOLD A FIT (lane w779; hand-written, generic): scipy.interpolate's classes, from the
manifest's "objects". A generated struct (mojo_api/objects_generated.mojo) holds one `HeldFit`: the named values and
arrays its functions take besides a method's own. Its constructor calls the object's fit once and keeps the outputs;
each method is one `frozen_call_own` (mojo_api/functions.mojo) of a public function with what is held. Nothing is
computed here, and nothing here names an object, an argument or a function.
"""
from mojo_api.capi_extern import SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from mojo_api.functions import FunctionArray, FunctionOutputs, frozen_call_own, function_call
from mojo_api.member import mojo_api_error, named_int
from mojo_api.values import SchemaValue


def _place(names: List[String], name: String) -> Int:
    """The place of `name` among a few names, -1 when it is not one of them."""
    for k in range(len(names)):  # small-loop(an object's names: at most a dozen)
        if names[k] == name:
            return k
    return -1


struct Points(Movable):
    """The points asked for: one array of them, or a list of the coordinate arrays, one per dimension, which broadcast
    against one another (SciPy's `(X, Y)`)."""

    var arrays: List[FunctionArray]

    @implicit
    def __init__(out self, var array: FunctionArray):
        self.arrays = List[FunctionArray]()
        self.arrays.append(array^)

    @implicit
    def __init__(out self, var arrays: List[FunctionArray]):
        self.arrays = arrays^


struct HeldFit(Movable):
    """What an object holds: `keys` / `values` its named values, `array_keys` / `arrays` its arrays (moved in, never
    copied), as function_call takes them; `notices` the warnings its fit left."""

    var keys: List[String]
    var values: List[SchemaValue]
    var array_keys: List[String]
    var arrays: List[FunctionArray]
    var notices: List[String]

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.array_keys = List[String]()
        self.arrays = List[FunctionArray]()
        self.notices = List[String]()

    def array(self, name: String) raises -> FunctionArray:
        """A copy of the array held under `name` (a spline's coefficients "c")."""
        var k = _place(self.array_keys, name)
        if k < 0:
            raise mojo_api_error("the object holds no array '" + name + "'")
        return self.arrays[k].copy()

    def array_beside(self, name: String, held: String, mut array_keys: List[String],
                     mut arrays: List[FunctionArray]):
        """Puts a copy of the array held under `held` into a call's arrays as `name`, unless the call already gives it or
        none is held (lane w1325: what goes with an object given as one array)."""
        var k = _place(self.array_keys, held)
        if k >= 0 and _place(array_keys, name) < 0:
            array_keys.append(name.copy())
            arrays.append(self.arrays[k].copy())

    def lent(self, operand: List[String], targets: List[String]) -> HeldFit:
        """Copies of the arrays held under `operand`, each under its name of `targets`, as a method's own arguments: the
        other object of an operator (lane w813)."""
        var given = HeldFit()
        for i in range(len(operand)):  # small-loop(an object's arrays: at most a dozen)
            var k = _place(self.array_keys, operand[i])
            if k >= 0:
                given.array_keys.append(targets[i].copy())
                given.arrays.append(self.arrays[k].copy())
        return given^

    def value(self, name: String) raises -> SchemaValue:
        """The value held under `name` ("extrapolate")."""
        var k = _place(self.keys, name)
        if k < 0:
            raise mojo_api_error("the object holds no value '" + name + "'")
        return self.values[k].copy()

    def put(mut self, name: String, var value: SchemaValue):
        """Holds `value` under `name`, in the place of the one held."""
        var k = _place(self.keys, name)
        if k < 0:
            self.keys.append(name.copy())
            self.values.append(value^)
        else:
            self.values[k] = value^

    def put_given(mut self, name: String, var value: SchemaValue):
        """`put`, but None leaves what is held (a method's extrapolate=None is the object's own)."""
        if value.kind != SCHEMA_VALUE_NONE:
            self.put(name, value^)

    def put_array(mut self, name: String, var array: FunctionArray):
        """Holds `array` under `name`, in the place of the one held."""
        var k = _place(self.array_keys, name)
        if k < 0:
            self.array_keys.append(name.copy())
            self.arrays.append(array^)
        else:
            self.arrays[k] = array^

    def put_list(mut self, name: String, var arrays: List[FunctionArray]):
        """Holds a list of arrays (a grid's axes), each under `name`, in order."""
        while len(arrays) > 0:  # small-loop(the list's arrays)
            self.array_keys.append(name.copy())
            self.arrays.append(arrays.pop(0))

    def put_points(mut self, name: String, var points: Points):
        """Holds the arrays of the points asked for, each under `name`, in order."""
        var arrays = List[FunctionArray]()
        swap(arrays, points.arrays)
        self.put_list(name, arrays^)

    def says(self, name: String, text: String) -> Bool:
        """The value held under `name` is the text `text`."""
        var k = _place(self.keys, name)
        return k >= 0 and self.values[k].kind == SCHEMA_VALUE_TEXT and self.values[k].text == text

    def lacks(self, name: String) -> Bool:
        """No value is held under `name`, or None."""
        var k = _place(self.keys, name)
        return k < 0 or self.values[k].kind == SCHEMA_VALUE_NONE

    def fit(mut self, id: Int, arrays: List[String], values: List[String]) raises -> FunctionOutputs:
        """The object's fit: function `id` called once with the arguments given that it takes (`arrays`, `values`).
        The arrays it does not take are set aside for the call and put back after it (moved, never copied)."""
        var rest = HeldFit()
        var sent = HeldFit()
        self._part(arrays, sent, rest)
        for k in range(len(self.keys)):  # small-loop(the arguments given)
            if _place(values, self.keys[k]) >= 0:
                sent.put(self.keys[k], self.values[k].copy())
        var got = function_call(id, sent.keys, sent.values, sent.array_keys, sent.arrays)
        var every = sent.array_keys.copy()
        var none = HeldFit()
        sent._part(every, self, none)
        every = rest.array_keys.copy()
        rest._part(every, self, none)
        self.notices = got.notices.copy()
        return got^

    def _part(mut self, names: List[String], mut chosen: HeldFit, mut others: HeldFit):
        """Moves the arrays of `names` into `chosen` and the rest into `others`, in order."""
        while len(self.arrays) > 0:  # small-loop(an object's arrays: at most a dozen)
            var key = self.array_keys.pop(0)
            var array = self.arrays.pop(0)
            if _place(names, key) >= 0:
                chosen.array_keys.append(key^)
                chosen.arrays.append(array^)
            else:
                others.array_keys.append(key^)
                others.arrays.append(array^)

    def hold(mut self, names: List[String]):
        """Leaves only the arguments the object's methods take."""
        var held = HeldFit()
        var others = HeldFit()
        self._part(names, held, others)
        swap(self.array_keys, held.array_keys)
        swap(self.arrays, held.arrays)
        for k in range(len(self.keys)):  # small-loop(the arguments given)
            if _place(names, self.keys[k]) >= 0:
                held.put(self.keys[k], self.values[k].copy())
        swap(self.keys, held.keys)
        swap(self.values, held.values)

    def keep(mut self, var got: FunctionOutputs, names: List[String], numbers: List[String],
             integers: List[String]) raises:
        """Holds the outputs `names` of an answer (moved, never copied), those of `numbers` as one integer each and those
        of `integers` as int64 arrays (an empty one too)."""
        for n in range(len(names)):  # small-loop(the outputs kept: at most three)
            ref name = names[n]
            var k = got.index(name)
            if k < 0 or not got.present[k]:
                raise mojo_api_error("no output named '" + name + "' in this call's outputs")
            if _place(numbers, name) >= 0:
                self.put(name, named_int(Int(got.exact[k][0]) if len(got.exact[k]) > 0 else Int(got.values[k][0])))
                continue
            var extents = got.shape(k)
            var made: FunctionArray
            if _place(integers, name) >= 0:
                var words = List[Int64]()
                swap(words, got.exact[k])
                made = FunctionArray.i64(words^, got.rows[k], got.cols[k])
            else:
                var elements = List[Float64]()
                swap(elements, got.values[k])
                made = FunctionArray.f64(elements^, got.rows[k], got.cols[k])
            if len(extents) > 2:
                made = made^.with_shape(extents)
            self.put_array(name, made^)

    def answered(self, var got: FunctionOutputs, names: List[String], numbers: List[String],
                 integers: List[String], drops: List[String]) raises -> HeldFit:
        """What the object a method answers holds: these values and the arrays `got` does not replace, but for those of
        `drops`, and `got`'s."""
        var made = HeldFit()
        for k in range(len(self.keys)):  # small-loop(an object's values: at most a dozen)
            if _place(drops, self.keys[k]) < 0:
                made.keys.append(self.keys[k].copy())
                made.values.append(self.values[k].copy())
        for k in range(len(self.array_keys)):  # small-loop(an object's arrays: at most a dozen)
            if _place(names, self.array_keys[k]) < 0 and _place(drops, self.array_keys[k]) < 0:
                made.array_keys.append(self.array_keys[k].copy())
                made.arrays.append(self.arrays[k].copy())
        made.keep(got^, names, numbers, integers)
        return made^

    def picked(self, names: List[String]) -> HeldFit:
        """Copies of the arguments under `names`: a method's own that the object it answers holds (set_yi's yi)."""
        var some = HeldFit()
        for k in range(len(self.keys)):  # small-loop(a method's values)
            if _place(names, self.keys[k]) >= 0:
                some.keys.append(self.keys[k].copy())
                some.values.append(self.values[k].copy())
        for k in range(len(self.array_keys)):  # small-loop(a method's arrays)
            if _place(names, self.array_keys[k]) >= 0:
                some.array_keys.append(self.array_keys[k].copy())
                some.arrays.append(self.arrays[k].copy())
        return some^

    def adopt(mut self, var given: HeldFit):
        """Holds the arguments of `given`, moved, in the place of those of their names."""
        while len(given.values) > 0:  # small-loop(a method's values)
            var name = given.keys.pop(0)
            self.put(name, given.values.pop(0))
        while len(given.arrays) > 0:  # small-loop(a method's arrays)
            var name = given.array_keys.pop(0)
            self.put_array(name, given.arrays.pop(0))

    def call_with(mut self, id: Int, takes: List[String], uses: List[String], var own: HeldFit) raises -> FunctionOutputs:
        """`call` of a function that does not take every held array, or takes one of the method's own under a held one's name
        (a spline's points x, not its data's): of the held ones only `uses` go. The others are set aside for the call and
        put back after it, whether it answers or raises (moved, never copied)."""
        var sent = HeldFit()
        var rest = HeldFit()
        self._part(uses, sent, rest)
        swap(self.array_keys, sent.array_keys)
        swap(self.arrays, sent.arrays)
        try:
            var got = self.call(id, takes, own^)
            self._put_back(rest)
            return got^
        except e:
            self._put_back(rest)
            raise e^

    def _put_back(mut self, mut rest: HeldFit):
        """The arrays of `rest` behind the held ones, moved."""
        while len(rest.arrays) > 0:  # small-loop(an object's arrays: at most a dozen)
            self.array_keys.append(rest.array_keys.pop(0))
            self.arrays.append(rest.arrays.pop(0))

    def call(mut self, id: Int, takes: List[String], var own: HeldFit) raises -> FunctionOutputs:
        """A method: function `id` called with the held arrays, the held values among `takes` and the method's `own`
        arguments; one of its own values that is also held stands for the held one."""
        var keys = List[String]()
        var values = List[SchemaValue]()
        for k in range(len(self.keys)):  # small-loop(an object's values: at most a dozen)
            if _place(takes, self.keys[k]) >= 0 and _place(own.keys, self.keys[k]) < 0:
                keys.append(self.keys[k].copy())
                values.append(self.values[k].copy())
        var own_keys = List[String]()
        var own_values = List[SchemaValue]()
        var own_array_keys = List[String]()
        var own_arrays = List[FunctionArray]()
        swap(own_keys, own.keys)
        swap(own_values, own.values)
        swap(own_array_keys, own.array_keys)
        swap(own_arrays, own.arrays)
        return frozen_call_own(id, own_array_keys^, own_arrays^, own_keys^, own_values^, keys, values, self.array_keys,
                               self.arrays)

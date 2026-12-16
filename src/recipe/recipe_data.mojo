# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECIPE'S DATA IN CORE (lane recipe-core, 2026-12-07; Andrew: "YES GO IN CORE"): the arrays a recipe's `data`
names, made or read by the core for core/recipe_run_entry.mojo `verify_recipe`, with the SAME BYTES the old runner
made (bindings/mojolearn/_verify_recipe.py `generate`, `load_data`, `data_sha256`, `file_sha256`).

  {"generator": <name>, "args": {...}}  the built-in generators regression, classification, blobs, categorical,
      sequence and ctc_frames over NumPy's own `default_rng(seed)` stream (randstreams/numpy_pcg64.mojo NumpyRng:
      standard_normal and integers, bit for bit), each step the old generator's NumPy expression in the same order:
      products then sums rounded separately (`pinned_mul_f64`, never fused, as NumPy's elementwise ufuncs), casts to
      float32 round-to-nearest (astype), argmax the first maximum, the median of an even count the mean of the two
      middle values, tanh the host libm's (NumPy's own float64 tanh may differ in its last bit on some hosts: such a
      difference moves a float32 target only when it straddles a float32 rounding boundary). seed / rows / test_rows are
      read first (Python's args.pop with 256 rows, seed 0, no test rows); the generator is drawn for rows + test_rows
      and split (X_test the rows that follow).
  {"file": <path>, "sha256": <hex>}     an .npz of X, y, X_test (core/archive_member_common.mojo `archive_members_of`,
      the core's one .npz reader), refused unless the file's SHA-256 is the recipe's.
The data's SHA-256 is Python's `data_sha256`: per array of X, y, X_test present, "<name>\\0<dtype>\\0<shape tuple>\\0"
then its C-order bytes.

Refusals are the old runner's words (Refused: the recipe is refused, never a verdict).

CARE: verification tooling, once per verify call: the stream is drawn once, every array built once, hashed once. Serial
by nature: one random stream is one recurrence (draw k+1 depends on draw k), as NumPy's is.
"""
# lane mathlint (2026-12-09): the owned binary64 tanh (core/tails64.mojo, cephes), not the machine's libm, so every
# column's host draws the same recipe data (recipe_run_entry `check_against` refuses two records of different data)
from core.tails64 import tanh64
from std.memory import unsafe_memcpy, bitcast
from checks.numerics import pinned_mul_f64
from randstreams.numpy_pcg64 import NumpyRng
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, member_dtype_bytes
from core.sha256 import Sha256
from core.member_schema_text import schema_parse_float
from core.archive_member_common import archive_members_of
from core.native_json_value import (
    JsonDoc, JSON_OBJECT, JSON_ARRAY, JSON_STRING, JSON_NUMBER, JSON_NULL, JSON_TRUE, JSON_FALSE, json_member,
    json_kind, json_count, json_item, json_string, json_number_int,
)

#: _verify_recipe.py DATA_ARRAYS
comptime RECIPE_DATA_ARRAYS = "X, y, X_test"
#: the dtype word of an array this module could not name (refused before it is used)
comptime _NO_DTYPE = -1
#: numpy bool (an .npz member of dtype |b1): kept as bytes, named "bool"
comptime RECIPE_DTYPE_BOOL = 100

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


struct RecipeArray(Copyable, Movable):
    """One array of a recipe's data: its name, MEMBER dtype word (or RECIPE_DTYPE_BOOL), shape and C-order bytes."""
    var name: String
    var dtype: Int
    var shape: List[Int]
    var bytes: List[UInt8]

    def __init__(out self, var name: String, dtype: Int, var shape: List[Int], var bytes: List[UInt8]):
        self.name = name^
        self.dtype = dtype
        self.shape = shape^
        self.bytes = bytes^

    def rows(self) -> Int:
        return self.shape[0] if len(self.shape) > 0 else 1

    def cols(self) -> Int:
        """The row's element count (1 for a vector or a scalar)."""
        var n = 1
        for k in range(1, len(self.shape)):  # small-loop(the array's axes)
            n *= self.shape[k]
        return n

    def address(self) -> Int:
        return Int(self.bytes.unsafe_ptr())


struct RecipeData(Movable):
    """The arrays a recipe's data names, in DATA_ARRAYS order (X first)."""
    var arrays: List[RecipeArray]

    def __init__(out self):
        self.arrays = List[RecipeArray]()

    def find(self, name: String) -> Int:
        for i in range(len(self.arrays)):  # small-loop(three arrays at most)
            if self.arrays[i].name == name:
                return i
        return -1


def recipe_dtype_name(dtype: Int) -> String:
    """numpy's str(dtype) of a data array."""
    if dtype == MEMBER_F32:
        return String("float32")
    if dtype == MEMBER_F64:
        return String("float64")
    if dtype == MEMBER_I32:
        return String("int32")
    if dtype == MEMBER_I64:
        return String("int64")
    if dtype == MEMBER_U8:
        return String("uint8")
    if dtype == RECIPE_DTYPE_BOOL:
        return String("bool")
    return String("unknown")


def recipe_shape_tuple(shape: List[Int]) -> String:
    """Python's str(tuple(shape))."""
    if len(shape) == 1:
        return "(" + String(shape[0]) + ",)"
    var text = String("(")
    for k in range(len(shape)):  # small-loop(the array's axes)
        text += (", " if k > 0 else "") + String(shape[k])
    return text + ")"


def recipe_data_sha256(data: RecipeData) -> String:
    """_verify_recipe.py `data_sha256`: SHA-256 over every array (name, dtype, shape, bytes) in DATA_ARRAYS order."""
    var m = Sha256()
    var order: List[String] = [String("X"), String("y"), String("X_test")]
    for name in order:  # small-loop(three arrays)
        var at = data.find(String(name))
        if at < 0:
            continue
        ref a = data.arrays[at]
        var head = a.name + "\x00" + recipe_dtype_name(a.dtype) + "\x00" + recipe_shape_tuple(a.shape) + "\x00"
        m.update_text(head)
        m.update(a.address(), len(a.bytes))
    return m.hexdigest()


# ---------------------------------------------------------------- typed array builders


def _f32_array(var name: String, values: List[Float64], rows: Int, cols: Int, rank: Int) -> RecipeArray:
    """`values` (row-major rows x cols float64) as float32 (astype: round to nearest)."""
    var bytes = List[UInt8](length=rows * cols * 4, fill=0)
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(rows * cols):  # serial by nature: one pass over a few thousand values, once per recipe
        dst[i] = Float32(values[i])
    var shape = List[Int]()
    shape.append(rows)
    if rank >= 2:
        shape.append(cols)
    return RecipeArray(name^, MEMBER_F32, shape^, bytes^)


def _i64_array(var name: String, values: List[Int], rows: Int, cols: Int, rank: Int) -> RecipeArray:
    var bytes = List[UInt8](length=rows * cols * 8, fill=0)
    var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(rows * cols):  # one pass, once per recipe
        dst[i] = Int64(values[i])
    var shape = List[Int]()
    shape.append(rows)
    if rank >= 2:
        shape.append(cols)
    return RecipeArray(name^, MEMBER_I64, shape^, bytes^)


def _f32_of(a: RecipeArray, i: Int) -> Float64:
    """Element i of a float32 array, as float64 (astype(np.float64))."""
    return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a.address())[i])


# ---------------------------------------------------------------- the generators


struct _Args(Movable):
    """A generator's keyword arguments as the recipe gives them, each read once; what is left is refused as Python's
    TypeError of an unexpected keyword."""
    var names: List[String]
    var nodes: List[Int]
    var used: List[Bool]

    def __init__(out self, doc: JsonDoc, args: Int) raises:
        self.names = List[String]()
        self.nodes = List[Int]()
        self.used = List[Bool]()
        if args < 0 or json_kind(doc, args) == JSON_NULL:
            return
        if json_kind(doc, args) != JSON_OBJECT:
            raise Error("ValueError: Refused: the recipe's data.args is an object of the generator's arguments")
        for i in range(len(doc.names[args])):  # small-loop(the generator's arguments)
            self.names.append(doc.names[args][i].copy())
            self.nodes.append(doc.kids[args][i])
            self.used.append(False)

    def take(mut self, name: String) -> Int:
        for i in range(len(self.names)):  # small-loop(the generator's arguments)
            if self.names[i] == name and not self.used[i]:
                self.used[i] = True
                return self.nodes[i]
        return -1

    def leftover(self) -> String:
        for i in range(len(self.names)):  # small-loop(the generator's arguments)
            if not self.used[i]:
                return self.names[i].copy()
        return String("")


def _int_arg(doc: JsonDoc, node: Int, default: Int, what: String) raises -> Int:
    """Python's int(value) of a number (a float truncates); a text or a container is refused in words."""
    if node < 0:
        return default
    var kind = json_kind(doc, node)
    if kind == JSON_TRUE:
        return 1
    if kind == JSON_FALSE:
        return 0
    if kind != JSON_NUMBER:
        raise Error("ValueError: Refused: the generator's " + what + " is a number")
    return json_number_int(doc, node)


def _float_arg(doc: JsonDoc, node: Int, default: Float64, what: String) raises -> Float64:
    if node < 0:
        return default
    var kind = json_kind(doc, node)
    if kind == JSON_TRUE:
        return 1.0
    if kind == JSON_FALSE:
        return 0.0
    if kind != JSON_NUMBER:
        raise Error("ValueError: Refused: the generator's " + what + " is a number")
    var parsed = schema_parse_float(doc.text[node])
    if not parsed.ok:
        raise Error("ValueError: Refused: the generator's " + what + " is a number")
    return parsed.number


def _normals(mut rng: NumpyRng, n: Int) -> List[Float64]:
    var out = List[Float64](capacity=max(n, 0))
    rng.fill_standard_normal(out, n)
    return out^


def _linear_target(x: List[Float64], rows: Int, features: Int, mut rng: NumpyRng, outputs: Int) -> List[Float64]:
    """`_linear_target`: w = standard_normal((features, outputs)); acc = acc + X[:, j] * w[j], j in order, from zeros
    (each product rounded, then each sum: no fusion). `x` row-major float64 (the float32 X widened, or float64)."""
    var w = _normals(rng, features * outputs)
    var acc = List[Float64](length=rows * outputs, fill=0.0)
    for j in range(features):  # serial by nature: the old generator's column order (no BLAS order)
        for i in range(rows):  # one pass over the rows
            for o in range(outputs):  # small-loop(the outputs)
                acc[i * outputs + o] = acc[i * outputs + o] + pinned_mul_f64(x[i * features + j], w[j * outputs + o])
    return acc^


def _widen(values: List[Float64]) -> List[Float64]:
    """float64 -> float32 -> float64 of every value (X.astype(np.float32), read back as float64)."""
    var out = List[Float64](capacity=len(values))
    for i in range(len(values)):  # one pass
        out.append(Float64(Float32(values[i])))
    return out^


def _split(var x: RecipeArray, var y: RecipeArray, rows: Int, test_rows: Int, mut data: RecipeData):
    """X[:rows], y[:rows] and, with test_rows, X_test = X[rows:] (C-contiguous copies)."""
    var xw = len(x.bytes) // max(x.rows(), 1)
    var yw = len(y.bytes) // max(y.rows(), 1)
    var x_train = List[UInt8](length=rows * xw, fill=0)
    var y_train = List[UInt8](length=rows * yw, fill=0)
    if rows * xw > 0:
        unsafe_memcpy(dest=x_train.unsafe_ptr(), src=x.bytes.unsafe_ptr(), count=rows * xw)
    if rows * yw > 0:
        unsafe_memcpy(dest=y_train.unsafe_ptr(), src=y.bytes.unsafe_ptr(), count=rows * yw)
    var xs = x.shape.copy()
    xs[0] = rows
    var ys = y.shape.copy()
    ys[0] = rows
    data.arrays.append(RecipeArray(String("X"), x.dtype, xs^, x_train^))
    data.arrays.append(RecipeArray(String("y"), y.dtype, ys^, y_train^))
    if test_rows > 0:
        var x_test = List[UInt8](length=test_rows * xw, fill=0)
        unsafe_memcpy(dest=x_test.unsafe_ptr(), src=_U8P(unsafe_from_address=x.address() + rows * xw),
                      count=test_rows * xw)
        var ts = x.shape.copy()
        ts[0] = test_rows
        data.arrays.append(RecipeArray(String("X_test"), x.dtype, ts^, x_test^))


def _gen_regression(mut rng: NumpyRng, n: Int, features: Int, noise: Float64) -> Tuple[RecipeArray, RecipeArray]:
    var xs = _widen(_normals(rng, n * features))
    var lt = _linear_target(xs, n, features, rng, 1)
    var z = _normals(rng, n)
    var y = List[Float64](capacity=n)
    for i in range(n):  # one pass
        y.append(lt[i] + pinned_mul_f64(noise, z[i]))
    return (_f32_array(String("X"), xs, n, features, 2), _f32_array(String("y"), y, n, 1, 1))


def _argmax_rows(values: List[Float64], rows: Int, cols: Int) -> List[Int]:
    """np.argmax(axis=1): the first maximum of each row."""
    var out = List[Int](capacity=rows)
    for i in range(rows):  # one pass over the rows
        var best = 0
        for c in range(1, cols):  # small-loop(the classes)
            if values[i * cols + c] > values[i * cols + best]:
                best = c
        out.append(best)
    return out^


def _gen_classification(mut rng: NumpyRng, n: Int, features: Int, classes: Int) -> Tuple[RecipeArray, RecipeArray]:
    var xs = _widen(_normals(rng, n * features))
    var lt = _linear_target(xs, n, features, rng, classes)
    var y = _argmax_rows(lt, n, classes)
    return (_f32_array(String("X"), xs, n, features, 2), _i64_array(String("y"), y, n, 1, 1))


def _gen_blobs(mut rng: NumpyRng, n: Int, features: Int, centers: Int, spread: Float64) raises -> Tuple[
        RecipeArray, RecipeArray]:
    var middle = _normals(rng, centers * features)
    for i in range(len(middle)):  # small-loop(the centers' coordinates)
        middle[i] = pinned_mul_f64(4.0, middle[i])
    var label = List[Int](capacity=n)
    for _ in range(n):  # serial by nature: one stream
        label.append(rng.integers(0, centers))
    var z = _normals(rng, n * features)
    var x = List[Float64](capacity=n * features)
    for i in range(n):  # one pass over the rows
        for j in range(features):  # small-loop(the features)
            x.append(middle[label[i] * features + j] + pinned_mul_f64(spread, z[i * features + j]))
    return (_f32_array(String("X"), x, n, features, 2), _i64_array(String("y"), label, n, 1, 1))


def _sorted(values: List[Float64]) -> List[Float64]:
    """An ascending copy (heap sort; NaN is not expected: the target is finite)."""
    var a = values.copy()
    var n = len(a)
    var start = n // 2 - 1
    while start >= 0:  # heapify
        _sift(a, start, n)
        start -= 1
    var end = n - 1
    while end > 0:  # the heap's maxima to the end
        var held = a[0]
        a[0] = a[end]
        a[end] = held
        _sift(a, 0, end)
        end -= 1
    return a^


def _sift(mut a: List[Float64], first: Int, n: Int):
    var root = first
    while 2 * root + 1 < n:  # down the heap
        var child = 2 * root + 1
        if child + 1 < n and a[child] < a[child + 1]:
            child += 1
        if a[root] < a[child]:
            var held = a[root]
            a[root] = a[child]
            a[child] = held
            root = child
        else:
            return


def _median(values: List[Float64]) -> Float64:
    """np.median: the middle value, or the mean of the two middle values ((a + b) / 2)."""
    var s = _sorted(values)
    var n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _gen_categorical(mut rng: NumpyRng, n: Int, numeric: Int, categorical: Int, levels: Int, task: String) raises -> Tuple[
        RecipeArray, RecipeArray]:
    var codes = List[Int](capacity=n * categorical)
    for _ in range(n * categorical):  # serial by nature: one stream, row-major
        codes.append(rng.integers(0, levels))
    var numbers = _normals(rng, n * numeric)
    var effect = _normals(rng, categorical * levels)
    var target = _linear_target(numbers, n, numeric, rng, 1)
    for j in range(categorical):  # small-loop(the coded columns, in order)
        for i in range(n):  # one pass over the rows
            target[i] = target[i] + effect[j * levels + codes[i * categorical + j]]
    var width = categorical + numeric
    var x = List[Float64](capacity=n * width)
    for i in range(n):  # one pass over the rows
        for j in range(categorical):  # small-loop(the coded columns)
            x.append(Float64(codes[i * categorical + j]))
        for j in range(numeric):  # small-loop(the numeric columns)
            x.append(numbers[i * numeric + j])
    var xa = _f32_array(String("X"), x, n, width, 2)
    if task == "classification":
        var middle = _median(target)
        var y = List[Int](capacity=n)
        for i in range(n):  # one pass
            y.append(1 if target[i] > middle else 0)
        return (xa^, _i64_array(String("y"), y, n, 1, 1))
    if task != "regression":
        raise Error("ValueError: Refused: the categorical generator's task is 'regression' or 'classification', not '"
            + task + "'")
    return (xa^, _f32_array(String("y"), target, n, 1, 1))


def _gen_sequence(mut rng: NumpyRng, n: Int, shape: List[Int]) -> Tuple[RecipeArray, RecipeArray]:
    var width = 1
    for k in range(len(shape)):  # small-loop(the sample's axes)
        width *= shape[k]
    var xs = _widen(_normals(rng, n * width))
    var y = List[Float64](capacity=n)
    for i in range(n):  # one pass
        var first = xs[i * width]
        var last = xs[i * width + width - 1]
        var mid = xs[i * width + width // 2]
        y.append((pinned_mul_f64(0.5, first) - last) + pinned_mul_f64(0.25, tanh64(mid)))
    return (_f32_array(String("X"), xs, n, width, 2), _f32_array(String("y"), y, n, 1, 2))


def _gen_ctc_frames(mut rng: NumpyRng, n: Int, steps: Int, symbols: Int, max_labels: Int) raises -> Tuple[
        RecipeArray, RecipeArray]:
    var width = steps * (symbols + 1)
    var x = _normals(rng, n * width)
    for i in range(len(x)):  # one pass
        x[i] = pinned_mul_f64(0.1, x[i])
    var y = List[Int](length=n * max_labels, fill=1)
    # one frame list for every sample, cleared per sample (audit-move-b: was a new list per sample)
    var frames = List[Int](capacity=1 + 3 * max(max_labels, 0))
    for i in range(n):  # serial by nature: the labels are drawn sample after sample from one stream
        var count = 1 + i % max_labels
        frames.clear()
        frames.append(0)
        for k in range(count):  # small-loop(the sample's labels)
            var label = rng.integers(1, symbols + 1)
            y[i * max_labels + k] = label
            frames.append(label)
            frames.append(label)
            frames.append(0)
        for t in range(steps):  # small-loop(the sample's steps)
            var at = frames[t] if t < len(frames) else 0
            var k = i * width + t * (symbols + 1) + at
            x[k] = x[k] + 1.0
    return (_f32_array(String("X"), x, n, width, 2), _i64_array(String("y"), y, n, max_labels, 2))


def recipe_generate(doc: JsonDoc, spec: Int) raises -> RecipeData:
    """_verify_recipe.py `generate(name, args)`: the arrays of a built-in generator (module note)."""
    var name = json_string(doc, json_member(doc, spec, "generator"))
    var names: List[String] = [String("blobs"), String("categorical"), String("classification"), String("ctc_frames"),
                               String("regression"), String("sequence")]
    var known = False
    for k in range(len(names)):  # small-loop(six generators)
        known = known or names[k] == name
    if not known:
        raise Error("ValueError: Refused: no built-in generator '" + name + "'; the generators are blobs, categorical, "
            + "classification, ctc_frames, regression, sequence")
    var args = _Args(doc, json_member(doc, spec, "args"))
    var seed = _int_arg(doc, args.take("seed"), 0, "seed")
    var rows = _int_arg(doc, args.take("rows"), 256, "rows")
    var test_rows = _int_arg(doc, args.take("test_rows"), 0, "test_rows")
    if seed < 0:
        raise Error("ValueError: Refused: the " + name + " generator's seed must be non-negative")
    if rows < 0 or test_rows < 0:
        raise Error("ValueError: Refused: the " + name + " generator's rows and test_rows are non-negative")
    var n = rows + test_rows
    var rng = NumpyRng(UInt64(seed))
    var made = _dispatch(name, doc, args, rng, n)
    var data = RecipeData()
    _split(made[0].copy(), made[1].copy(), rows, test_rows, data)
    return data^


def _dispatch(name: String, doc: JsonDoc, mut args: _Args, mut rng: NumpyRng, n: Int) raises -> Tuple[
        RecipeArray, RecipeArray]:
    """The generator `name` over n rows, its own arguments read with the old generator's defaults."""
    if name == "regression":
        var features = _int_arg(doc, args.take("features"), 8, "features")
        var noise = _float_arg(doc, args.take("noise"), 0.1, "noise")
        _refuse_leftover(name, args)
        return _gen_regression(rng, n, features, noise)
    if name == "classification":
        var features = _int_arg(doc, args.take("features"), 8, "features")
        var classes = _int_arg(doc, args.take("classes"), 2, "classes")
        _refuse_leftover(name, args)
        return _gen_classification(rng, n, features, classes)
    if name == "blobs":
        var features = _int_arg(doc, args.take("features"), 4, "features")
        var centers = _int_arg(doc, args.take("centers"), 3, "centers")
        var spread = _float_arg(doc, args.take("spread"), 0.5, "spread")
        _refuse_leftover(name, args)
        return _gen_blobs(rng, n, features, centers, spread)
    if name == "categorical":
        var numeric = _int_arg(doc, args.take("numeric"), 4, "numeric")
        var categorical = _int_arg(doc, args.take("categorical"), 2, "categorical")
        var levels = _int_arg(doc, args.take("levels"), 4, "levels")
        var task_node = args.take("task")
        var task = String("regression") if task_node < 0 else json_string(doc, task_node)
        _refuse_leftover(name, args)
        return _gen_categorical(rng, n, numeric, categorical, levels, task)
    if name == "sequence":
        var shape_node = args.take("shape")
        var shape: List[Int] = [8, 4]
        if shape_node >= 0:
            if json_kind(doc, shape_node) != JSON_ARRAY:
                raise Error("ValueError: Refused: the sequence generator's shape is a list of integers")
            shape = List[Int]()
            for k in range(json_count(doc, shape_node)):  # small-loop(the sample's axes)
                shape.append(_int_arg(doc, json_item(doc, shape_node, k), 0, "shape"))
        _refuse_leftover(name, args)
        return _gen_sequence(rng, n, shape)
    var steps = _int_arg(doc, args.take("steps"), 8, "steps")
    var symbols = _int_arg(doc, args.take("symbols"), 3, "symbols")
    var max_labels = _int_arg(doc, args.take("max_labels"), 2, "max_labels")
    _refuse_leftover(name, args)
    return _gen_ctc_frames(rng, n, steps, symbols, max_labels)


def _refuse_leftover(name: String, args: _Args) raises:
    var extra = args.leftover()
    if extra.byte_length() > 0:
        raise Error("ValueError: Refused: the " + name + " generator does not take these arguments: _gen_" + name
            + "() got an unexpected keyword argument '" + extra + "'")


# ---------------------------------------------------------------- the data file


def recipe_read_file(path: String) raises -> List[UInt8]:
    """The file's bytes (the core's binary read idiom), once per verify."""
    var raw = List[UInt8]()
    with open(path, "r") as fh:
        var body = fh.read_bytes()
        raw.resize(len(body), UInt8(0))
        for i in range(len(body)):  # one pass: the file read on the host, once per verify
            raw[i] = body[i]
    return raw^


def recipe_file_sha256(bytes: List[UInt8]) -> String:
    var m = Sha256()
    m.update(Int(bytes.unsafe_ptr()), len(bytes))
    return m.hexdigest()


def _npz_dtype(descr: String) -> Int:
    if descr == "<f4":
        return MEMBER_F32
    if descr == "<f8":
        return MEMBER_F64
    if descr == "<i4":
        return MEMBER_I32
    if descr == "<i8":
        return MEMBER_I64
    if descr == "|u1":
        return MEMBER_U8
    if descr == "|b1":
        return RECIPE_DTYPE_BOOL
    return _NO_DTYPE


def recipe_load_file(path: String, want_sha: String) raises -> RecipeData:
    """_verify_recipe.py `load_data` of a file: refused unless it exists and its SHA-256 is the recipe's, then X, y,
    X_test as np.load gives them (C-order bytes; a Fortran-order matrix is transposed into C order, as tobytes()
    reads it)."""
    var bytes: List[UInt8]
    try:
        bytes = recipe_read_file(path)
    except:
        raise Error("ValueError: Refused: the recipe's data file " + path + " does not exist")
    var have = recipe_file_sha256(bytes)
    if want_sha.lower() != have:
        raise Error("ValueError: Refused: the data file " + path + " has SHA-256 " + have + ", not the recipe's "
            + (want_sha if want_sha.byte_length() > 0 else String("(none given)"))
            + ": these are other data, so nothing is compared")
    var members = archive_members_of(Int(bytes.unsafe_ptr()), len(bytes))
    var data = RecipeData()
    var order: List[String] = [String("X"), String("y"), String("X_test")]
    for name in order:  # small-loop(three arrays)
        var found = -1
        for i in range(len(members)):  # small-loop(the file's members)
            if members[i].name == String(name):
                found = i
        if found < 0:
            continue
        ref layout = members[found].layout
        var dtype = _npz_dtype(layout.dtype)
        if dtype == _NO_DTYPE:
            raise Error("ValueError: Refused: the data file " + path + "'s array " + String(name) + " has dtype "
                + layout.dtype + ", which a recipe's data cannot hold (float32, float64, int32, int64, uint8, bool)")
        var width = 1 if dtype == RECIPE_DTYPE_BOOL else member_dtype_bytes(dtype)
        var count = 1
        for k in range(len(layout.shape)):  # small-loop(the array's axes)
            count *= layout.shape[k]
        var out = List[UInt8](length=count * width, fill=0)
        if count > 0:
            if layout.fortran and len(layout.shape) == 2:
                var r = layout.shape[0]
                var c = layout.shape[1]
                var src = _U8P(unsafe_from_address=layout.payload.address)
                for i in range(r):  # one pass: Fortran order to C order
                    for j in range(c):  # one pass over the columns
                        for b in range(width):  # small-loop(one element's bytes)
                            out[(i * c + j) * width + b] = src[(j * r + i) * width + b]
            elif layout.fortran and len(layout.shape) > 2:
                raise Error("ValueError: Refused: the data file " + path + "'s array " + String(name) + " is a "
                    + "Fortran-order array of rank " + String(len(layout.shape)) + "; save it in C order")
            else:
                unsafe_memcpy(dest=out.unsafe_ptr(), src=_U8P(unsafe_from_address=layout.payload.address),
                              count=count * width)
        data.arrays.append(RecipeArray(String(name), dtype, layout.shape.copy(), out^))
    _ = len(bytes)  # the members' payloads are views of these bytes: alive past the copies
    if data.find(String("X")) < 0:
        raise Error("ValueError: Refused: the data file " + path + " holds no array X")
    return data^

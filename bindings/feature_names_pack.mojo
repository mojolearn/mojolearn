# SPDX-License-Identifier: Apache-2.0
"""PACK of `get_feature_names_out(input_features=None)` for the transformers
(lane set-output-names-1, 2026-11-28): the output column names, built here.

One entry, registered in the shared host owner (`_mojolearn_tokenizer_host`):
`feature_names_out_native_call(model, rule, input_features, context)` is the
whole body of every `get_feature_names_out` made by
`python/mojolearn/_feature_names.py` `names_rule`. The class's names RULE is
the tuple `(kind, attribute, axis)` fixed when the class body is evaluated;
`context` is the classical owner's context (`_classical_owner._CLASSICAL`),
for the array admission and the NotFittedError class.

The kinds, with scikit-learn's names for each:

- ONE_TO_ONE: the input names (`feature_names_in_` when fit stored it, else
  `x0`, `x1`, ...), scikit-learn's `OneToOneFeatureMixin`.
- PREFIXED: `<class name lowercased><i>` for i in range(n), scikit-learn's
  `ClassNamePrefixFeaturesOutMixin`. n is the fitted `attribute`: its value
  when it is an int, else its shape[axis]; axis -2: n is 1 and `attribute`
  only marks the fit (IsotonicRegression).
- MASKED: the input names the fitted boolean mask `attribute` keeps
  (scikit-learn's `SelectorMixin`: `input_features[get_support()]`).
- ONEHOT: OneHotEncoder's `<feature>_<category>` per column, the infrequent
  categories as `infrequent_sklearn` after the frequent ones, the dropped
  category left out.
- POLYNOMIAL: PolynomialFeatures' power strings (`1`, `x0`, `x0^2`, `x0 x1`).
- SPLINE: SplineTransformer's `<feature>_sp_<j>`.
- KBINS: KBinsDiscretizer: the input names for `encode='ordinal'`, else the
  one-hot names `<feature>_<j>.0` of its internal encoder.
- KEEP_INDICATOR: SimpleImputer and IterativeImputer: the kept input names,
  then `missingindicator_<feature>` for each indicator column.
- TARGET: TargetEncoder: the input names, or `<feature>_<class>` per class for
  a multiclass target.
- VOTING: VotingClassifier / VotingRegressor: `<class name>_<estimator name>`,
  or `<class name>_<estimator name><i>` per class for a soft vote (axis 1 for
  the classifier).
- STACKING: StackingClassifier / StackingRegressor: `<class name>_<estimator
  name>` (or one per output column), then the input names with `passthrough`.
- TREES_EMBEDDING: RandomTreesEmbedding's `randomtreesembedding_<tree>_<leaf>`.

`input_features` is checked as scikit-learn's `_check_feature_names_in` does:
it must equal `feature_names_in_` when fit stored it, and have
`n_features_in_` entries (ValueError otherwise). An estimator that is not
fitted raises NotFittedError. The result is a NumPy array of str objects when
NumPy is loaded (scikit-learn's type), a list of str otherwise.

Nothing here runs on any existing call: only `get_feature_names_out` (and a
`set_output` table, which calls it) enters this file. Every loop is over
finished feature-name metadata (columns, categories, output names), never over
rows or values of the data. The builtins module is resolved once per call
(`feature_names_out`) and passed down.

Module state: none.
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from std.memory import bitcast
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_fields
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_attributes_door import classical_connect_numpy, _type_mro
from bindings.classical_arrays_door import classical_address, classical_dtype_str
from bindings.admitted_input_unpack import admit_c_view
from bindings.classical_exceptions_door import classical_not_fitted_class
from bindings.causal_exception_unpack import causal_set_exception
from bindings.optimizer_public_words_unpack import optimizer_python_error
from providers.python.array_metadata_pyapi_door import array_shape_once
from core.native_archive_scalar_text import archive_float_text
from core.sequence_array_format import sequence_float_text


# The kinds of a names rule; python/mojolearn/_feature_names.py holds the same numbers.
comptime NAMES_ONE_TO_ONE = 0
comptime NAMES_PREFIXED = 1
comptime NAMES_MASKED = 2
comptime NAMES_ONEHOT = 3
comptime NAMES_POLYNOMIAL = 4
comptime NAMES_SPLINE = 5
comptime NAMES_KBINS = 6
comptime NAMES_KEEP_INDICATOR = 7
comptime NAMES_TARGET = 8
comptime NAMES_VOTING = 9
comptime NAMES_STACKING = 10
comptime NAMES_TREES_EMBEDDING = 11

# PREFIXED axis: the count is 1 and the attribute only marks the fit.
comptime NAMES_AXIS_ONE = -2

# NumPy's scalar notation (no legacy print mode) for archive_float_text / sequence_float_text.
comptime _PRINT_MODE = 2147483647


# ---------------------------------------------------------------- fitted state


def _class_name(model: PythonObject, b: PythonObject) raises -> String:
    var name = py_call(b.type.__dict__["__name__"].__get__, py_type(model))
    return String(name)


def _not_fitted(model: PythonObject, b: PythonObject) raises:
    raise Error("NotFittedError: This " + _class_name(model, b) + " instance is not fitted yet. Call 'fit' with "
                + "appropriate arguments before using this estimator.")


def _fitted(model: PythonObject, fields: PythonObject, name: String, b: PythonObject) raises -> PythonObject:
    """The fitted field `name` of the instance dictionary; NotFittedError when
    fit has not stored it (scikit-learn's `check_is_fitted(self, name)`)."""
    var key = PythonObject(name)
    var value = py_get(fields, key)
    if value is None and not py_contains(fields, key):
        _not_fitted(model, b)
    return value


def _is_str(value: PythonObject, b: PythonObject) raises -> Bool:
    var mro = _type_mro(py_type(value))
    for i in range(len(mro)):  # driver-loop: over native class ancestry metadata
        if mro[i] is b.str:
            return True
    return False


def _int_value(value: PythonObject, name: String, b: PythonObject) raises -> Int:
    """An exact int field (bool refused, as it is not a count)."""
    if py_type(value) is not b.int:
        raise Error("TypeError: " + name + " must be the int fit stored")
    return Int(py=value)


def _truth(value: PythonObject, name: String, b: PythonObject) raises -> Bool:
    """An exact bool parameter or field."""
    if py_type(value) is not b.bool:
        raise Error("TypeError: " + name + " must be True or False")
    return Bool(py=value)


def _text(value: PythonObject, name: String, b: PythonObject) raises -> String:
    if not _is_str(value, b):
        raise Error("TypeError: " + name + " must be a str")
    return String(py=value)


def _count(view: PythonObject, context: PythonObject) raises -> Int:
    var shape = array_shape_once(view, context)
    var count = 1
    for i in range(len(shape)):  # driver-loop: over the array's rank (metadata)
        count *= shape[i]
    return count


def _int_items(value: PythonObject, name: String, b: PythonObject, context: PythonObject) raises -> List[Int]:
    """The integer (or boolean) items of a fitted list, tuple or array, in C
    order: exact ints and bools of a list or tuple, or the words of an
    integer or boolean array read in place."""
    var out = List[Int]()
    var cls = py_type(value)
    if cls is b.list or cls is b.tuple:
        for i in range(len(value)):  # driver-loop: over finished feature metadata (one item per column)
            var item = value[i]
            if py_type(item) is b.bool:
                out.append(Int(1) if Bool(py=item) else Int(0))
            elif py_type(item) is b.int:
                out.append(Int(py=item))
            else:
                raise Error("TypeError: " + name + " must hold ints or bools, as fit stores it")
        return out^
    var view = admit_c_view(value, name, context)
    var count = _count(view, context)
    var dtype = classical_dtype_str(view, context)
    var address = Int(py=classical_address(view))
    if dtype == "<i8" or dtype == "<u8":
        var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # driver-loop: over finished feature metadata (one word per column or term)
            out.append(Int(words[i]))
    elif dtype == "<i4":
        var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # driver-loop: over finished feature metadata (one word per column or term)
            out.append(Int(words[i]))
    elif dtype == "<u4":
        var words = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # driver-loop: over finished feature metadata (one word per column or term)
            out.append(Int(words[i]))
    elif dtype == "|b1" or dtype == "|u1":
        var words = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # driver-loop: over finished feature metadata (one word per column or term)
            out.append(Int(words[i]))
    elif dtype == "|i1":
        var words = MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # driver-loop: over finished feature metadata (one word per column or term)
            out.append(Int(words[i]))
    else:
        raise Error("TypeError: " + name + " must be an integer or boolean array, as fit stores it; got " + dtype)
    _ = view  # the words above were read through its address
    return out^


def _f32_bits(value: PythonObject, name: String, context: PythonObject) raises -> List[UInt32]:
    """The float32 words of a fitted category array (as fit stores them)."""
    var view = admit_c_view(value, name, context)
    var count = _count(view, context)
    var dtype = classical_dtype_str(view, context)
    if dtype != "<f4":
        raise Error("TypeError: " + name + " must hold float32 arrays, as fit stores them; got " + dtype)
    var words = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(view)))
    var out = List[UInt32](capacity=count)
    for i in range(count):  # driver-loop: over one column's fitted categories (metadata)
        out.append(words[i])
    _ = view  # the words above were read through its address
    return out^


def _label_texts(value: PythonObject, name: String, b: PythonObject, context: PythonObject) raises -> List[String]:
    """`str(label)` of each fitted class label, as scikit-learn spells it in a
    name: a str as it is, an int in decimal, a float in NumPy's scalar notation
    (float32 labels in float32's). Labels of any other type are refused; no
    label's own `__str__` is called."""
    var out = List[String]()
    var cls = py_type(value)
    var items = value
    if cls is not b.list and cls is not b.tuple:
        var ndarray = py_get(context, PythonObject("ndarray"))
        if ndarray is not None and cls is ndarray:
            if classical_dtype_str(value, context) == "<f4":
                var bits = _f32_bits(value, name, context)
                for i in range(len(bits)):  # driver-loop: over the fitted classes (metadata)
                    out.append(sequence_float_text(bits[i], _PRINT_MODE))
                return out^
            # Other dtypes as Python values (NumPy's native `tolist` slot): float64 as Python floats.
            items = py_call(cls.__dict__["tolist"], value)
        else:
            var view = admit_c_view(value, name, context)
            var dtype = classical_dtype_str(view, context)
            if dtype == "<f4":
                var bits = _f32_bits(view, name, context)
                for i in range(len(bits)):  # driver-loop: over the fitted classes (metadata)
                    out.append(sequence_float_text(bits[i], _PRINT_MODE))
                return out^
            if dtype == "<f8":
                var count = _count(view, context)
                var words = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(view)))
                for i in range(count):  # driver-loop: over the fitted classes (metadata)
                    out.append(archive_float_text(words[i], 8, _PRINT_MODE))
                _ = view  # the words above were read through its address
                return out^
            var codes = _int_items(view, name, b, context)
            for i in range(len(codes)):  # driver-loop: over the fitted classes (metadata)
                out.append(String(codes[i]))
            return out^
    if py_type(items) is not b.list and py_type(items) is not b.tuple:
        raise Error("TypeError: " + name + " must be a list, a tuple or an array of labels")
    for i in range(len(items)):  # driver-loop: over the fitted classes (metadata)
        var item = items[i]
        var kind = py_type(item)
        if kind is b.bool:
            out.append(String("True") if Bool(py=item) else String("False"))
        elif kind is b.int:
            out.append(String(Int(py=item)))
        elif kind is b.float:
            out.append(archive_float_text(bitcast[DType.uint64](Float64(py=item)), 8, _PRINT_MODE))
        elif _is_str(item, b):
            out.append(String(py=item))
        else:
            raise Error("TypeError: " + name + " labels must be str, int or float to be named")
    return out^


# ---------------------------------------------------------------- input names


def _admit_names(source: PythonObject, what: String, b: PythonObject, context: PythonObject,
                 mut all_str: Bool) raises -> List[String]:
    """A one-dimensional list, tuple or NumPy array of names (its native
    `tolist` slot), holding str values (read from their unicode storage) or
    exact ints (formatted as `str(int)` formats them). `all_str` is set to
    whether every entry was a str."""
    var cls = py_type(source)
    var items = source
    var ndarray = py_get(context, PythonObject("ndarray"))
    if ndarray is not None and cls is ndarray:
        items = py_call(cls.__dict__["tolist"], source)
    elif cls is not b.list and cls is not b.tuple:
        raise Error("TypeError: " + what + " must be None, a list, a tuple or a NumPy array of str")
    if py_type(items) is not b.list and py_type(items) is not b.tuple:
        raise Error("TypeError: " + what + " must be a one-dimensional sequence of str")
    var names = List[String](capacity=len(items))
    all_str = True
    for i in range(len(items)):  # driver-loop: finished public feature-name metadata over the given names
        var item = items[i]
        if py_type(item) is b.int:
            names.append(String(Int(py=item)))
            all_str = False
        elif _is_str(item, b):
            names.append(String(py=item))
        else:
            raise Error("TypeError: " + what + " entries must be str")
    return names^


def _input_names(fields: PythonObject, source: PythonObject, generate: Bool, b: PythonObject,
                 context: PythonObject) raises -> List[String]:
    """scikit-learn's `_check_feature_names_in(self, input_features,
    generate_names=generate)`: the given names (checked against
    `feature_names_in_` and `n_features_in_`), else `feature_names_in_`, else
    `x0..x{n-1}` (or nothing, when `generate` is False)."""
    var fitted = py_get(fields, PythonObject("feature_names_in_"))
    var width = py_get(fields, PythonObject("n_features_in_"))
    var all_str = True
    var known_str = True
    if source is not None:
        var given = _admit_names(source, "input_features", b, context, all_str)
        if fitted is not None:
            var known = _admit_names(fitted, "feature_names_in_", b, context, known_str)
            var equal = all_str and len(known) == len(given)
            if equal:
                for i in range(len(given)):  # driver-loop: finished public feature-name metadata
                    if known[i] != given[i]:
                        equal = False
                        break
            if not equal:
                raise Error("ValueError: input_features is not equal to feature_names_in_")
        if width is not None:
            var d = _int_value(width, "n_features_in_", b)
            if len(given) != d:
                raise Error("ValueError: input_features should have length equal to number of features ("
                            + String(d) + "), got " + String(len(given)))
        return given^
    if fitted is not None:
        var known = _admit_names(fitted, "feature_names_in_", b, context, known_str)
        return known^
    var names = List[String]()
    if not generate:
        return names^
    if width is None:
        raise Error("ValueError: Unable to generate feature names without n_features_in_")
    var d = _int_value(width, "n_features_in_", b)
    for i in range(d):  # driver-loop: finished public feature-name metadata over the d columns
        names.append("x" + String(i))
    return names^


# ---------------------------------------------------------------- the rules


def _prefixed(model: PythonObject, fields: PythonObject, source: PythonObject, attribute: String, axis: Int,
              b: PythonObject, context: PythonObject) raises -> List[String]:
    var held = _fitted(model, fields, attribute, b)
    var count = 1
    if axis != NAMES_AXIS_ONE:
        if py_type(held) is b.int:
            count = Int(py=held)
        else:
            var view = admit_c_view(held, attribute, context)
            var shape = array_shape_once(view, context)
            if axis < 0 or axis >= len(shape):
                raise Error("IndexError: tuple index out of range")
            count = shape[axis]
    _ = _input_names(fields, source, False, b, context)
    var base = _class_name(model, b).lower()
    var out = List[String](capacity=max(count, 0))
    for i in range(max(count, 0)):  # driver-loop: finished public feature-name metadata over the outputs
        out.append(base + String(i))
    return out^


def _masked(model: PythonObject, fields: PythonObject, source: PythonObject, attribute: String,
            b: PythonObject, context: PythonObject) raises -> List[String]:
    _ = _fitted(model, fields, "n_features_in_", b)
    var mask = _int_items(_fitted(model, fields, attribute, b), attribute, b, context)
    var names = _input_names(fields, source, True, b, context)
    if len(mask) != len(names):
        raise Error("IndexError: boolean index did not match indexed array along axis 0; size of axis is "
                    + String(len(names)) + " but size of corresponding boolean axis is " + String(len(mask)))
    var out = List[String]()
    for i in range(len(names)):  # driver-loop: finished public feature-name metadata over the d columns
        if mask[i] != 0:
            out.append(names[i])
    return out^


def _onehot(model: PythonObject, fields: PythonObject, source: PythonObject,
            b: PythonObject, context: PythonObject) raises -> List[String]:
    _ = _fitted(model, fields, "n_features_in_", b)
    var categories = _fitted(model, fields, "categories_", b)
    var names = _input_names(fields, source, True, b, context)
    var combiner = py_get(fields, PythonObject("feature_name_combiner"), PythonObject("concat"))
    if not _is_str(combiner, b) or String(py=combiner) != "concat":
        raise Error("NotImplementedError: OneHotEncoder names only with feature_name_combiner='concat'")
    if py_type(categories) is not b.list or len(categories) != len(names):
        raise Error("TypeError: categories_ must be the list of one array per column fit stored")
    var infrequent = py_get(fields, PythonObject("_infrequent"))
    var drops = py_get(fields, PythonObject("_drop_after"))
    if infrequent is not None and (py_type(infrequent) is not b.list or len(infrequent) != len(names)):
        raise Error("TypeError: the fitted infrequent categories must be one entry per column")
    if drops is not None and (py_type(drops) is not b.list or len(drops) != len(names)):
        raise Error("TypeError: the fitted dropped categories must be one entry per column")
    var out = List[String]()
    for i in range(len(names)):  # driver-loop: finished public feature-name metadata over the d columns
        var bits = _f32_bits(categories[i], "categories_", context)
        var rare = List[Int]()
        if infrequent is not None and infrequent[i] is not None:
            rare = _int_items(infrequent[i], "the infrequent categories", b, context)
        var labels = List[String]()
        for j in range(len(bits)):  # driver-loop: over one column's fitted categories (metadata)
            var grouped = False
            for k in range(len(rare)):  # driver-loop: over one column's infrequent categories (metadata)
                if rare[k] == j:
                    grouped = True
                    break
            if not grouped:
                labels.append(sequence_float_text(bits[j], _PRINT_MODE))
        if len(rare) > 0:
            labels.append("infrequent_sklearn")
        var dropped = -1
        if drops is not None and drops[i] is not None:
            dropped = _int_value(drops[i], "the dropped category", b)
        for j in range(len(labels)):  # driver-loop: over one column's output categories (metadata)
            if j != dropped:
                out.append(names[i] + "_" + labels[j])
    return out^


def _polynomial(model: PythonObject, fields: PythonObject, source: PythonObject,
                b: PythonObject, context: PythonObject) raises -> List[String]:
    _ = _fitted(model, fields, "n_features_in_", b)
    var count = _int_value(_fitted(model, fields, "n_output_features_", b), "n_output_features_", b)
    var powers = _int_items(_fitted(model, fields, "powers_", b), "powers_", b, context)
    var names = _input_names(fields, source, True, b, context)
    var d = len(names)
    if count < 0 or count * d > len(powers):
        raise Error("ValueError: powers_ does not hold n_output_features_ rows of n_features_in_ powers")
    var out = List[String](capacity=count)
    for r in range(count):  # driver-loop: finished public feature-name metadata over the output terms
        var term = String("")
        for c in range(d):  # driver-loop: over one term's input columns (metadata)
            var power = powers[r * d + c]
            if power == 0:
                continue
            if term.byte_length() > 0:
                term += " "
            if power == 1:
                term += names[c]
            else:
                term += names[c] + "^" + String(power)
        if term.byte_length() == 0:
            term = String("1")
        out.append(term)
    return out^


def _spline(model: PythonObject, fields: PythonObject, source: PythonObject,
            b: PythonObject, context: PythonObject) raises -> List[String]:
    _ = _fitted(model, fields, "n_features_in_", b)
    var total = _int_value(_fitted(model, fields, "n_features_out_", b), "n_features_out_", b)
    var names = _input_names(fields, source, True, b, context)
    var per = 0
    if len(names) > 0:
        per = total // len(names)
    var out = List[String](capacity=max(total, 0))
    for i in range(len(names)):  # driver-loop: finished public feature-name metadata over the d columns
        for j in range(per):  # driver-loop: over one column's splines (metadata)
            out.append(names[i] + "_sp_" + String(j))
    return out^


def _kbins(model: PythonObject, fields: PythonObject, source: PythonObject,
           b: PythonObject, context: PythonObject) raises -> List[String]:
    _ = _fitted(model, fields, "n_features_in_", b)
    var bins = _int_items(_fitted(model, fields, "n_bins_", b), "n_bins_", b, context)
    var names = _input_names(fields, source, True, b, context)
    var encode = _text(py_get(fields, PythonObject("encode"), PythonObject("onehot")), "encode", b)
    if encode == "ordinal":
        return names^
    if len(bins) != len(names):
        raise Error("ValueError: n_bins_ must hold one count per column")
    var out = List[String]()
    for i in range(len(names)):  # driver-loop: finished public feature-name metadata over the d columns
        for j in range(bins[i]):  # driver-loop: over one column's bins (metadata)
            # The internal encoder's categories are float64 (`np.arange(n)` cast to float64): "0.0", "1.0", ...
            out.append(names[i] + "_" + String(j) + ".0")
    return out^


def _keep_indicator(model: PythonObject, fields: PythonObject, source: PythonObject,
                    b: PythonObject, context: PythonObject) raises -> List[String]:
    _ = _fitted(model, fields, "n_features_in_", b)
    var keep = _int_items(_fitted(model, fields, "_keep", b), "_keep", b, context)
    var held = py_get(fields, PythonObject("_indicator"))
    var indicator = List[Int]()
    if held is not None:
        indicator = _int_items(held, "_indicator", b, context)
    var names = _input_names(fields, source, True, b, context)
    var out = List[String](capacity=len(keep) + len(indicator))
    for i in range(len(keep)):  # driver-loop: finished public feature-name metadata over the kept columns
        if keep[i] < 0 or keep[i] >= len(names):
            raise Error("IndexError: index out of range")
        out.append(names[keep[i]])
    for i in range(len(indicator)):  # driver-loop: finished public feature-name metadata over the indicators
        if indicator[i] < 0 or indicator[i] >= len(names):
            raise Error("IndexError: index out of range")
        out.append("missingindicator_" + names[indicator[i]])
    return out^


def _target(model: PythonObject, fields: PythonObject, source: PythonObject,
            b: PythonObject, context: PythonObject) raises -> List[String]:
    _ = _fitted(model, fields, "n_features_in_", b)
    var names = _input_names(fields, source, True, b, context)
    var kind = py_get(fields, PythonObject("target_type_"))
    if kind is None or not _is_str(kind, b) or String(py=kind) != "multiclass":
        return names^
    var labels = _label_texts(_fitted(model, fields, "classes_", b), "classes_", b, context)
    var out = List[String](capacity=len(names) * len(labels))
    for i in range(len(names)):  # driver-loop: finished public feature-name metadata over the d columns
        for j in range(len(labels)):  # driver-loop: over the fitted classes (metadata)
            out.append(names[i] + "_" + labels[j])
    return out^


def _active_members(fields: PythonObject, b: PythonObject) raises -> List[String]:
    """The names of the `estimators` parameter's entries that are not "drop"."""
    var members = py_get(fields, PythonObject("estimators"))
    if members is None or (py_type(members) is not b.list and py_type(members) is not b.tuple):
        raise Error("TypeError: estimators must be a list of (name, estimator) pairs")
    var out = List[String]()
    for i in range(len(members)):  # driver-loop: over the ensemble's members (model structure)
        var pair = members[i]
        if (py_type(pair) is not b.tuple and py_type(pair) is not b.list) or len(pair) != 2:
            raise Error("TypeError: estimators must be a list of (name, estimator) pairs")
        var member = pair[1]
        if _is_str(member, b) and String(py=member) == "drop":
            continue
        out.append(_text(pair[0], "an estimator's name", b))
    return out^


def _voting(model: PythonObject, fields: PythonObject, source: PythonObject, classifier: Bool,
            b: PythonObject, context: PythonObject) raises -> List[String]:
    _ = _fitted(model, fields, "estimators_", b)
    _ = _input_names(fields, source, False, b, context)
    var base = _class_name(model, b).lower()
    var members = _active_members(fields, b)
    var classes = 0
    if classifier and _text(py_get(fields, PythonObject("voting"), PythonObject("hard")), "voting", b) == "soft":
        # transform always flattens the soft vote: every member's probabilities, member after member.
        classes = len(_fitted(model, fields, "classes_", b))
    var out = List[String]()
    for i in range(len(members)):  # driver-loop: over the ensemble's members (model structure)
        if classes == 0:
            out.append(base + "_" + members[i])
        else:
            for k in range(classes):  # driver-loop: over the fitted classes (metadata)
                out.append(base + "_" + members[i] + String(k))
    return out^


def _stacking(model: PythonObject, fields: PythonObject, source: PythonObject,
              b: PythonObject, context: PythonObject) raises -> List[String]:
    _ = _fitted(model, fields, "n_features_in_", b)
    var widths = _int_items(_fitted(model, fields, "_widths_", b), "_widths_", b, context)
    var passthrough = _truth(py_get(fields, PythonObject("passthrough"), PythonObject(False)), "passthrough", b)
    var names = _input_names(fields, source, passthrough, b, context)
    var base = _class_name(model, b).lower()
    var members = _active_members(fields, b)
    if len(widths) != len(members):
        raise Error("ValueError: the fitted member widths must be one per active estimator")
    var out = List[String]()
    for i in range(len(members)):  # driver-loop: over the ensemble's members (model structure)
        if widths[i] == 1:
            out.append(base + "_" + members[i])
        else:
            for k in range(widths[i]):  # driver-loop: over one member's output columns (metadata)
                out.append(base + "_" + members[i] + String(k))
    if passthrough:
        for i in range(len(names)):  # driver-loop: finished public feature-name metadata over the d columns
            out.append(names[i])
    return out^


def _trees_embedding(model: PythonObject, fields: PythonObject, source: PythonObject,
                     b: PythonObject, context: PythonObject) raises -> List[String]:
    var width = _int_value(_fitted(model, fields, "n_output_features_", b), "n_output_features_", b)
    var bases = _int_items(_fitted(model, fields, "_tree_base", b), "_tree_base", b, context)
    var columns = _int_items(_fitted(model, fields, "_node_col", b), "_node_col", b, context)
    _ = _input_names(fields, source, False, b, context)
    # `_node_col[g]` is the output column of leaf node g (nodes of all trees in order), -1 for a split node;
    # tree t's nodes start at `_tree_base[t]`, and a leaf's name carries its node id within its tree (`apply`).
    var out = List[String](length=max(width, 0), fill=String(""))
    var tree = 0
    for g in range(len(columns)):  # driver-loop: over the forest's nodes (model structure)
        while tree + 1 < len(bases) and g >= bases[tree + 1]:
            tree += 1
        var column = columns[g]
        if column < 0:
            continue
        if column >= width or len(bases) == 0:
            raise Error("ValueError: the fitted leaf numbering does not match n_output_features_")
        out[column] = "randomtreesembedding_" + String(tree) + "_" + String(g - bases[tree])
    return out^


def _pack(names: List[String], context: PythonObject) raises -> PythonObject:
    """A NumPy array of str objects (scikit-learn's result) when NumPy is
    loaded, else a list of str."""
    var ndarray = py_get(context, PythonObject("ndarray"))
    if ndarray is None:
        var listed = Python.list()
        for i in range(len(names)):  # driver-loop: finished public feature-name metadata
            _ = py_call(listed.append, PythonObject(names[i]))
        return listed
    var result = py_call(ndarray, Python.tuple(len(names)), dtype="O")
    for i in range(len(names)):  # driver-loop: copy the finished names into native object storage
        py_setitem(result, PythonObject(i), PythonObject(names[i]))
    return result


def feature_names_out(model: PythonObject, rule: PythonObject, source: PythonObject,
                      context: PythonObject) raises -> PythonObject:
    """The body of `get_feature_names_out(input_features)`: `rule` is the
    class's `(kind, attribute, axis)`."""
    var b = native_loaded_module("builtins")
    if py_type(rule) is not b.tuple or len(rule) != 3:
        raise Error("TypeError: get_feature_names_out requires its class's names rule")
    classical_connect_numpy(context)
    var kind = _int_value(rule[0], "the names rule", b)
    var attribute = String("") if rule[1] is None else _text(rule[1], "the names rule", b)
    var axis = _int_value(rule[2], "the names rule", b)
    var fields = py_fields(model)
    var names = List[String]()
    if kind == NAMES_ONE_TO_ONE:
        _ = _fitted(model, fields, "n_features_in_", b)
        names = _input_names(fields, source, True, b, context)
    elif kind == NAMES_PREFIXED:
        names = _prefixed(model, fields, source, attribute, axis, b, context)
    elif kind == NAMES_MASKED:
        names = _masked(model, fields, source, attribute, b, context)
    elif kind == NAMES_ONEHOT:
        names = _onehot(model, fields, source, b, context)
    elif kind == NAMES_POLYNOMIAL:
        names = _polynomial(model, fields, source, b, context)
    elif kind == NAMES_SPLINE:
        names = _spline(model, fields, source, b, context)
    elif kind == NAMES_KBINS:
        names = _kbins(model, fields, source, b, context)
    elif kind == NAMES_KEEP_INDICATOR:
        names = _keep_indicator(model, fields, source, b, context)
    elif kind == NAMES_TARGET:
        names = _target(model, fields, source, b, context)
    elif kind == NAMES_VOTING:
        names = _voting(model, fields, source, axis == 1, b, context)
    elif kind == NAMES_STACKING:
        names = _stacking(model, fields, source, b, context)
    elif kind == NAMES_TREES_EMBEDDING:
        names = _trees_embedding(model, fields, source, b, context)
    else:
        raise Error("TypeError: unknown names rule " + String(kind))
    var result = _pack(names, context)
    return result


def _names_error(error: Error, context: PythonObject) -> PyObjectPtr:
    """Raise the Python class an error names: NotFittedError as the package's
    class (scikit-learn's too when it is loaded), the others by their prefix."""
    var message = String(error)
    if message.startswith("NotFittedError: "):
        try:
            var cls = classical_not_fitted_class(context)
            var raised = causal_set_exception(Error(String(message[byte=16:])), cls._obj_ptr)
            _ = cls  # the class stays held through PyErr_SetString above
            return raised
        except nested:
            return raise_python_exception(nested)
    if message.startswith("AttributeError: "):
        return raise_python_exception(Error(String(message[byte=16:])), ExceptionType("PyExc_AttributeError"))
    if message.startswith("IndexError: "):
        return raise_python_exception(Error(String(message[byte=12:])), ExceptionType("PyExc_IndexError"))
    return optimizer_python_error(error)


def feature_names_out_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`get_feature_names_out`'s body: (model, rule, input_features, context) -> names."""
    var context = PythonObject(None)
    try:
        var args = PythonObject(from_borrowed=args_ptr)
        context = args[3]
        var result = feature_names_out(args[0], args[1], args[2], context)
        return result.steal_data()
    except error:
        return _names_error(error, context)

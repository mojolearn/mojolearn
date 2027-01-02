# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LIGHT FORMS TEST of the Python adapter (lane w18-stub, 2026-12-12): the adapter over the STUB core library
(src/capi/tests/stand_in/, the Mojo stand-in, built by tools/ops/adapter_forms.sh into a directory of its own and named by
MOJOLEARN_LIB_DIR, the variable the package already reads). No estimator math and no fixture: each form the adapter must
SEND is checked in the stub's record of the call (stub_last_call / stub.echo), each form it must READ in the canned
answers of the stub's functions. Runs only with MOJOLEARN_STUB_FORMS=1 (the light tier sets it): over the real library
the module is skipped, so the suite's own run is unchanged.

What it cannot catch: anything the core computes or decides (that stays with the conformance cases)."""
import ctypes
import os
import warnings

import pytest

if os.environ.get("MOJOLEARN_STUB_FORMS") != "1":
    pytest.skip("the forms test runs over the stub library only (tools/ops/adapter_forms.sh sets MOJOLEARN_STUB_FORMS=1)",
                allow_module_level=True)

import numpy as np  # noqa: E402 (required: a missing numpy fails the forms test, never skips it)

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402

_UNSET = object()  # a default no value is: every value given is sent


def _stub(name, restype, *argtypes):
    fn = getattr(rt._LIB, name)
    fn.argtypes = argtypes
    fn.restype = restype
    return fn


def last_call():
    """The stub's record of the last call (the text buffer protocol)."""
    fn = _stub("stub_last_call", ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64))
    n = ctypes.c_int64()
    assert fn(None, 0, ctypes.byref(n)) == 0
    buf = ctypes.create_string_buffer(n.value + 1)
    assert fn(ctypes.addressof(buf), n.value + 1, ctypes.byref(n)) == 0
    return buf.raw[:n.value].decode("utf-8")


def live_states():
    return _stub("stub_live_states", ctypes.c_int64)()


def call(path, arrays=(), values=(), **forms):
    f = rt._Function(path, {}, **forms).resolve()
    return rt._function_call(f, tuple(arrays), tuple((k, v, _UNSET) for k, v in values))


def line(record, head):
    """The record's line starting with `head` ("array a", "value alpha")."""
    for text in record.splitlines():
        if text.startswith(head + " "):
            return text
    raise AssertionError("no line %r in the record:\n%s" % (head, record))


# ---- the load: the handshake answered by the stub is the one this package was generated for

def test_the_library_loaded_is_the_stub():
    assert ml.column()["device"] == "cpu"
    assert rt.core_version() == "0.0.0+stub"


def test_an_explicit_library_name_goes_to_the_selector_unchecked(tmp_path):
    # the adapter has no name pattern of its own: the selector (adapters/select/mojolearn_select.c) refuses a name that
    # is no installed library; a directory without the selector takes the name as given
    assert not hasattr(rt, "_LIB_NAME")
    assert rt._choose(str(tmp_path), "mojolearn_core_not_a_column") == "mojolearn_core_not_a_column"


# ---- SENT: arrays in every dtype, rank and layout

def test_a_matrix_in_both_orders_and_a_strided_view():
    m = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    for a in (m, np.asfortranarray(m)):
        rec = call("stub.echo", (("a", a),))
        assert "function stub.echo" in rec
        got = line(rec, "array a")
        assert "dtype=F64" in got and "rank=2 shape=2x3" in got and "sum=21" in got and "row0=1,2,3" in got, got
    got = line(call("stub.echo", (("a", m[:, ::2]),)), "array a")
    assert "shape=2x2" in got and "row0=1,3" in got and "sum=14" in got, got


@pytest.mark.parametrize("dtype, name", [
    ("float32", "F32"), ("float64", "F64"), ("int32", "I32"), ("int64", "I64"), ("uint8", "U8"), ("float16", "F16"),
    ("int8", "I8"), ("int16", "I16"), ("uint16", "U16"), ("uint32", "U32"), ("uint64", "U64"), ("bool", "BOOL"),
    ("complex64", "C64"), ("complex128", "C128")])
def test_each_dtype_is_sent_as_its_word(dtype, name):
    a = np.array([1, 0, 1], dtype=dtype)
    got = line(call("stub.echo", (("a", a),)), "array a")
    assert ("dtype=%s " % name) in got and "rank=1 shape=3" in got and "sum=2" in got, got


def test_a_datetime_and_a_timedelta_carry_their_unit():
    got = line(call("stub.echo", (("a", np.array([0, 86400], dtype="datetime64[s]")),)), "array a")
    assert "dtype=DATETIME" in got and "unit=7" in got and "sum=86400" in got, got
    got = line(call("stub.echo", (("a", np.array([10, -5], dtype="timedelta64[ms]")),)), "array a")
    assert "dtype=TIMEDELTA" in got and "unit=8" in got, got


def test_ranks_zero_to_three():
    rec = call("stub.echo", (("a", 2.5), ("b", np.arange(8, dtype=np.float64).reshape(2, 2, 2))))
    assert "rank=0" in line(rec, "array a") and "sum=2.5" in line(rec, "array a")
    assert "rank=3 shape=2x2x2" in line(rec, "array b") and "sum=28" in line(rec, "array b")


@pytest.mark.parametrize("labels", [["x", "yy"], np.array(["x", "yy"]), np.array(["x", "yy"], dtype=object)],
                         ids=["list", "fixed_width", "objects"])
def test_text_labels_object_and_fixed_width(labels):
    got = line(call("stub.echo", (("a", labels),)), "array a")
    assert "dtype=TEXT" in got and "texts=x|yy" in got, got


def test_named_values_of_each_kind():
    rec = call("stub.echo", values=(("alpha", 0.5), ("n", 3), ("name", "hi"), ("flag", True), ("nothing", None),
                                     ("pair", (1.0, 2.0))))
    assert "kind=FLOAT" in line(rec, "value alpha") and "number=0.5" in line(rec, "value alpha")
    assert "kind=INT" in line(rec, "value n") and "integer=3" in line(rec, "value n")
    assert "kind=TEXT" in line(rec, "value name") and "text=hi" in line(rec, "value name")
    assert "kind=BOOL" in line(rec, "value flag") and "number=1" in line(rec, "value flag")
    assert "kind=NONE" in line(rec, "value nothing")
    assert "sum=3" in line(rec, "value pair")
    assert last_call() == rec  # the same record by the symbol


# ---- THE SIZING CALL: mojolearn_function_call_form is given the block the call takes, its addresses included (lane
# w691, ABI 17), so each array's real rank, shape and element dtype reach it: the core (and the stand-in) read a
# described array's element dtype from its descriptor (its bare MOJOLEARN_LAYOUT_STRIDED word was read as float32)

@pytest.mark.parametrize("a, word, shape", [
    (np.array([[True, False, True], [False, True, True]]), "BOOL", "rank=2 shape=2x3"),
    (np.array([[True, False, True], [False, True, True]])[:, ::2], "BOOL", "rank=2 shape=2x2"),
    (np.ones((2, 3)), "F64", "rank=2 shape=2x3"),
    (np.ones(4, dtype=np.float16), "F16", "rank=1 shape=4")], ids=["bool", "bool_strided", "f64", "f16"])
def test_the_sizing_call_carries_each_arrays_rank_shape_and_dtype(a, word, shape):
    call("stub.echo", (("a", a),))
    got = line(call("stub.form"), "array a")
    assert ("dtype=%s" % word) in got and shape in got, got


# ---- KEYWORDS: absent against empty, a setting written 2 against 2.0, NaN bits, dictionaries

def test_an_absent_keyword_against_an_empty_one():
    rec = call("stub.echo", (("a", np.zeros(0)),))
    assert "rank=1 shape=0" in line(rec, "array a")
    assert "array b" not in rec
    rec = call("stub.echo", values=(("items", []), ("nothing", None)))
    assert "kind=NONE" not in line(rec, "value items") and "kind=NONE" in line(rec, "value nothing")
    assert "value other" not in call("stub.echo", values=(("items", []),))


def test_a_setting_written_2_and_one_written_2_0_keep_their_kinds():
    rec = call("stub.echo", values=(("i", 2), ("f", 2.0)))
    assert "kind=INT" in line(rec, "value i") and "integer=2" in line(rec, "value i")
    assert "kind=FLOAT" in line(rec, "value f") and "number=2 " in line(rec, "value f")


def test_an_integer_outside_int64_goes_as_its_spelling():
    # capi THE ONE FORM OF AN INTEGER OUTSIDE int64: UNTYPED | INT with its decimal spelling (the core takes the low
    # word); a BIGINT node inside a nested value. The adapter computes, wraps or refuses nothing
    rec = call("stub.echo", values=(("big", 2 ** 64 + 5), ("neg", -(2 ** 63) - 1), ("nested", [[2 ** 64]])))
    assert "kind=INT flags=1024" in line(rec, "value big") and "text=18446744073709551621" in line(rec, "value big")
    assert "kind=INT flags=1024" in line(rec, "value neg") and "text=-9223372036854775809" in line(rec, "value neg")
    assert "B18446744073709551616" in line(rec, "value nested")


def test_nan_and_negative_zero_keep_their_bits():
    import struct
    payload = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    rec = call("stub.echo", values=(("nan", float("nan")), ("payload", payload), ("zero", -0.0)))
    assert "bits=7ff8000000000000" in line(rec, "value nan")
    assert "bits=7ff8000000000001" in line(rec, "value payload")
    assert "bits=8000000000000000" in line(rec, "value zero")


def test_a_dictionary_of_numeric_keys_and_one_of_number_values():
    rec = call("stub.echo", values=(("numeric", {1: 0.5, 2: 1.5}), ("numbers", {"a": 1.0, "b": 2.0})))
    assert "map=n:1=n:0.5;n:2=n:1.5;" in line(rec, "value numeric")
    got = line(rec, "value numbers")
    assert "map=t:a=n:1;t:b=n:2;" in got and "=t:" not in got.split("map=")[1], got


# ---- a fit's y: a vector [n] against an (n, 1) matrix

def test_a_fits_y_of_shape_n_against_n_by_1():
    est = ml.LinearRegression()
    X = np.ones((3, 2))
    est.fit(X, np.array([1.0, 2.0, 3.0]))
    assert "rank=1 shape=3" in line(call("stub.last"), "array y")
    est.fit(X, np.array([[1.0], [2.0], [3.0]]))
    assert "rank=2 shape=3x1" in line(call("stub.last"), "array y")
    est.close()


# ---- a model loaded from bytes and from a path reaches the core as the same bytes

def test_a_model_loaded_from_bytes_and_from_a_path(tmp_path):
    est = ml.KMeans(n_clusters=2)
    data = est.save_bytes()
    from_bytes = rt.load_model(data)
    rec_bytes = last_call()
    path = tmp_path / "model.bin"
    est.save(str(path))
    from_path = rt.load_model(str(path))
    rec_path = last_call()
    assert rec_bytes.startswith("load ") and "class=KMeans" in rec_bytes
    assert rec_bytes == rec_path, (rec_bytes, rec_path)
    assert type(from_bytes).__name__ == "KMeans" and type(from_path).__name__ == "KMeans"
    for m in (est, from_bytes, from_path):
        m.close()


# ---- HANDLES: 64 bits end to end, freed exactly once, a freed or unknown handle refused, threads

def counts():
    r = call("stub.counts", result_object=True)
    return int(r.live), int(r.double_frees)


def test_a_handle_above_2_53_survives_a_functions_output():
    f = rt._Function("stub.big_state", {}, forms={"model": {"handle_family": 0}}).resolve()
    live, doubles = counts()
    model = rt._function_call(f, (), ())
    h = model.__dict__["_handle"]
    assert h > 2 ** 53 and type(model).__name__ == "KMeans"
    assert counts() == (live + 1, doubles)
    model.close()
    model.close()  # (a second close frees nothing)
    assert counts() == (live, doubles)


def test_a_state_is_freed_exactly_once_and_a_freed_or_unknown_handle_is_refused():
    import gc
    gc.collect()  # (a state an earlier test left to the collector is freed before the count, not inside it)
    live, doubles = counts()
    est = ml.KMeans(n_clusters=2)
    assert est.__dict__["_handle"] > 2 ** 32  # (every handle is above 2^32: index + generation << 32)
    est.close()
    with pytest.raises(Exception):
        est._core_param("n_clusters")  # (read from the core: a closed estimator's handle is never sent)
    del est
    gc.collect()
    assert counts() == (live, doubles)
    with pytest.raises(Exception):
        rt._wrap_state(0, 12345)  # a handle this library never made


def test_calls_from_threads_keep_their_own_records():
    from concurrent.futures import ThreadPoolExecutor

    def one(k):
        return line(call("stub.echo", values=(("n", k),)), "value n")

    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(one, range(16)))
    assert got == ["value n kind=INT integer=%d" % k for k in range(16)], got


# ---- READ: every RESULT form

def test_every_dtype_is_read_as_its_own():
    r = call("stub.dtypes", result_object=True)
    assert r.f32.dtype == np.float32 and r.f32.tolist() == [1.5, -2.0]
    assert r.f64.dtype == np.float64 and r.f64.tolist() == [1.5, -2.0]
    assert r.i32.tolist() == [7, -3] and r.i64.tolist() == [2 ** 40, -3]
    assert r.u8.dtype == np.uint8 and r.u8.tolist() == [0, 255]
    assert r.f16.dtype == np.float16 and r.f16.tolist() == [1.5, -2.0]
    bf16 = np.asarray(r.bf16)
    assert bf16.itemsize == 2 and bf16.view(np.uint16).tolist() == [0x3FC0, 0xC000]
    assert r.i8.tolist() == [-128, 127] and r.i16.tolist() == [-32768, 32767]
    assert r.u16.tolist() == [0, 65535] and r.u32.tolist() == [0, 4294967295]
    assert r.u64.dtype == np.uint64 and r.u64.tolist() == [0, 2 ** 64 - 1]
    assert r.bool.dtype == np.bool_ and r.bool.tolist() == [True, False]
    assert r.c64.dtype == np.complex64 and r.c64.tolist() == [1 + 2j, 3 - 4j]
    assert r.c128.dtype == np.complex128 and r.c128.tolist() == [1 + 2j, 3 - 4j]
    assert list(r.text) == ["a", "bc", ""]
    assert r.datetime.astype("datetime64[s]").astype(np.int64).tolist() == [0, 86400]
    assert r.timedelta.astype("timedelta64[ms]").astype(np.int64).tolist() == [100, -50]
    assert r.none is None


def test_scalar_dst_absent_rank3_and_zero_width():
    r = call("stub.ranks", result_object=True)
    assert r.r0 == 1.5
    assert r.r1.dtype == np.float64 and r.r1.tolist() == [1.0, 2.0, 3.0]
    assert r.r2.dtype == np.float32 and r.r2.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert r.r3.shape == (2, 2, 2) and r.r3.ravel().tolist() == list(range(8))
    assert r.absent is None
    assert r.zw.shape == (2, 0)


def test_a_sparse_result():
    m = call("stub.sparse", sparse_outputs=("m",))
    assert m.shape == (2, 3)
    assert list(m.indptr) == [0, 2, 3] and list(m.indices) == [0, 2, 1] and list(m.data) == [1.0, 2.0, 3.0]


def test_a_sparse_result_goes_back_in_as_a_sparse_matrix():
    # lane w791: splu's L and U are given to splu_solve and spsolve_triangular as they come: one descriptor of the
    # answer's own parts, never a sequence of four things
    m = call("stub.sparse", sparse_outputs=("m",))
    assert (m.format, m.nnz) == ("csr", 3) and isinstance(m, tuple) and len(m) == 4
    found, rank, shape = rt._function_array(m, "a")
    assert found.dtype == rt.LAYOUT_SPARSE and rank == 2 and tuple(shape) == (2, 3) and not found.copied
    d = found.keep[0]
    assert (d.layout, d.rows, d.cols, d.nnz) == (rt.SPARSE_CSR, 2, 3, 3)
    assert "layout=sparse format=csr rows=2 cols=3 nnz=3" in line(call("stub.echo", (("a", m),)), "array a")


def test_nested_and_dotted_results():
    r = call("stub.nested", result_object=True, nested_outputs=("a", "b"))
    assert isinstance(r.a, tuple) and list(r.a[0]) == [1.0, 2.0] and r.a[1] == "x"
    assert r.b == {"k": 7, "m": 2.5}


def test_byte_strings_with_a_nul_and_of_zero_length():
    items = call("stub.bytes", nested_outputs=("items",))
    assert [bytes(x) for x in items] == [b"a\x00b", b""]


def test_fixed_width_and_object_text_labels():
    r = call("stub.labels", result_object=True)
    assert list(r.fixed) == ["cat", "dog"] and r.fixed.dtype.kind == "U"
    assert list(r.objects) == ["cat", "dog"] and r.objects.dtype == object


def test_a_state_handle_returned_by_a_function_is_owned_and_freed():
    before = live_states()
    h = call("stub.state")
    assert int(h) > 0 and live_states() == before + 1
    assert rt._member_free(0, int(h)) == 0
    assert live_states() == before


def test_warnings_are_raised_as_their_classes():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert call("stub.warn") == 1.0
    found = [(type(w.message) if isinstance(w.message, Warning) else w.category, str(w.message)) for w in seen]
    assert (UserWarning, "stub warning one") in [(w.category, str(w.message)) for w in seen], found
    assert (RuntimeWarning, "stub warning two") in [(w.category, str(w.message)) for w in seen], found


@pytest.mark.parametrize("word, cls", [
    ("ValueError", ValueError), ("TypeError", TypeError), ("KeyError", KeyError), ("IndexError", IndexError),
    ("AttributeError", AttributeError), ("NotImplementedError", NotImplementedError), ("RuntimeError", RuntimeError),
    ("MemoryError", MemoryError), ("OverflowError", OverflowError), ("ZeroDivisionError", ZeroDivisionError),
    ("NotFittedError", ml.NotFittedError), ("UnsupportedModel", rt.UnsupportedModel)])
def test_every_error_class_word(word, cls):
    with pytest.raises(cls) as e:
        call("stub.refuse", values=(("kind", word),))
    assert "stub refusal of kind %s" % word in str(e.value)
    assert rt.core_text(e.value).startswith(word + ": ")


def test_a_refusal_with_no_or_an_unknown_class_word_and_its_field():
    with pytest.raises(ml.MojolearnError) as e:
        call("stub.refuse", values=(("kind", ""),))
    assert e.value.kind == "Error"
    with pytest.raises(ml.MojolearnError) as e:
        call("stub.refuse", values=(("kind", "WeirdError"), ("field", True)))
    assert e.value.kind == "WeirdError"
    assert getattr(e.value, "stub_field") == "forty-two"


@pytest.mark.parametrize("word, code", [
    ("ValueError", "INVALID_ARGUMENT"), ("TypeError", "INVALID_ARGUMENT"), ("NotImplementedError", "UNSUPPORTED_OPERATION"),
    ("AttributeError", "UNSUPPORTED_OPERATION"), ("MemoryError", "OUT_OF_MEMORY"), ("NotFittedError", "NOT_FITTED"),
    ("RuntimeError", "INTERNAL"), ("WeirdError", "INTERNAL")])
def test_a_refusal_carries_its_stable_identifier(word, code):
    # (the core's one table through the stand-in's copy of the C interface: src/core/error_identifiers.mojo)
    with pytest.raises(Exception) as e:
        call("stub.refuse", values=(("kind", word),))
    assert e.value.code == code == e.value.details["error"]
    assert list(e.value.details) == ["error", "operation", "argument", "reason", "supported", "see", "given", "nearest", "instead"]
    assert e.value.details["reason"].startswith("stub refusal of kind %s" % word)
    assert e.value.details["argument"] is None and e.value.details["supported"] is None
    assert not hasattr(e.value, "reason")  # the nine fields are the dict's, not attributes beside it
    assert rt.error_details(e.value) == e.value.details


def test_an_absent_attribute_says_what_it_is():
    import pickle
    e = rt._NoAttribute("fft")
    assert isinstance(e, AttributeError) and type(e).__name__ == "AttributeError" and str(e) == "fft"
    assert e.code == "UNSUPPORTED_OPERATION" == e.details["error"] and e.details["reason"] == "fft"
    assert rt.error_details(e) == e.details and type(pickle.loads(pickle.dumps(e))) is AttributeError


def test_an_error_the_adapter_words_carries_the_same_identifiers():
    e = rt._exception("TypeError: takes a str")
    assert type(e) is TypeError and str(e) == "takes a str"
    assert e.code == "INVALID_ARGUMENT" and e.details["reason"] == "takes a str" and e.details["operation"] is None
    # an argument the adapter refuses before any call, and a library that is not there
    with pytest.raises(TypeError) as e:
        rt._verify_lane(3)
    assert e.value.code == "INVALID_ARGUMENT" and e.value.details["reason"] == str(e.value)
    assert list(e.value.details) == ["error", "operation", "argument", "reason", "supported", "see", "given", "nearest", "instead"]
    missing = rt._load_error("no library here")
    assert missing.code == missing.details["error"] == "LIBRARY_NOT_FOUND" and missing.details["searched"]
    # an exception raised as Python raises it (no core, no `_exception`): the command line's --json object of it
    assert rt.error_details(FileNotFoundError("no file a.onnx"))["error"] == "IO_ERROR"
    assert rt.error_details(ml.NotFittedError("fit first"))["error"] == "NOT_FITTED"
    assert rt.error_details(Exception("x")) == {"error": "INTERNAL", "operation": None, "argument": None,
                                                "reason": "x", "supported": None, "see": None, "given": None,
                                                "nearest": None, "instead": None}


def test_a_warning_carries_what_it_is():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        rt._warn([("Maximum number of iterations 7 reached. Increase it to improve convergence.", UserWarning),
                  ("Gram matrix was provided", RuntimeWarning)], 1, "NMF")
    assert [w.category for w in seen] == [UserWarning, RuntimeWarning]
    assert str(seen[0].message).startswith("Maximum number of iterations 7 reached.")
    assert seen[0].message.code == "NOT_CONVERGED" and seen[0].message.details["operation"] == "NMF"
    assert seen[1].message.code is None and seen[1].message.details["reason"] == "Gram matrix was provided"


def test_an_unknown_function_is_refused_at_its_call():
    with pytest.raises(NotImplementedError):
        call("stub.no_such_function")


# ---- a state: construction sent, a refused set_params leaves it as it was

def test_a_construction_with_an_array_block_and_x_is_one_call_whose_block_is_sent():
    # lane w22-tools: the named constructor's ARRAY BLOCK (mojolearn_estimator_new_with_block, _runtime._new_state),
    # each array as a function's arrays are recorded, x under "x", then the values; owned by the caller, freed once
    named = rt._Named()
    named.push(b"alpha", rt._VALUE["int"], number=4.0, integer=4)
    w = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    before = live_states()
    family, state = rt._new_state(b"StubBlock", named, [("weights", w), ("bias", np.array([5, 6, 7]))],
                                  np.array([[1.0, 2.0, 3.0]]))
    rec = last_call()
    assert rec.startswith("construct StubBlock") and state > 0 and live_states() == before + 1
    assert all(p in line(rec, "array weights") for p in ("dtype=F32", "rank=2", "shape=2x2", "sum=10"))
    assert "rank=1" in line(rec, "array bias") and "sum=18" in line(rec, "array bias")
    assert "shape=1x3" in line(rec, "array x") and "sum=6" in line(rec, "array x")
    assert "integer=4" in line(rec, "value alpha")
    # an unnamed block (None keys: the delivering method's declared order) is one call too
    _f, other = rt._new_state(b"StubBlock", rt._Named(), [(None, w)], None)
    assert "dtype=F32" in line(last_call(), "array ")  # (no key: the line is "array  dtype=...")
    assert rt._member_free(family, state) == 0 and rt._member_free(_f, other) == 0
    assert live_states() == before
    # a refused construction with a block makes no state
    bad = rt._Named()
    bad.push(b"alpha", rt._VALUE["str"], text=b"refuse")
    with pytest.raises(ValueError):
        rt._new_state(b"StubBlock", bad, [("weights", w)], None)
    assert live_states() == before


def test_a_refused_set_params_leaves_the_state_unchanged():
    est = ml.KMeans(n_clusters=3)
    assert "construct KMeans" in last_call() and "integer=3" in line(last_call(), "value n_clusters")
    with pytest.raises(ValueError):
        est.set_params(n_clusters="refuse")
    assert est.get_params()["n_clusters"] == 3
    assert est._core_param("n_clusters") == 3
    est.set_params(n_clusters=5)
    assert "integer=5" in line(last_call(), "value n_clusters")
    assert est._core_param("n_clusters") == 5
    before = live_states()
    est.close()
    assert live_states() == before - 1


# ---- A METHOD OUTPUT MARKED ABSENT BY THE CORE: the stub's kneighbors leaves the distances out under
# return_distance=False and marks them 0 in "@present"; the adapter reads the indices alone, as scikit-learn returns them

def test_a_method_output_marked_absent_is_left_out():
    nn = ml.NearestNeighbors(n_neighbors=2)
    nn.fit(np.ones((3, 1)))
    d, i = nn.kneighbors(np.ones((2, 1)))
    assert d.dtype == np.float32 and d.tolist() == [[0.5, 1.5], [2.5, 3.5]]
    assert i.tolist() == [[0, 1], [2, 3]]
    only = nn.kneighbors(np.ones((2, 1)), return_distance=False)
    assert "value return_distance" in last_call()
    assert isinstance(only, np.ndarray) and only.dtype == np.int64 and only.tolist() == [[0, 1], [2, 3]], only
    nn.close()


# ---- THE VERIFY'S FORMS: the verify entry sends every lane and the tamper flag as given and reads every row (the
# stub's canned two-lane report, its second lane DIFFERS under the tamper flag; nothing is verified)

def test_the_verify_call_and_its_rows():
    fields = ("lane", "kind", "outcome", "digest", "expected", "text")
    for flags, outcome in ((0, [0, 0]), (1, [0, 1])):
        cols = rt._verify_columns(False, flags, fields)
        assert last_call().startswith("verify_run lane=-1 flags=%d" % flags), last_call()
        assert [str(v) for v in cols["lane"]] == ["StubEstimator", "stub.function"], cols
        assert [int(v) for v in cols["outcome"]] == outcome, cols
        assert len(cols["digest"]) == 2 and len(cols["text"]) == 2
    # the optional verify test (the manifest's verify_test): its name goes to mojolearn_verify_find as given, its lane
    # to mojolearn_verify_run; no name: the manifest's verify_all
    rows = ml.verify(test="stub.function")
    assert last_call().startswith("verify_run lane=1 flags=0"), last_call()
    assert [r["lane"] for r in rows] == ["StubEstimator", "stub.function"], rows
    with pytest.raises(KeyError):
        ml.verify(test="no_such_test")
    assert last_call().startswith("verify_find no_such_test"), last_call()
    ml.verify()
    assert last_call().startswith("verify_run lane=-1 flags=0"), last_call()
    cov = rt._verify_columns(True, 0, ("name", "lane"))
    assert last_call().startswith("verify_coverage")
    assert [str(v) for v in cov["name"]] == ["StubEstimator"] and [int(v) for v in cov["lane"]] == [1]


# =====================================================================================================================
# THE PACKAGE'S OWN PYTHON (agent task w260, 2026-12-14). The cases of the old Python tests over the real library
# (python_capi/tests/test_boundary_*.py, test_runtime.py, test_rocm_runtime.py, test_parallel_docstrings.py and the
# rest of the 31 files that ~/mojolearn-evidence/briefs-20261214/python-inventory.tsv classes ADAPTER-TEST-OLD) that
# check what the Python package's own code does, moved here so that they run over the stand-in library. The row of
# each old test (its file, what it checked, its class and where it is covered now) is in
# ~/mojolearn-evidence/briefs-20261214/w260-map.tsv; each case below names the old test it comes from. What the library
# computes or refuses (numbers, refusal words, routes) is the C program's replay of the cases and verify's, never
# checked here: over the stand-in a value the core would compute is canned, and a refusal only the core makes is not
# made, so such a case checks what the package SENT and that no Python hook of the caller ran.
# =====================================================================================================================
import copy  # noqa: E402
import gc  # noqa: E402
import inspect  # noqa: E402
import pickle  # noqa: E402
import re  # noqa: E402
import struct  # noqa: E402
import weakref  # noqa: E402
from array import array as pyarray  # noqa: E402
from collections import OrderedDict, defaultdict  # noqa: E402
from pathlib import Path, PurePosixPath  # noqa: E402

from mojolearn_capi import _generated_estimators as gen  # noqa: E402

#: a small float32 X and y every estimator case below fits (data only: the stand-in fits nothing)
_FX = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.0], [5.0, 0.0]], dtype=np.float32)
_FY = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
#: a float64 X (old test_runtime.py's shared fixture was float64)
_RX = np.arange(24, dtype=np.float64).reshape(6, 4) / 4.0


def _poison(calls):
    """A callable that records its call and fails if it is ever run (old test_boundary_hooks_refused.py)."""
    def fail(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Python callback executed")
    return fail


class _Protocol:
    """Every scalar / container hook recorded; any call is a failure of the boundary (old
    test_boundary_hooks_refused.py `_Protocol`, test_boundary_parameter_admission.py `_Hooked`)."""

    def __init__(self, calls):
        object.__setattr__(self, "_calls", calls)

    @property
    def __class__(self):
        self._calls.append("class")
        return int

    def __int__(self):
        self._calls.append("int")
        return 2

    def __index__(self):
        self._calls.append("index")
        return 2

    def __float__(self):
        self._calls.append("float")
        return 0.5

    def __bool__(self):
        self._calls.append("bool")
        return True

    def __eq__(self, other):
        self._calls.append("eq")
        return False

    def __hash__(self):
        self._calls.append("hash")
        return 0

    def __str__(self):
        self._calls.append("str")
        return "euclidean"

    def __repr__(self):
        self._calls.append("repr")
        return "native"

    def __iter__(self):
        self._calls.append("iter")
        raise AssertionError("Python iteration hook executed")

    def __len__(self):
        self._calls.append("len")
        return 1

    def __array__(self, *args, **kwargs):
        self._calls.append("array")
        raise AssertionError("Python input protocol executed")


def _hooked(kind, calls):
    """A value of `kind` whose every conversion hook records its call (old test_boundary_hooks_refused.py
    `_hooked_scalar`, test_boundary_parameter_admission.py's integer-subclass seed)."""
    def forbidden(self, *args, **kwargs):
        calls.append(kind)
        raise AssertionError("Python scalar hook executed")

    hooks = dict.fromkeys(("__int__", "__index__", "__float__", "__gt__", "__lt__", "__eq__", "__hash__", "__repr__",
                           "__str__", "__and__", "__bool__"), forbidden)
    hooks["__class__"] = property(forbidden)
    if kind == "metaclass":
        meta = type("HookedMeta", (type,), {"__name__": property(forbidden)})
        return meta("HookedObject", (), hooks)()
    if kind == "object_array":
        value = np.empty((), dtype=object)
        value[()] = type("HookedObject", (), hooks)()
        return value
    base, plain = {"object": (object, None), "int": (int, 2), "float": (float, 0.01), "str": (str, "array"),
                   "np_str": (np.str_, "array")}[kind]
    cls = type("HookedScalar", (base,), hooks)
    return cls() if base is object else cls(plain)


class _ForeignEstimator:
    """Not a Mojolearn estimator: every method records its call (old test_boundary_hooks_refused.py)."""

    def __init__(self):
        self.calls = []

    def get_params(self, deep=True):
        self.calls.append("get_params")
        return {}

    def fit(self, X, y=None):
        self.calls.append("fit")
        return self

    def predict(self, X):
        self.calls.append("predict")
        return []


class _Iterable:
    """A caller's iterable whose __iter__ / __len__ record their calls (old test_boundary_hooks_refused.py
    affinity preference, test_boundary_parameter_admission.py tokenizer input)."""

    def __init__(self, calls):
        self.calls = calls

    def __iter__(self):
        self.calls.append("iter")
        return iter([0, 1, 2])

    def __len__(self):
        self.calls.append("len")
        return 3


class _BufferHook:
    """A Python `__buffer__` (PEP 688) that must never be asked (old test_boundary_exceptions_sessions.py)."""

    def __init__(self, calls):
        self.calls = calls

    def __buffer__(self, flags):
        self.calls.append("buffer")
        return memoryview(pyarray("f", [0.0]))


# ---- A. mojolearn.Array, the package's own container (old test_boundary_array.py; test_boundary_returned_objects.py
# Array cases; test_boundary_parameter_admission.py from_list; test_runtime.py described dtype; test_device_arrays.py
# DLPack export). Its reductions and astype are the core's functions array_reduce / array_astype and its DLPack /
# Arrow export the core's mojolearn_dlpack_lend / mojolearn_arrow_lend: the stand-in answers none of them, so each is
# checked to REACH the core (its refusal names the function); the values are the function cases'
# (member_cases_w260.json array_reduce_*, array_astype_*).

def test_array_empty_arrays_convert_and_numpy_writes_through():
    nonempty = ml.Array.from_list([0, 0], "<i8")
    exported = np.asarray(nonempty)
    assert exported.__array_interface__["data"][0] == nonempty.address
    exported[0] = 7
    assert nonempty[0] == 7
    for dtype in ("<i8", "<i4", "<f4", "<f8", "<f2"):
        for shape in ((0,), (0, 3), (2, 0)):
            value = ml.Array.from_buffer(np.zeros(shape, dtype=dtype))
            assert value.__array_interface__["data"][0] != 0
            got = np.asarray(value)
            assert got.shape == shape and got.dtype == np.dtype(dtype)
            assert got.size == 0 and got.tobytes() == b""


def test_array_interface_is_zero_copy():
    a = ml.Array.from_list([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], "<f4")
    v = np.asarray(a)
    assert v.dtype == np.float32 and v.shape == (3, 2)
    assert v.__array_interface__["data"][0] == a.__array_interface__["data"][0]
    v[1, 1] = 7.5
    assert a[1, 1] == 7.5, "a write through the NumPy view lands in the Array"
    assert a.tolist() == [[0.0, 0.0], [0.0, 7.5], [0.0, 0.0]]
    addr0 = a.address
    for _ in range(3):
        _ = a.reshape((6,))
        _ = a.astype("<f4")  # (the same dtype: a copy, no core call)
    assert a.address == addr0


def test_array_from_buffer_is_a_view_and_a_strided_buffer_is_copied_by_the_core():
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    a = ml.Array.from_buffer(x)
    assert a.shape == (3, 4) and a.dtype == "<f4"
    assert a.address == x.ctypes.data
    x[2, 3] = -1.0
    assert a[2, 3] == -1.0
    # a strided buffer is copied once into C order BY THE CORE (mojolearn_array_contiguous; the copy itself is the
    # native check src/checks/native_tests/adapters_dedup_check.mojo test_array_contiguous_copies_any_layout): the
    # stand-in answers no copy, so its refusal naming the function shows that the package walked no stride itself
    with pytest.raises(NotImplementedError, match="mojolearn_array_contiguous"):
        ml.Array.from_buffer(x[:, ::2])


def test_array_from_buffer_keeps_its_storage_and_a_subclass():
    class Passive(ml.Array):
        pass

    storage = pyarray("i", [3, -7, 12])
    result = Passive.from_buffer(storage)
    assert type(result) is Passive
    assert result.shape == (3,) and result.ndim == 1 and result.size == 3
    assert result.tolist() == [3, -7, 12]
    storage[1] = 23  # a view: a write to the storage is seen through the Array
    assert result.tolist() == [3, 23, 12]
    expected = pyarray("i", [3, 23, 12]).tobytes()
    del storage
    gc.collect()
    assert result.tobytes() == expected  # the Array keeps its storage alive


def test_array_surface():
    a = ml.Array.from_list([[1, 2, 3], [4, 5, 6]], "<i4")
    assert a.ndim == 2 and a.size == 6 and a.shape == (2, 3)
    assert len(a) == 2
    assert a[1, 2] == 6 and a[-1, -1] == 6
    assert a.reshape((3, 2)).tolist() == [[1, 2], [3, 4], [5, 6]]
    assert a.reshape(-1).tolist() == [1, 2, 3, 4, 5, 6] and a.ravel().shape == (6,)
    assert a.reshape((3, -1)).__array_interface__["data"][0] == a.__array_interface__["data"][0]
    assert a.tobytes() == struct.pack("<6i", 1, 2, 3, 4, 5, 6)
    c = a.copy()
    assert c.tobytes() == a.tobytes() and c.address != a.address
    f = ml.Array.from_list([1.0, -2.0, 0.5], "<f2")
    assert f.tolist() == [1.0, -2.0, 0.5] and f.tobytes() == struct.pack("<3e", 1.0, -2.0, 0.5)
    assert np.asarray(f).dtype == np.float16 and np.asarray(f).tolist() == [1.0, -2.0, 0.5]
    with pytest.raises(IndexError):
        ml.Array.from_list([1, 2, 3], "<i4")[5]
    # the reductions are the core's function array_reduce (their values: the function cases); a conversion to another
    # dtype is the core's array_astype, whose answer the stand-in sizes as the array's elements in the dtype asked
    # (src/capi/tests/stand_in/canned.json "sized_answers"; any values)
    for reduce in (a.min, a.max, a.sum, a.argmax):
        with pytest.raises(NotImplementedError, match="array_reduce"):
            reduce()
    b = a.astype("<f8")
    assert last_call().startswith("function array_astype") and "shape=6" in line(last_call(), "array a")
    assert b.dtype == "<f8" and b.size == 6 and len(b.tobytes()) == 48
    assert a.astype("int32").dtype == "<i4"  # a spelling of its own dtype: a copy, no core call
    with pytest.raises(TypeError):
        a.astype("complex64")  # refused here: no Array dtype


def test_array_pickles_and_compares():
    a = ml.Array.from_list([[1.5, -2.0], [0.25, 4.0]], "<f8")
    b = pickle.loads(pickle.dumps(a))
    assert type(b) is ml.Array and b.shape == (2, 2) and b.tobytes() == a.tobytes()
    assert b.address != a.address
    assert b == a and not (b == ml.Array.from_list([[1.5, -2.0], [0.25, 4.5]], "<f8"))


def test_array_made_from_a_shape_is_zero_filled():
    # (old test_boundary_returned_objects.py: old _array.py:240 `Array(shape, dtype="<f4")`)
    a = ml.Array((2, 3))
    assert a.shape == (2, 3) and a.dtype == "<f4" and a.tolist() == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    b = ml.Array(4, "<i4")
    assert b.shape == (4,) and b.dtype == "<i4" and b.tolist() == [0, 0, 0, 0]


def test_array_layout_attributes():
    a = ml.Array((2, 3), "<f8")
    assert (a.itemsize, a.nbytes, a.strides, a.order) == (8, 48, (24, 8), "C")
    assert a.flags == {"C_CONTIGUOUS": True, "F_CONTIGUOUS": False, "WRITEABLE": True}
    assert ml.Array(5).flags["F_CONTIGUOUS"] is True


def test_array_truth_is_its_one_elements():
    assert bool(ml.Array.from_list([0.0], "<f4")) is False
    assert bool(ml.Array.from_list([2.0], "<f4")) is True
    with pytest.raises(ValueError):
        bool(ml.Array.from_list([1.0, 2.0], "<f4"))


def test_array_from_list_rounds_each_double_once():
    # (old test_boundary_parameter_admission.py test_array_from_list_rounds_each_double_once)
    values = [0.1, 1.0 + 2.0 ** -24, 1e-45, 3]  # a tie, a subnormal, an int
    assert ml.Array.from_list(values, "<f4").tobytes() == pyarray("f", values).tobytes()


def test_array_from_list_takes_an_array_or_a_buffer_as_its_row():
    # (2026-12-16, lane w407a) `lm.generate(Array.from_list([tok.encode(text)], "<i4"), 8)` works as written whether
    # encode answers Python's list (it does) or an Array: a nested Array, NumPy array, array.array, memoryview or
    # bytes is its row, with the same dtype rules (a float into an integer dtype and an integer out of range refused)
    ids = [50256, 3, 0]
    want = ml.Array.from_list([ids], "<i4")
    assert want.shape == (1, 3)
    for row in (ml.Array.from_list(ids, "<i8"), np.array(ids, dtype=np.int64), pyarray("q", ids),
                memoryview(pyarray("q", ids))):
        got = ml.Array.from_list([row], "<i4")
        assert got.shape == (1, 3) and got.tobytes() == want.tobytes()
    assert ml.Array.from_list([b"\x01\x02"], "|u1").tolist() == [[1, 2]]
    assert ml.Array.from_list([ml.Array.from_list([1, 2], "<i4"), [3, 4]], "<i8").tolist() == [[1, 2], [3, 4]]
    with pytest.raises((TypeError, ValueError, OverflowError)):
        ml.Array.from_list([ml.Array.from_list([1.5, 2.0], "<f8")], "<i4")
    with pytest.raises((TypeError, ValueError, OverflowError)):
        ml.Array.from_list([np.array([2 ** 40], dtype=np.int64)], "<i4")
    with pytest.raises(ValueError):
        ml.Array.from_list([ml.Array.from_list([1, 2], "<i4"), [3]], "<i4")


def test_array_from_list_shapes_and_refusals_are_the_cores():
    # lane w711 (mojolearn_array_nested): the runtime reads the lists' counts and the numbers; the shape, the refusal of
    # lists that are not rectangular and every conversion are the core's
    for nested, shape in (([], (0,)), ([[], []], (2, 0)), (3, ()), ([[[1, 2]], [[3, 4]]], (2, 1, 2)),
                          ((1.5, 2), (2,)), ([True, False], (2,))):
        a = ml.Array.from_list(nested, "<f4")
        assert a.shape == shape and a.dtype == "<f4", (nested, a.shape)
    assert ml.Array.from_list([2 ** 53 + 1, 7], "<i8").tolist() == [2 ** 53 + 1, 7]  # (exact: never through a float)
    assert ml.Array.from_list([2 ** 64 - 1, 7], "<u8").tolist() == [2 ** 64 - 1, 7]
    assert ml.Array.from_list([2 ** 70, -1], "<f8").tolist() == [2.0 ** 70, -1.0]
    assert ml.Array.from_list([65504.0, 2.0 ** -24, 1 / 3], "<f2").tobytes() == struct.pack("<3e", 65504, 2.0 ** -24, 1 / 3)
    for nested in ([[1, 2], [3]], [[1], 2], [1, [2]], [[[1], [2]], [[3]]]):
        with pytest.raises(ValueError, match="not rectangular"):
            ml.Array.from_list(nested, "<f8")
    for values, dtype, error in (([1.5], "<i4", TypeError), ([300], "|u1", OverflowError), ([-1], "<u4", OverflowError),
                                 ([1e6], "<f2", OverflowError), ([2 ** 70], "<i8", OverflowError),
                                 ([2 ** 63], "<i8", OverflowError), (["a"], "<f8", TypeError)):
        with pytest.raises(error):
            ml.Array.from_list(values, dtype)


def test_a_tokenizers_ids_are_answered_as_pythons_list():
    # (2026-12-16, lane w407a) the methods the manifest marks "python_result" "list" / "lists" / "bytes_list" answer
    # Python's list, as 0.9.0 did: `tok.encode(x) == [1, 2]` is a plain comparison
    assert gen._M_Tokenizer_encode.python_list == "list"
    assert gen._M_Tokenizer_encode_bytes.python_list == "list"
    assert gen._M_Tokenizer_pretokenize.python_list == "bytes_list"
    assert gen._M_BpeTokenizer_encode.python_list == "list"
    assert gen._M_BpeTokenizer_encode_bytes.python_list == "list"
    assert gen._M_BpeTokenizer_encode_batch.python_list == "lists"
    ids = rt._python_list("list", {"ids": ml.Array.from_list([1, 2], "<i8")}, ("ids",))
    assert ids == [1, 2] and type(ids) is list and all(type(i) is int for i in ids)
    batch = rt._python_list("lists", {"ids": np.array([5, 6, 7], dtype=np.int32),
                                      "counts": np.array([2, 0, 1], dtype=np.int64)}, ("ids", "counts"))
    assert batch == [[5, 6], [], [7]]
    pieces = rt._python_list("bytes_list", {"bytes": np.frombuffer(b"the cat", dtype=np.uint8),
                                            "offsets": np.array([0, 3, 7], dtype=np.int64)}, ("bytes",))
    assert pieces == [b"the", b" cat"]
    assert rt._python_list("list", {}, ("ids",)) is None


def test_array_is_described_in_the_dtype_it_was_made():
    # (old test_runtime.py test_an_array_is_described_in_the_dtype_it_was_made)
    u16 = rt.Array.from_buffer(pyarray("H", [1, 2, 3, 4]))
    assert rt._descriptor(rt._strided_in(u16, "a")).dtype == rt._W["DTYPE_U16"]
    bf16 = rt.Array(bytearray(8), "<u2", (2, 2), True)
    for a in (bf16, bf16.copy(), bf16.reshape(4), pickle.loads(pickle.dumps(bf16)), rt._rows_part(bf16, 1, 1)):
        assert rt._descriptor(rt._strided_in(a, "a")).dtype == rt.DTYPE_BF16
    assert u16.reshape(2, 2) != bf16
    labels = rt.Array(bytearray(6), "<u2", (3,))
    assert rt._descriptor(rt._strided_in(labels, "a")).dtype == rt._W["DTYPE_U16"]


def test_array_real_and_imag():
    # Array.real / Array.imag are the Python adapter's own (an Array is always real: no core entry, no call is made).
    # real is the Array itself; imag is a new Array of zeros in the same dtype and shape, with its own memory.
    a = ml.Array.from_list([[1.5, -2.0, 0.25], [3.0, 4.0, -0.5]], "<f8")
    assert a.real is a
    b = a.imag
    assert type(b) is ml.Array and b is not a and b.address != a.address
    assert (b.shape, b.dtype) == ((2, 3), "<f8") and b.tolist() == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    np.asarray(b)[0, 0] = 9.0  # its own memory: a write to imag (through a NumPy view) does not reach the Array
    assert a.tolist() == [[1.5, -2.0, 0.25], [3.0, 4.0, -0.5]]
    i = ml.Array.from_list([7, -8], "<i4").imag
    assert (i.shape, i.dtype, i.tolist()) == ((2,), "<i4", [0, 0])
    e = ml.Array.from_list([], "<f4").imag
    assert (e.shape, e.size, e.tolist()) == ((0,), 0, [])
    bf16 = rt.Array(bytearray(8), "<u2", (2, 2), True)
    assert rt._descriptor(rt._strided_in(bf16.imag, "a")).dtype == rt.DTYPE_BF16  # zeros of bfloat16 stay bfloat16


def lends():
    r = call("stub.lends", result_object=True)
    return int(r.lent), int(r.released)


def test_array_dlpack_export_is_the_cores_and_refuses_what_it_cannot_lend():
    # (old test_device_arrays.py test_an_array_exports_dlpack_without_a_copy: the capsule is made by the library,
    # mojolearn_dlpack_lend, over the Array's own bytes, and released once when its consumer lets it go; what the core
    # writes into it is the native check src/checks/native_tests/interchange_check.mojo; here what the Array refuses in
    # Python, that numpy reads the capsule as a view of the Array's memory, and that the lend is released exactly once)
    import gc
    a = rt.Array(bytearray(np.arange(6, dtype=np.float32).tobytes()), "<f4", (2, 3))
    assert a.__dlpack_device__() == (1, 0)
    with pytest.raises(BufferError):
        a.__dlpack__(copy=True)
    with pytest.raises(BufferError):
        a.__dlpack__(stream=1)
    with pytest.raises(BufferError):
        a.__dlpack__(dl_device=(2, 0))
    gc.collect()
    lent, released = lends()
    view = np.from_dlpack(a)
    assert view.shape == (2, 3) and view.dtype == np.float32
    assert view.__array_interface__["data"][0] == a.address  # the Array's own memory
    assert view.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert lends() == (lent + 1, released)  # (held while numpy's array lives)
    del view
    gc.collect()
    assert lends() == (lent + 1, released + 1)  # released once, by numpy's deleter
    capsule = a.__dlpack__()  # never consumed: its destructor calls the deleter, once
    del capsule
    gc.collect()
    assert lends() == (lent + 2, released + 2)


def test_a_lent_cpu_dlpack_tensor_goes_in_as_itself_and_its_deleter_runs_once():
    # lane w691a (the lend every language has: R dlpack_lend, Lean DLPackTensor.lend, Mojo dlpack_lend, ...):
    # ml.dlpack_lend makes a kDLCPU tensor over a NumPy array's own memory (mojolearn_dlpack_lend, no copy); given to a
    # function as itself (the direct form), the stand-in describes it as the core does and records the host array's
    # elements; close() calls the deleter once (stub.lends: one lent, one released) and lets the array go; a second
    # close() does nothing; a closed tensor and a tensor given where a value is copied are refused in words
    import gc
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    host = line(call("stub.echo", (("a", x),)), "array a")
    gc.collect()
    lent, released = lends()
    t = ml.dlpack_lend(x)
    assert type(t) is ml.DLPackTensor and t.shape == (2, 2)
    dl = line(call("stub.echo", (("a", t),)), "array a")
    assert dl.startswith("array a layout=dlpack") and "dtype=F64" in dl and "shape=2x2" in dl, dl
    assert "dtype=F64" in host and "shape=2x2" in host, host
    assert lends() == (lent + 1, released)  # (held while the owner lives)
    with pytest.raises(TypeError, match="where an array argument goes"):
        rt._array_in(t, "alpha", False)  # (a named value: its value is copied)
    t.close()
    assert lends() == (lent + 1, released + 1)  # the deleter, once
    t.close()
    assert lends() == (lent + 1, released + 1)  # a second close does nothing
    with pytest.raises(ValueError, match="was closed"):
        call("stub.echo", (("a", t),))
    with pytest.raises(TypeError):
        ml.DLPackTensor()  # (made by dlpack_lend only)
    with ml.dlpack_lend([1.0, 2.0, 3.0], versioned=True) as v:  # a list laid out once by NumPy, kept by the lend
        assert "versioned=1" in line(call("stub.echo", (("a", v),)), "array a")
    assert lends() == (lent + 2, released + 2)  # (the with block closed it)


def test_an_array_exports_the_arrow_pycapsule_interface():
    # (old test_device_arrays.py test_an_array_exports_the_arrow_pycapsule_interface: mojolearn_arrow_lend fills the
    # Arrow structs over the Array's own bytes; pyarrow is in the test environment, a missing one fails here)
    import gc
    import pyarrow as pa
    gc.collect()
    lent, released = lends()
    a = rt.Array(bytearray(np.arange(4, dtype=np.float64).tobytes()), "<f8", (4,))
    got = pa.array(a)
    assert got.type == pa.float64() and got.to_pylist() == [0.0, 1.0, 2.0, 3.0]
    m = rt.Array(bytearray(np.arange(6, dtype=np.int32).tobytes()), "<i4", (3, 2))
    rows = pa.array(m)
    assert rows.type == pa.list_(pa.int32(), 2) and rows.to_pylist() == [[0, 1], [2, 3], [4, 5]]
    assert lends()[0] == lent + 2
    del got, rows
    gc.collect()
    assert lends() == (lent + 2, released + 2)  # each lend released once, when pyarrow let its structs go
    with pytest.raises(ValueError, match="rank 3"):
        rt.Array(bytearray(32), "<f4", (2, 2, 2)).__arrow_c_array__()


# ---- B. exceptions (old test_boundary_exceptions_sessions.py, test_runtime.py test_error_kinds_keep_the_core_text,
# test_importers_boundary.py's UnsupportedModel and FileNotFoundError): a refusal's class word is the Python class,
# its text the core's

def test_the_exception_text_rules_of_the_adapter():
    e = rt._exception("KeyError: no such key 'x'")
    assert isinstance(e, KeyError) and str(e) == "no such key 'x'"
    e = rt._exception("LinAlgError: the matrix is singular")
    # lane w641a (T14): SciPy's and NumPy's class (numpy.linalg.LinAlgError, a ValueError), in linalg too
    assert isinstance(e, ml.linalg.LinAlgError) and isinstance(e, ValueError) and str(e) == "the matrix is singular"
    if rt._np is not None:
        assert ml.linalg.LinAlgError is rt._np.linalg.LinAlgError
    assert ml.core_text(e) == "LinAlgError: the matrix is singular"
    e = rt._exception(rt._Refusal("ValueError", "bad file", "ValueError: bad file",
                                  "ValueError: bad file\n@source: /tmp/m.onnx", {"source": "/tmp/m.onnx"}))
    assert isinstance(e, ValueError) and str(e) == "bad file" and e.source == "/tmp/m.onnx"
    assert ml.core_text(e) == "ValueError: bad file\n@source: /tmp/m.onnx"
    words = "2 nodes of m.onnx cannot be imported:\n  n1 (Foo): no rule\n  n2: no shape"
    e = rt._exception(rt._Refusal("UnsupportedModel", words, "UnsupportedModel: " + words, "UnsupportedModel: " + words,
                                  {}, (("n1", "Foo", "no rule"), ("n2", None, "no shape"))))
    assert isinstance(e, rt.UnsupportedModel) and isinstance(e, ValueError)
    assert e.problems == (("n1", "Foo", "no rule"), ("n2", None, "no shape"))
    assert str(e) == words


def test_error_kinds_keep_the_core_text():
    e = rt._exception("ValueError: n_clusters=0 should be >= 1")
    assert type(e) is ValueError
    assert str(e) == "n_clusters=0 should be >= 1"
    assert rt.core_text(e) == "ValueError: n_clusters=0 should be >= 1"
    e = rt._exception("KeyError: 'no_such'")
    assert isinstance(e, KeyError) and str(e) == "'no_such'"
    e = rt._exception("NotFittedError: This KMeans instance is not fitted yet.")
    assert isinstance(e, ml.NotFittedError) and isinstance(e, AttributeError) and isinstance(e, ValueError)
    e = rt._exception("HostIForestKernelError: a word Python has no class for")
    assert isinstance(e, ml.MojolearnError) and e.kind == "HostIForestKernelError"
    assert isinstance(rt._exception("no class word at all"), ml.MojolearnError)
    e = rt._exception("FileNotFoundError: no file /tmp/does_not_exist.onnx")
    assert isinstance(e, FileNotFoundError)


@pytest.mark.parametrize("cls, words", [
    (AttributeError, "'KMeans' object has no attribute 'inertia_': this fit does not keep it"),
    (ValueError, "the output buffer has shape (1, 1), the answer has shape (2, 1)"),
    (TypeError, "TotalCountNormalizer.fit() got an unexpected keyword argument 'sample_weight'"),
    (ml.NotFittedError, "This EmpiricalCovariance instance is not fitted yet. Call 'fit' with appropriate arguments "
                        "before using this estimator."),
    (NotImplementedError, "eval_set's fourth item, eval_subgroup_id, is read by the PFound metric only: pass "
                          "eval_metric='PFound', or eval_set=(X_eval, y_eval, eval_group_id)"),
    (ValueError, "No fits were performed. Was the CV iterator empty? Were there no candidates?")])
def test_what_a_user_reads_of_a_refused_value(cls, words):
    """The core's sentence for a value the user gave (its words are the core's native checks'): raised as the class it
    names, the sentence unchanged, with no name of the C library in it."""
    e = rt._exception("%s: %s" % (cls.__name__, words))
    assert type(e) is cls or isinstance(e, cls)
    assert str(e) == words and "C API" not in str(e) and "mojolearn_member" not in str(e)


def test_not_fitted_is_a_value_error_and_an_attribute_error():
    assert issubclass(ml.NotFittedError, ValueError) and issubclass(ml.NotFittedError, AttributeError)
    from mojolearn_capi.exceptions import NotFittedError
    assert NotFittedError is ml.NotFittedError


def test_a_refusal_with_problems_is_unsupported_model_with_its_tuple():
    # (old test_importers_boundary.py: the ONNX reader's refusal is UnsupportedModel, a ValueError, whose `problems` is
    # a tuple of (name, op or None, reason) in order; the reader's words are the native check
    # src/checks/native_tests/onnx_reader.mojo)
    with pytest.raises(rt.UnsupportedModel) as e:
        call("stub.refuse", values=(("kind", "UnsupportedModel"), ("problems", True)))
    assert isinstance(e.value, ValueError)
    assert e.value.problems == (("alpha", ">", "must be > 0"), ("beta", None, "is not a number"))


def test_a_closed_estimator_refuses_in_the_cores_words():
    # (old test_boundary_exceptions_sessions.py test_a_core_refusal_is_read_in_its_parts; test_runtime.py
    # test_close_is_idempotent_and_a_closed_estimator_refuses)
    m = ml.Ridge()
    m.close()
    assert m._handle == 0
    m.close()  # twice: nothing to free
    with pytest.raises(RuntimeError, match="has been closed") as info:
        m.fit(_FX, _FY)
    assert ml.core_text(info.value) == "%s: %s" % (type(info.value).__name__, info.value)
    assert "closed" in str(info.value)
    with ml.KMeans(n_clusters=2) as k:
        k.fit(_FX)
    assert k._handle == 0


# ---- the autograd Session and gradcheck (old test_boundary_exceptions_sessions.py): the stand-in answers the Session's
# own methods by storage (an id per call, minted per session, kept with the shape of the array it was made from; numpy
# float32 zeros of that shape; the optimizer's state canned {"step": 1}; an id never minted refused in the core's
# words). What an optimizer step and a schedule compute is the native check src/checks/native_tests/ops_optimizer.mojo
# (`_check_state`, `_schedule`, the step count); which input gradcheck names, parity_a_gradcheck_check.mojo
# `run_difference_unit` (the same two rules)

_SESSION_OPTIMIZERS = {
    "sgd_step_schedule": ("sgd", dict(lr=0.05, schedule="step", step_size=2, gamma=0.5)),
    "sgd_nesterov": ("sgd", dict(lr=0.05, momentum=0.9, nesterov=True, weight_decay=0.01)),
    "adam": ("adam", dict(lr=0.01)),
    "adam_exponential": ("adam", dict(lr=0.02, schedule="exponential", gamma=0.9, weight_decay=0.001)),
    "adamw": ("adamw", dict(lr=0.01, weight_decay=0.05, beta1=0.8, beta2=0.99)),
}


def _session_tensors(s):
    w = s.tensor(np.array([[0.25, -0.125], [0.5, 0.25]], dtype=np.float32), requires_grad=True)
    x = s.tensor(np.array([[1.0, 0.5], [-0.5, 1.0]], dtype=np.float32))
    y = s.tensor(np.zeros((2, 2), dtype=np.float32))
    return w, x, y


def test_learning_rate_is_a_python_float_before_and_after_a_scheduler_step():
    with ml.ops.Session(record=True) as s:
        opt = s.optimizer("sgd", lr=0.1, schedule="step", step_size=2, gamma=0.5)
        assert "kind=TEXT text=sgd" in last_call() and "kind=TEXT text=step" in last_call()
        rate = s.learning_rate(opt)
        assert type(rate) is float and rate == 0.05  # (the stand-in's canned rate)
        s.scheduler_step(opt)
        assert type(s.learning_rate(opt)) is float


@pytest.mark.parametrize("case", sorted(_SESSION_OPTIMIZERS))
def test_optimizer_ids_arrays_and_state_are_python_objects(case):
    kind, options = _SESSION_OPTIMIZERS[case]
    with ml.ops.Session(record=True) as s:
        w, x, y = _session_tensors(s)
        opt = s.optimizer(kind, **options)
        assert type(opt) is int and type(w) is int and len({w, x, y, opt}) == 4
        assert "kind=TEXT text=" + kind in last_call()
        s.backward(s.mse_loss(s.matmul(x, w), y))
        s.step(opt, [w])
        result = s.numpy(w)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32 and result.shape == (2, 2)  # the shape w was made from
        assert s.numpy(s.tensor(np.zeros((2, 3, 4), np.float32))).shape == (2, 3, 4)
        state = s.optimizer_state(opt, w)
        assert type(state) is dict and type(state["step"]) is int
        assert state["step"] == 1


# ---- AN ADMIT METHOD'S CONDITIONAL OUTPUT (the schema's "when": lstm's / gru's `state` exists only under
# return_state=True). The stub's lstm answers as the core does when the condition fails (the RESULT marks the state 0 in
# "@present"): the adapter answers the output alone, as PyTorch's form; was (output, None). The stub's gru answers as the
# core does when it holds (the state's ids, no "@present"): the pair

def test_an_admit_output_marked_absent_is_left_out_and_a_present_one_is_kept():
    with ml.ops.Session(record=True) as s:
        w, x, y = _session_tensors(s)
        alone = s.lstm(x, w, w, w, w)
        assert type(alone) is int, alone  # the output's id alone: no tuple, no None in the state's place
        pair = s.gru(x, w, w, w, w, return_state=True)
        assert type(pair) is tuple and len(pair) == 2, pair
        assert type(pair[0]) is int and pair[1] == [7] and type(pair[1][0]) is int, pair


def test_a_text_streams_read_answers_its_text():
    # the core answers a stream's read under the name the schema declares, `value` (one TEXT value for a text stream, the
    # int32 ids for an id stream); it answered `text` or `ids`, which no adapter reads, and Python's read returned None
    said = gen.GenerationStream().read(3)
    assert type(said) is str and said == "b a b"
    assert "integer=3" in last_call()
    declared = [spec[0] for spec in gen._M_GenerationStream_read.out_specs]
    assert declared == ["value"] == list(gen._M_GenerationStream_read.outputs)
    # the member writes no other name (the source the library is built from)
    member = Path(__file__).resolve().parents[2] / "src" / "transformer" / "causal_member.mojo"
    read = member.read_text().split("    if query == LM_S_READ:", 1)[1].split("    if query == LM_S_STATE_DICT:", 1)[0]
    ids = member.read_text().split("\ndef lm_causal_stream_ids(", 1)[1].split("\ndef ", 1)[0]
    assert 'String("value")' in read and 'String("text")' not in read
    assert '_words_field(String("value")' in ids


def test_an_exported_parameter_outlives_its_session():
    with ml.ops.Session(record=True) as s:
        w, x, y = _session_tensors(s)
        opt = s.optimizer("adam", lr=0.01)
        s.backward(s.mse_loss(s.matmul(x, w), y))
        s.step(opt, [w])
        held = s.numpy(w)
        want = held.tobytes()
    gc.collect()
    assert held.tobytes() == want and held.shape == (2, 2)  # (the package's own array: the RESULT it came in is freed)


def test_session_tensors_are_pytorch_like_tensors_of_one_call_each():
    # lane w640 (S7): a session's tensor answer is an ops.Tensor, still its int handle (every session method takes it),
    # whose operators and methods are each one call of the session's own method
    with ml.ops.Session(record=True) as s:
        w, x, y = _session_tensors(s)
        assert isinstance(x, ml.ops.Tensor) and isinstance(x, int)
        h = x @ w
        assert isinstance(h, ml.ops.Tensor)
        record = last_call()
        assert "integer=%d" % int(x) in line(record, "value input") and "integer=%d" % int(w) in line(record, "value other")
        z = h + y
        assert isinstance(z, ml.ops.Tensor) and "integer=%d" % int(y) in line(last_call(), "value other")
        _ = z * 2  # the product with a constant: one call
        assert "integer=%d" % int(z) in line(last_call(), "value input") and line(last_call(), "value factor")
        loss = z.relu().mean()
        loss.backward()
        assert "integer=%d" % int(loss) in line(last_call(), "value loss")
        assert s.numpy(w).shape == (2, 2)  # a tensor is the handle the session's methods take
        _ = w.grad
        assert "integer=%d" % int(w) in line(last_call(), "value h")
        _ = x[0]  # slice(0, 1) on axis 0, then squeeze(axis 0)
        assert "integer=0" in line(last_call(), "value axis")


@pytest.mark.parametrize("shape, constant", [((), [1]), ((4,), [1]), ((4, 3), [1, 1]), ((4, 3, 2), [1, 1, 1])])
def test_a_number_beside_a_tensor_is_a_constant_of_its_rank(monkeypatch, shape, constant):
    # lane w1451: on either side of an operator, so that the answer has the tensor's own shape; beside a 0-dim tensor it is
    # the sum of a constant of one element, 0-dim too
    made, asked = [], []
    Session = ml.ops.Session
    full, whole, less, div = Session.full, Session.sum, Session.less, Session.div
    monkeypatch.setattr(Session, "shape", lambda self, h: shape)
    monkeypatch.setattr(Session, "full", lambda self, dims, value: made.append((dims, value)) or full(self, dims, value))
    monkeypatch.setattr(Session, "sum", lambda self, h: asked.append("sum") or whole(self, h))
    monkeypatch.setattr(Session, "less", lambda self, a, b: asked.append("less") or less(self, a, b))
    monkeypatch.setattr(Session, "div", lambda self, a, b, **k: asked.append(("div", k)) or div(self, a, b, **k))
    with Session() as s:
        x = s.tensor(np.ones(2, np.float32))
        for answer in (x + 2.0, 2.0 - x, x < 2.0, 2.0 > x, x // 2.0, 2.0 ** x):
            assert isinstance(answer, ml.ops.Tensor)
        assert made == [(constant, 2.0)] * 6
        sums = [] if shape else ["sum"]
        assert asked == sums * 2 + sums + ["less"] + sums + ["less"] + sums + [("div", {"rounding_mode": "floor"})] + sums
        _ = x * 2.0, 2.0 * x, np.float64(2.0) * x, x ** 2.0
        assert len(made) == 6  # (a product with a constant and a constant power need none)
        for refused in (lambda: x @ 2.0, lambda: 2.0 @ x, lambda: x % 2.0):
            with pytest.raises(TypeError):
                refused()


def test_a_session_refuses_an_id_it_never_made_in_the_cores_words():
    with ml.ops.Session() as s:
        with pytest.raises(ValueError, match="handle 99 is not a live tensor of this session"):
            s.numpy(99)
        assert "integer=99" in last_call()


def test_a_session_calls_a_function_as_its_reference_writes_it(monkeypatch):
    # lane w885: the path, the positional values and the named ones reach the session's one method as they were written;
    # a module's own function given a tensor makes the same call
    calls = []

    def called(self, function, positional=None, arguments=None, inputs=None, *arrays):
        texts = [None if v is None else [t.decode() for t in v.texts] for v in (positional, arguments)]
        calls.append((function, positional, arguments, texts))
        return ["the answer"], ["result"], 1, [""], 0

    monkeypatch.setattr(ml.ops.Session, "_function", called)
    with ml.ops.Session() as s:
        x = s.tensor(np.ones(4, np.float32))
        assert s.fft.rfft(x) == "the answer"
        assert s.stats.norm.logpdf(x, 0.0, scale=2.0) == "the answer"
        assert s.median(x) == "the answer"
        assert ml.fft.rfft(x, n=2) == "the answer"
    assert [c[0] for c in calls] == ["fft.rfft", "stats.norm.logpdf", "median", "fft.rfft"]
    assert calls[0][1].words[2:4] == [rt._TREE_TENSOR, int(x)] and calls[0][2] is None
    assert calls[1][1].numbers[1:] == [0.0, 0.0] and calls[1][3][1] == ["", "scale", ""]
    assert calls[1][2].numbers[2] == 2.0
    assert calls[3][1] is None and calls[3][3][1] == ["", "x", "", "n", ""] and calls[3][2].words[9] == 2


def test_an_object_and_an_array_in_a_sessions_function_go_in_the_calls_array_block():
    # lane w897: hess=BFGS() is the array it holds under the core's mark; every array goes in the block as it is, in its
    # own dtype and layout, its place in the arguments a TREE node (the adapter reads no value of it)
    class Strategy(rt._FittedObject):
        _stands_for = "strategy"
        _stands_with = (("censored", True), ("knots", {"held": "knots"}))  # (a value, and an array of its own)

        def __init__(self):
            self.strategy = np.array([1.0, 0.5])
            self.knots = np.array([3.0, 4.0])

    with ml.ops.Session() as s:
        x = s.tensor(np.ones(2, np.float32))
        s.optimize.minimize("rosenbrock", x, hess=Strategy(), tol=np.array([[1.5, 2.5]], np.float32))
        record = last_call()
    assert "nodes=L2,trosenbrock,#%d" % int(x) in line(record, "value positional")
    arguments = line(record, "value arguments")
    assert "thess,D3,t@held,A0,tcensored,b1,tknots,A1" in arguments and "ttol,A2" in arguments
    block = [text for text in record.splitlines() if text.startswith("array ")]
    assert len(block) == 3 and "F64" in block[0] and "sum=1.5" in block[0]
    assert "F64" in block[1] and "sum=7" in block[1]
    assert "F32" in block[2] and "shape=1x2" in block[2] and "sum=4" in block[2]


def test_a_sparse_matrix_of_the_callers_in_a_session_goes_as_its_descriptor():
    # lane w897: any object with SciPy's sparse attributes, as a single call takes it
    class Csr:
        format, shape, nnz = "csr", (2, 3), 2
        data, indices, indptr = np.array([1.5, 2.5]), np.array([0, 2]), np.array([0, 1, 2])

    with ml.ops.Session() as s:
        s.sparse.linalg.norm(Csr())
        record = last_call()
    assert "nodes=L1,A0" in line(record, "value positional")
    block = [text for text in record.splitlines() if text.startswith("array ")]
    assert len(block) == 1 and "sparse" in block[0]


def test_a_functions_answer_in_a_session_has_its_references_form():
    # one output itself; several a tuple with their names; outputs past the leading ones by name only; a sparse matrix
    # by its parts, which is given back as the mapping the core reads; an output of a class an estimator of the session
    def answer(tensors, names, leading, classes=None, state=0, model=None):
        return rt._function_answer("the session", model, tensors, names, leading, classes or [""] * len(names), state)

    assert answer([7], ["result"], 1) == 7
    peaks, heights = found = answer([1, 2], ["peaks", "peak_heights"], 2)
    assert (peaks, heights) == (1, 2) and found.peak_heights == 2
    test = answer([1, 2, 3], ["statistic", "pvalue", "df"], 2)
    assert tuple(test) == (1, 2) and test.df == 3
    tree = answer([1, 2, 3, 4], ["result.data", "result.indices", "result.indptr", "result.shape"], 4)
    assert type(tree) is ml.ops.SparseTensor and (tree.data, tree.indices, tree.indptr, tree.shape) == (1, 2, 3, 4)
    assert dict(tree) == {"@sparse": "csr", "data": 1, "indices": 2, "indptr": 3, "shape": 4}
    steps = answer([5, 6], ["named_steps.scale", "named_steps.fit"], 2, ["StandardScaler", "Ridge"])
    assert list(steps) == ["scale", "fit"] and type(steps["fit"]) is ml.ops.SessionEstimator
    assert (steps["fit"]._name, steps["fit"]._state) == ("Ridge", 6)
    ridge = steps["fit"]
    assert answer([8], ["state"], 0, ["Ridge"], 1, ridge) is ridge and ridge._state == 8
    assert answer([9, 10], ["predict", "state"], 1, ["", "Ridge"], 2, ridge) == 9 and ridge._state == 10


def test_gradcheck_error_names_the_input_and_raise_exception_false():
    # (the stand-in's GradcheckError names input 0 with its report field; which input disagrees is the native check's)
    bad = 0
    inputs = [np.ones((5, 4), np.float32), np.zeros((5, 4), np.float32)]
    with ml.ops.Session() as cap:
        a, b = cap.tensor(np.zeros((5, 4), np.float32)), cap.tensor(np.zeros((5, 4), np.float32))
        forward = cap.capture(inputs=[a, b], outputs=[a, b])
        backward = cap.capture(inputs=[a, b], outputs=[a])
        assert type(forward).__name__ == "Program" and forward._handle != backward._handle
        with pytest.raises(ml.ops.GradcheckError, match=f"for input {bad}\\n") as caught:
            ml.ops.gradcheck(forward, backward, inputs, saved=[1, 2, 3], outputs=1)
        assert isinstance(caught.value, RuntimeError)
        assert [m["input"] for m in caught.value.mismatches] == [bad]
        m = caught.value.mismatches[0]
        assert m["difference"] > m["tolerance"]
        record = last_call()
        assert record.startswith("function ops.gradcheck\n") and record.count("array inputs ") == 2
        assert "value forward kind=ESTIMATOR" in record and "value outputs kind=INT integer=1" in record
        assert ml.ops.gradcheck(forward, backward, inputs, saved=[1, 2, 3], outputs=1, raise_exception=False) is False
        assert "value raise_exception kind=BOOL number=0" in last_call()


def test_linprog_answers_an_optimize_result_dict_with_attribute_access():
    # (old test_boundary_function_results.py test_linprog_answers_an_optimize_result_dict_with_attribute_access and
    # test_optimize_results_carry_the_core_s_digests: the stand-in answers linprog's fields at the core's ranks; the
    # digest's rule, 64 hex digits of the named fields, is the native check core11_check.mojo test_digest_outputs /
    # test_digest_of_a_flag_field, the values verify's optimize.linprog lane)
    res = ml.optimize.linprog([-1.0, -2.0], A_ub=[[1.0, 1.0]], b_ub=[4.0], bounds=[(0, 3), (0, 3)])
    assert isinstance(res, dict) and type(res).__name__ == "OptimizeResult"
    assert res["x"] is res.x
    assert np.asarray(res.x).dtype == np.float64 and np.asarray(res.x).shape == (2,)
    assert type(res.nit) is int
    assert isinstance(res.message, str)
    assert res.digest_ == "0123456789abcdef" * 4 and res["digest_"] is res.digest_
    assert res.training_digest_ == "fedcba9876543210" * 4
    record = last_call()
    assert record.startswith("function optimize.linprog\n")
    for name in ("c", "A_ub", "b_ub", "bounds"):
        assert "array %s " % name in record


# ---- C. VALUES: how each Python value is laid out, and the caller's hooks never run (old
# test_boundary_hooks_refused.py, test_boundary_parameter_admission.py, test_boundary_value_forms.py,
# test_boundary_function_results.py callables, test_boundary_exceptions_sessions.py TransformerState hooks,
# test_runtime.py `_pack` cases). The core refuses an OBJECT or a CALLABLE in the parameter's words (the C program:
# src/capi/tests/smoke_w2c.h a CALLABLE n_clusters; the OBJECT refusal has no C case yet: the case runner passes no
# OBJECT value, ~/mojolearn-evidence/briefs-20261214/w260-result.md); here what is SENT.

def _echoed(value):
    return line(call("stub.echo", values=(("v", value),)), "value v")


@pytest.mark.parametrize("kind", ["function", "lambda", "builtin", "callable_object", "class"])
def test_a_callable_is_sent_as_callable_and_never_called(kind):
    calls = []

    class Kernel:
        def __call__(self, *args):
            calls.append("call")
            raise AssertionError("Python kernel called")

    value = {"function": _poison(calls), "lambda": lambda: calls.append("lambda"), "builtin": len,
             "callable_object": Kernel(), "class": _ForeignEstimator}[kind]
    got = _echoed(value)
    assert "kind=CALLABLE" in got, got
    if kind == "callable_object":
        assert "text=<Kernel object>" in got, got  # its type's name: the object's own __repr__ never runs
    assert calls == []


@pytest.mark.parametrize("kind", ["object", "int", "float", "str", "np_str", "metaclass", "object_array"])
def test_a_value_with_hooks_is_sent_as_an_object_and_never_read(kind):
    calls = []
    got = _echoed(_hooked(kind, calls))
    assert "kind=OBJECT" in got, got
    if kind in ("int", "float", "str"):
        assert "a subclass of %s" % kind in got, got
    assert calls == []


def test_a_protocol_object_a_foreign_estimator_and_a_custom_iterable_are_objects():
    calls = []
    for value in (_Protocol(calls), _ForeignEstimator(), _Iterable(calls), _BufferHook(calls)):
        assert "kind=OBJECT" in _echoed(value)
    assert calls == []


def test_a_metaclass_that_answers_module_is_never_asked():
    # (lane w703e: `_pack` read `type(value).__module__` in its pyarrow test)
    calls = []

    class Meta(type):
        @property
        def __module__(cls):
            calls.append("__module__")
            return "pyarrow.lib"

    class Posing(metaclass=Meta):
        pass

    named = rt._pack(rt._Named(), b"k", Posing(), "")
    assert named.kinds == [rt._OBJECT_KIND]
    assert calls == []


def test_delivered_arrays_are_counted_from_their_shape():
    # (lane w703e: LanguageModel(parameters=): a PyTorch tensor's `size` is a method, never its count)
    class Tensor:
        def __init__(self, *shape):
            self.shape = shape

        def size(self):
            return self.shape

        def __len__(self):
            return self.shape[0]

    counts, block = rt._delivered_block({"w": Tensor(3, 4), "b": Tensor(5), "e": Tensor(3, 0),
                                         "a": np.zeros((2, 6), dtype=np.float32), "l": [1.0, 2.0]}, "parameters")
    assert counts == {"w": 12, "b": 5, "e": 0, "a": 12, "l": 2}
    assert [name for name, _ in block] == ["w", "b", "e", "a", "l"]
    # (a block-scaled tensor, the tuple linalg.to_mxfp4 answers: two arrays under one name, never a vector of two numbers)
    codes, scales = np.zeros((8, 2), dtype=np.uint8), np.zeros((8, 1), dtype=np.uint8)
    counts, block = rt._delivered_block({"head": (codes, scales), "v": (1.0, 2.0)}, "parameters")
    assert counts == {"head": 16, "v": 2}
    assert [name for name, _ in block] == ["head", "head", "v"]
    assert block[0][1] is codes and block[1][1] is scales


def test_a_number_given_as_an_array_is_its_own_value_or_refused():
    # (lane w703e: a Python int outside int64 kept its low 64 bits: 2**64 + 5 was sent as 5)
    for number in (7, np.int64(7), np.uint8(7), 2 ** 63 - 1, -(2 ** 63)):
        found, rank, shape = rt._function_array(number, "x")
        assert (found.dtype, rank, shape) == (rt.DTYPE_I64, 0, ())
        assert ctypes.c_int64.from_address(found.addr).value == int(number)
    for number, value in ((0.5, 0.5), (np.float32(0.5), 0.5), (True, 1.0)):
        found, rank, shape = rt._function_array(number, "x")
        assert (found.dtype, rank, shape) == (rt.DTYPE_F64, 0, ())
        assert ctypes.c_double.from_address(found.addr).value == value
    for number in (2 ** 63, -(2 ** 63) - 1, 2 ** 64 + 5, np.uint64(2 ** 63)):
        with pytest.raises(OverflowError, match="x holds a value outside int64"):
            rt._function_array(number, "x")


def test_an_iterator_is_never_consumed_where_no_array_is_taken():
    # (old test_runtime.py test_iterable_array_admission; test_boundary_value_forms.py iterator preference forms)
    values = iter([1, 2, 3])
    for refused in (values, range(2 ** 100)):
        named = rt._pack(rt._Named(), b"k", refused, "")
        assert named.kinds == [rt._OBJECT_KIND]
    assert next(values) == 1
    for admitted in (values, range(2), {1: object(), 2: object()}):
        named = rt._pack(rt._Named(), b"k", admitted, "array")
        assert named.kinds == [rt._VALUE["integers"] | rt.VALUE_STRIDED] and named.integers == [2]
    for kind in (lambda: iter([0, 1, 2]), lambda: iter((0, 1, 2)), lambda: iter(range(3)), lambda: reversed([2, 1, 0]),
                 lambda: range(3), lambda: OrderedDict.fromkeys([0, 1, 2]), lambda: defaultdict(None, dict.fromkeys(
                     [0, 1, 2]))):
        named = rt._pack(rt._Named(), b"preference", kind(), "array")
        assert named.kinds == [rt._VALUE["integers"] | rt.VALUE_STRIDED] and named.integers == [3]


def test_a_dict_key_is_never_compared_through_its_hooks(monkeypatch):
    # (old test_boundary_hooks_refused.py test_a_path_class_weight_key_is_refused_without_running_its_equality: a key
    # whose hash collides with an int label, so a membership test would run its __eq__)
    key = PurePosixPath("class-weight-key")
    original_hash, original_equal = PurePosixPath.__hash__, PurePosixPath.__eq__
    calls = []

    def path_hash(self):
        return hash(1) if self is key else original_hash(self)

    def path_equal(self, other):
        if self is key:
            calls.append("eq")
            raise AssertionError("path equality executed")
        return original_equal(self, other)

    monkeypatch.setattr(PurePosixPath, "__hash__", path_hash)
    weight = {key: 0.5}
    monkeypatch.setattr(PurePosixPath, "__eq__", path_equal)
    try:
        call("stub.echo", values=(("class_weight", weight),))
    except TypeError:
        pass  # (a key the TREE cannot carry is refused here, unread)
    assert calls == []


def test_numpy_text_scalars_and_zero_dimensional_arrays_are_their_plain_values():
    # (old test_boundary_parameter_admission.py test_an_invalid_zero_dimensional_text_is_refused_without_numpy_printing
    # and test_a_zero_dimensional_array_answers_as_the_plain_value; test_boundary_value_forms.py NumPy scalar forms):
    # a 0-d array is the one value it holds, a NumPy scalar the plain number, no NumPy formatter runs
    calls = []
    with np.printoptions(formatter={"all": _poison(calls)}):
        assert "kind=TEXT" in _echoed(np.array("unsupported")) and "text=x" in _echoed(np.array("x"))
        assert "kind=TEXT" in _echoed(np.array(b"2", dtype="S")) and "text=2" in _echoed(np.array(b"2", dtype="S"))
        assert "kind=TEXT" in _echoed(np.bytes_(b"0.0001"))
        assert "kind=FLOAT" in _echoed(np.array(0.5)) and "number=0.5" in _echoed(np.array(0.5))
        assert "kind=INT" in _echoed(np.array(3)) and "integer=3" in _echoed(np.array(3))
        assert "kind=TEXT" in _echoed(np.str_("euclidean"))
    for value, plain in ((np.int64(1), "kind=INT integer=1"), (np.int32(10), "kind=INT integer=10"),
                         (np.uint32(7), "kind=INT integer=7"), (np.float32(2), "kind=FLOAT number=2 "),
                         (np.float64(0.5), "kind=FLOAT number=0.5 "), (np.longdouble(0.25), "kind=FLOAT number=0.25 "),
                         (np.bool_(True), "kind=BOOL number=1 ")):
        assert plain in _echoed(value) + " ", (value, _echoed(value))
    assert calls == []


def test_a_list_of_texts_is_one_text_column_whatever_holds_it():
    # lane w663 (task L2, native string columns): a list of str, a NumPy U / S array and an Arrow string array (its own
    # buffers, no copy; pyarrow is in the test environment, a missing one fails here) all go as ONE TEXT COLUMN
    # (offsets + bytes); a NUL inside a value is an ordinary byte (it was sent as a TREE list), an empty value an empty
    # range, multi-byte UTF-8 its bytes
    got = _echoed(["x", "y", "z"])
    # (lane w711: Python's str objects by their byte lengths, NumPy's fixed-width texts by their own cells: the offsets
    # and the encode are the core's; an Arrow array's own offsets as before, "width=")
    assert "kind=TEXT_COLUMN" in got and "count=3" in got and "form=lengths" in got and "texts=x|y|z" in got, got
    got = _echoed(["a\0b", "", "\u00e9", "c"])
    assert "kind=TEXT_COLUMN" in got and "count=4" in got and "kind=TREE" not in got, got
    got = _echoed(np.array(["p", "qq", ""]))
    assert "kind=TEXT_COLUMN" in got and "count=3" in got and "form=cells" in got and "texts=p|qq|" in got, got
    got = _echoed(np.array([b"p", b"qq"]))
    assert "kind=TEXT_COLUMN" in got and "count=2" in got and "form=cells" in got and "texts=p|qq" in got, got
    # a stepped, reversed and byte-swapped array is read where it lies, and answers what the plain one does
    names = np.array(["p", "-", "qq", "-", "r"])
    for array, texts in ((names[::2], "p|qq|r"), (names[::-2], "r|qq|p"),
                         (names[::2].astype(names.dtype.newbyteorder(">")), "p|qq|r")):
        got = _echoed(array)
        assert "count=3" in got and "texts=%s form=cells" % texts in got, got
    import pyarrow as pa
    got = _echoed(pa.array(["m", "nn", "o"]).slice(1))
    assert "kind=TEXT_COLUMN" in got and "count=2" in got and "width=4" in got and "texts=nn|o" in got, got
    got = _echoed(pa.array(["m", "nn"], type=pa.large_string()))
    assert "kind=TEXT_COLUMN" in got and "width=8" in got and "texts=m|nn" in got, got
    # lane w663a: a ChunkedArray of several chunks is combined once into one column; an object array of str (pandas'
    # object Index) and NumPy 2's StringDType go as the column too
    got = _echoed(pa.chunked_array([["a"], ["bb", "c"]]))
    assert "kind=TEXT_COLUMN" in got and "count=3" in got and "texts=a|bb|c" in got, got
    got = _echoed(np.array(["u", "vv"], dtype=object))
    assert "kind=TEXT_COLUMN" in got and "count=2" in got and "texts=u|vv" in got, got
    if hasattr(np, "dtypes") and hasattr(np.dtypes, "StringDType"):
        got = _echoed(np.array(["s", "", "tt"], dtype=np.dtypes.StringDType()))
        assert "kind=TEXT_COLUMN" in got and "count=3" in got and "texts=s||tt" in got, got


def test_a_list_that_is_not_all_str_keeps_its_old_form():
    # lane w663a (the text column captures only lists of str): the join that types a list of texts fails at the first
    # item that is not a str, and the list takes the form it took before: ints INTEGERS, a str among numbers a TREE,
    # floats a tuple of numbers; a str subclass is a str (its characters joined, none of its methods run)
    got = _echoed([1, 2, 3])
    assert "kind=INTEGERS" in got and "TEXT_COLUMN" not in got, got
    got = _echoed(["a", 1])
    assert "kind=TREE" in got and "TEXT_COLUMN" not in got, got
    got = _echoed([0.5, "b"])
    assert "kind=TREE" in got and "TEXT_COLUMN" not in got, got
    got = _echoed([1.5, 2.5])
    assert "TEXT_COLUMN" not in got and "TREE" not in got, got

    class Name(str):
        def __len__(self):  # never run: the column's lengths are str's own
            raise AssertionError("a str subclass's __len__ ran")

    got = _echoed([Name("ab"), "c"])
    assert "kind=TEXT_COLUMN" in got and "count=2" in got and "texts=ab|c" in got, got


def test_an_object_array_of_texts_is_texts_and_one_of_numbers_is_refused_here():
    # (old test_boundary_parameter_admission.py test_a_two_element_object_array_is_refused_where_one_value_is_taken)
    got = _echoed(np.array(["auto", "scale"], dtype=object))
    assert "kind=TEXT_COLUMN" in got and "count=2" in got, got
    with pytest.raises(TypeError, match="holds elements of type"):
        call("stub.echo", values=(("v", np.array([1, 2], dtype=object)),))


def test_a_python_int_beyond_64_bits_keeps_its_spelling():
    # (old test_boundary_parameter_admission.py test_a_python_int_seed_beyond_64_bits_is_admitted)
    for big in (2 ** 70 + 5, -(2 ** 70) + 5):
        named = rt._pack(rt._Named(), b"random_state", big, "")
        assert named.kinds == [rt._VALUE["int"] | rt.VALUE_UNTYPED] and named.texts[0] == str(big).encode("ascii")


def test_names_the_core_cannot_carry_are_refused():
    # (old test_runtime.py) A text holding NUL is no longer the adapter's to refuse: it travels as a TREE whose TEXT
    # leaves carry their lengths (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"), and the core takes it (a
    # tokenizer's text) or refuses it in its own words (a setting): one str is a TREE of one leaf, word 2 = 3 bytes + 1
    named = rt._pack(rt._Named(), b"name", "a\0b", "")
    assert named.kinds == [rt._TREE_KIND] and named.integers == [1]
    named = rt._pack(rt._Named(), b"class_weight", {"a\0b": 1.0, "c": 2.0}, "")
    assert named.kinds == [rt._TREE_KIND | rt.VALUE_UNTYPED] and named.integers == [5]
    named = rt._pack(rt._Named(), b"class_weight", {"a\x1fb": 1.0, "c": 2.0}, "")
    assert named.kinds == [rt._TREE_KIND | rt.VALUE_UNTYPED] and named.integers == [5]


def _described(named):
    """The one value of `named` as (its descriptor, its bytes) when it is DESCRIBED TEXTS at tuples[0]."""
    d = rt._Strided.from_address(named.tuples[0])
    return d, ctypes.string_at(d.data, d.count)


def test_a_list_of_estimators_describes_its_names():
    # lane w712a: any character but NUL may be in a name; a NUL is sent with the byte count that shows it to the core
    for names, raw in ((["a\x1fb", "c"], b"a\x1fb\0c\0"), (["a\0b", "é"], b"a\0b\0\xc3\xa9\0")):
        named = rt._pack(rt._Named(), b"estimators", [(n, "drop") for n in names], "")
        assert named.kinds == [rt._VALUE["estimator_list"] | rt.VALUE_STRIDED] and named.integers == [2]
        assert named.texts == [None]
        d, got = _described(named)
        assert (d.dtype, d.rank, d.extents[0]) == (rt.DTYPE_TEXT, 1, 2) and got == raw
    named = rt._pack(rt._Named(), b"estimators", ["drop", ml.KMeans()], "")
    assert named.kinds == [rt._VALUE["estimator_list"]] and named.tuples == [None]  # (a plain list has no names)


def test_a_list_of_tuples_is_one_tree():
    # lane w712a (load_weights' names): the tuples as they are, a session's tensor object the handle it is
    named = rt._pack_value(rt._Named(), b"names", [(3, "w\x1f1"), (4, "b", "transpose")], "", "tree")
    assert named.kinds == [rt._TREE_KIND] and named.integers == [8]
    words = (rt.c_int64 * 16).from_address(named.handles[0])
    assert [w & 255 for w in words[0::2]] == [rt._W["TREE_LIST"], rt._W["TREE_TUPLE"], rt._VALUE["int"], rt._STR_KIND,
                                              rt._W["TREE_TUPLE"], rt._VALUE["int"], rt._STR_KIND, rt._STR_KIND]
    assert words[5] == 3 and words[11] == 4 and named.texts == [b"\0\0\0w\x1f1\0\0\0b\0transpose\0"]


def test_a_window_tuple_with_numbers_is_one_tree():
    # lane w783: ('general_cosine', [1.0, 2.0]) and ('taylor', 4, 30.0, True) go as the tuple's items, which the core
    # reads as the window's name and parameters (core/member_untyped.mojo `named_tuples_given`)
    kind = "str|tuple|float|array"
    named = rt._pack(rt._Named(), b"window", ("general_cosine", [1.0, 2.0]), kind)
    assert named.kinds == [rt._TREE_KIND] and named.integers == [5]
    words = (rt.c_int64 * 10).from_address(named.handles[0])
    assert [w & 255 for w in words[0::2]] == [rt._W["TREE_LIST"], rt._STR_KIND, rt._W["TREE_LIST"], rt._VALUE["float"],
                                              rt._VALUE["float"]]
    named = rt._pack(rt._Named(), b"window", ("taylor", 4, 30.0, True), kind)
    assert named.kinds == [rt._TREE_KIND] and named.integers == [5]
    words = (rt.c_int64 * 10).from_address(named.handles[0])
    assert [w & 255 for w in words[0::2]] == [rt._W["TREE_LIST"], rt._STR_KIND, rt._VALUE["int"], rt._VALUE["float"],
                                              rt._VALUE["bool"]]


def test_a_dict_is_one_untyped_tree_whatever_its_mapping_type():
    # (old test_runtime.py test_a_dict_param_is_sent_and_read_as_one_tree; test_boundary_value_forms.py OrderedDict /
    # defaultdict class weights: the caller's mapping is not changed)
    named = rt._pack(rt._Named(), b"class_weight", {0: 1.0, 1: 2.0}, "dict")
    assert named.kinds[0] == rt._TREE_KIND | rt.VALUE_UNTYPED
    for weight in (OrderedDict([(7, 0.25)]), defaultdict(float, {7: 0.25})):
        named = rt._pack(rt._Named(), b"class_weight", weight, "dict")
        assert named.kinds[0] == rt._TREE_KIND | rt.VALUE_UNTYPED
        assert list(weight.items()) == [(7, 0.25)]


def test_an_array_inside_a_dict_goes_as_its_lists():
    # metric_params={'V': V}: a named value has no array block, so the matrix travels as the list of its rows: the dict,
    # its key, the list, and per row a list and its two numbers; the caller's dict keeps its array
    given = {"V": np.array([[2.0, 0.5], [0.5, 1.0]])}
    named = rt._pack(rt._Named(), b"metric_params", given, "dict|None")
    assert named.kinds == [rt._TREE_KIND | rt.VALUE_UNTYPED] and named.integers == [9]
    as_lists = rt._pack(rt._Named(), b"metric_params", {"V": [[2.0, 0.5], [0.5, 1.0]]}, "dict|None")
    assert as_lists.integers == named.integers and as_lists.kinds == named.kinds
    assert type(given["V"]) is np.ndarray


def test_the_four_forms_go_untyped_whatever_the_parameter():
    # (old test_runtime.py)
    for vtype in ("", "array|None", "bytes", "tuple"):
        named = rt._pack(rt._Named(), b"k", b"\x00ab", vtype)
        assert named.kinds == [rt._BYTES_KIND | rt.VALUE_UNTYPED] and named.integers == [1]
        named = rt._pack(rt._Named(), b"k", bytearray(b"\x00ab"), vtype)
        assert named.kinds == [rt._BYTES_KIND | rt.VALUE_UNTYPED] and named.numbers == [1.0]
        named = rt._pack(rt._Named(), b"k", (None, 1e-3), vtype)
        assert named.kinds == [rt._TREE_KIND | rt.VALUE_UNTYPED] and named.integers == [3]
        named = rt._pack(rt._Named(), b"k", int, vtype)
        assert named.kinds == [rt._CALLABLE_KIND | rt.VALUE_UNTYPED] and named.numbers == [1.0]
        assert named.tuples[0]


def test_texts_and_integers_value_kinds():
    # (old test_runtime.py)
    named = rt._pack(rt._Named(), b"k", ["a", "bc"], "list")
    # (a TEXT COLUMN since lane w663; by its values' byte lengths since lane w711)
    assert named.kinds == [rt._VALUE["text_column"]] and named.integers == [2]
    assert named.texts[0] == b"abc" and named.numbers == [rt._TEXT_LENGTHS] and named.keep[-1][1].tolist() == [1, 2]
    named = rt._pack(rt._Named(), b"k", np.asarray([1, 2 ** 60], dtype=np.int64), "list|None")
    assert named.kinds == [rt._VALUE["integers"] | rt.VALUE_STRIDED] and named.integers == [2]
    named = rt._pack(rt._Named(), b"k", np.asarray([1, 2], dtype=np.int64), "array|None")
    assert named.kinds == [rt._VALUE["integers"] | rt.VALUE_STRIDED]
    named = rt._pack(rt._Named(), b"k", np.asarray([1.5, 2.0]), "array|None")
    assert named.kinds == [rt._VALUE["array"] | rt.VALUE_STRIDED]
    named = rt._pack(rt._Named(), b"k", (1.0, "a", 2.0), "tuple")
    assert named.kinds == [rt._TREE_KIND]
    # a list of texts holding one with a NUL is the same column: the NUL an ordinary byte (lane w663)
    named = rt._pack(rt._Named(), b"k", ["a\0b"], "list")
    assert named.kinds == [rt._VALUE["text_column"]] and named.texts[0] == b"a\0b" and named.integers == [1]


def test_hooked_values_at_construction_set_params_and_an_attribute_are_sent_unread():
    # (old test_boundary_hooks_refused.py: KMeans / MiniBatchKMeans callable init, AffinityPropagation hooked
    # subclasses, agglomerative / DBSCAN rebound parameters, KMeans hooked parameters, a callable lr_schedule; old
    # test_boundary_parameter_admission.py hooked constructor / set_params values; old test_boundary_function_results.py
    # UserObjective of a callable): what reaches the core, which refuses it in the parameter's words
    calls = []
    ml.KMeans(n_clusters=2, init=_poison(calls))
    assert "kind=CALLABLE" in line(last_call(), "value init")
    hostile = type("Hostile", (float,), {"__float__": _poison(calls)})
    ml.AffinityPropagation(damping=hostile(1))
    assert "kind=OBJECT" in line(last_call(), "value damping") and "a subclass of float" in last_call()
    seed = type("Seed", (int,), {"__int__": _poison(calls), "__index__": _poison(calls), "__and__": _poison(calls)})
    ml.PolynomialCountSketch(n_components=8, random_state=seed(3))
    assert "kind=OBJECT" in line(last_call(), "value random_state")
    est = ml.DBSCAN(eps=0.25)
    est.set_params(min_samples=_Protocol(calls))
    assert last_call().startswith("set_params") and "kind=OBJECT" in line(last_call(), "value min_samples")
    est.metric = _hooked("np_str", calls)  # an attribute set is set_params of it
    assert last_call().startswith("set_params") and "kind=OBJECT" in line(last_call(), "value metric")
    rnn = ml.RNNRegressor(hidden_size=4)
    rnn.lr_schedule = _poison(calls)
    assert "kind=CALLABLE" in line(last_call(), "value lr_schedule")
    ml.UserObjective(_poison(calls))
    assert "kind=CALLABLE" in last_call()
    assert calls == []


def test_a_transformer_states_hooked_cache_size_and_cached_tokens_are_sent_unread():
    # (old test_boundary_exceptions_sessions.py test_a_state_never_runs_a_buffer_hook and
    # test_a_state_refuses_scalar_hooks_before_converting_them): a cache whose buffer is a Python __buffer__ (given where
    # the class takes an array) and a size with __int__ / __index__ go to the construction as OBJECTs, a cached_tokens
    # assigned on the live state as set_params of an OBJECT; none of their hooks runs. The core refuses each in its
    # words (member case py_a_transformer_state_refuses_an_object_for_its_cache_a_size_or_its_cached_tokens)
    calls = []

    class Hook:
        def __int__(self):
            calls.append("int")
            return 1

        def __index__(self):
            calls.append("index")
            return 1

    ml.TransformerState(1, 1, 1, 1, _BufferHook(calls), pyarray("f", [0.0]))
    rec = last_call()
    assert rec.startswith("construct TransformerState"), rec
    assert "kind=OBJECT" in line(rec, "value k_cache") and "_BufferHook" in line(rec, "value k_cache"), rec
    ml.TransformerState(Hook(), 1, 1, 1, pyarray("f", [0.0]), pyarray("f", [0.0]))
    rec = last_call()
    assert "kind=OBJECT" in line(rec, "value batch_size") and "<Hook object>" in line(rec, "value batch_size"), rec
    state = ml.TransformerState(2, 2, 2, 8, pyarray("f", range(64)), pyarray("f", (100 + i for i in range(64))))
    state.cached_tokens = Hook()
    rec = last_call()
    assert rec.startswith("set_params") and "kind=OBJECT" in line(rec, "value cached_tokens"), rec
    assert calls == []
    state.close()


def test_a_foreign_estimator_or_splitter_is_an_object_never_asked():
    # (old test_boundary_hooks_refused.py RFE / IterativeImputer / searches / VotingRegressor / TargetEncoder: a
    # foreign estimator or splitter, or one posing as mojolearn by its module, is sent as an OBJECT and none of its
    # methods runs; the core refuses it naming its class)
    class Splits:
        def split(self, X, y=None):
            raise AssertionError("split called")

    Splits.__module__ = "user_splitters"

    class Fake:
        __module__ = "mojolearn"

        def fit(self, *args, **kwargs):
            raise AssertionError("fit called")

    foreign = _ForeignEstimator()
    ml.RFE(foreign)
    assert "kind=OBJECT" in line(last_call(), "value estimator") and "_ForeignEstimator" in last_call()
    ml.IterativeImputer(estimator=foreign)
    assert "kind=OBJECT" in line(last_call(), "value estimator")
    ml.TargetEncoder(cv=Splits())
    assert "kind=OBJECT" in line(last_call(), "value cv") and "Splits" in last_call()
    try:
        ml.VotingRegressor([("fake", Fake())])
        assert "value estimators" in last_call()
    except TypeError:
        pass  # (a member the TREE cannot carry is refused here, unread)
    ml.GridSearchCV(foreign, {"alpha": [0.5, 1.0]})
    assert "kind=OBJECT" in line(last_call(), "value estimator")
    assert foreign.calls == []


@pytest.mark.parametrize("make", ["cuda_array_interface", "dlpack_cuda", "posing_as_pandas", "array_protocol"])
def test_an_x_with_no_host_buffer_is_refused_here_naming_the_argument(make):
    # (old test_boundary_device.py device-held input; test_device_arrays.py test_an_unregistered_dlpack_exporter_is_never
    # _asked; test_boundary_hooks_refused.py array-protocol inputs): an object that is no array library's own class and
    # has no buffer is refused in words BEFORE any C call, its hooks never run
    calls = []

    class CupyLike:
        def __init__(self):
            self.__cuda_array_interface__ = {"shape": (4, 3), "typestr": "<f4", "data": (140234567890, False),
                                             "version": 3}

    class DlpackCudaLike:
        def __dlpack__(self, *args, **kwargs):
            calls.append("dlpack")

        def __dlpack_device__(self):
            calls.append("device")
            return (2, 0)

    class PosingAsPandas:
        __module__ = "pandas.core.frame"
        __qualname__ = "DataFrame"

        def __array__(self, *args, **kwargs):
            calls.append("array")
            return np.ones((4, 3), dtype=np.float32)

    class Input:
        def __array__(self, *args, **kwargs):
            calls.append("array")
            return np.ones((4, 3), np.float32)

    x = {"cuda_array_interface": CupyLike, "dlpack_cuda": DlpackCudaLike, "posing_as_pandas": PosingAsPandas,
         "array_protocol": Input}[make]()
    with pytest.raises(TypeError) as caught:
        ml.Ridge().fit(x, _FY[:4])
    message = str(caught.value)
    assert "X" in message and "device" in message.lower() and "numpy" in message, message
    assert "not a number" not in message, message  # (never read as a nested list of numbers)
    with pytest.raises(TypeError, match="sample_weight"):
        ml.Ridge().fit(_FX[:4], _FY[:4], sample_weight=x)
    assert calls == []
    assert rt._library_of(type(x)) is None and not rt._library_array(type(x))
    assert rt._library_of(np.ndarray) == "numpy"
    assert rt._device_array(x) is None and not rt._on_device(x)


def test_a_host_buffer_is_read_by_its_address_and_its_python_dlpack_never_called():
    # (old test_boundary_device.py test_a_host_buffer_is_read_by_its_address / test_a_host_exporters_python_dlpack_is_
    # never_called; test_device_arrays.py test_host_arrays_take_the_host_path)
    class HostWithPythonDlpack(pyarray):
        def __new__(cls):
            return super().__new__(cls, "f", [1.0, 2.0, 3.0, 4.0])

        def __dlpack__(self, *args, **kwargs):
            raise RuntimeError("not called: a host array is read through its buffer")

        def __dlpack_device__(self):
            return (1, 0)

    for store in (pyarray("f", [1.0, 2.0]), HostWithPythonDlpack()):
        got = rt._array_in(store, "X")
        assert not got.copied and rt._descriptor(got).data == store.buffer_info()[0]
        assert rt._device_array(store) is None
    a = np.ones((2, 3), dtype=np.float32)
    assert rt._device_array(a) is None and not rt._on_device(a) and not rt._on_device([1.0, 2.0])


def test_a_registered_frameworks_answer_and_the_first_array_decide_the_answers_library():
    # (old test_device_arrays.py test_an_answer_with_no_dlpack_form_stays_as_it_was, test_the_first_array_arguments_
    # library_decides_the_answer, test_pytorch_and_cupy_device_arrays_are_served_through_their_own_host_copy's table)
    class OnDevice:
        def __init__(self, arr):
            self.arr = arr

    rt._DEVICE_CLASSES[OnDevice] = "standin"
    rt._FROM_DLPACK["standin"] = lambda a: ("standin", a)
    try:
        x = np.ones((2, 2), dtype=np.float32)
        assert rt._answer_library(OnDevice(x)) == "standin"
        assert rt._answer_library(x) is None and rt._answer_library([1.0]) is None and rt._answer_library(None) is None
        assert rt._first_array((None, x, 3)) is x and rt._first_array({"a": None, "b": x}) is x
        out = rt._same_type((x, 3.0, [x]), "standin")
        assert out[0] == ("standin", x) and out[1] == 3.0 and out[2] == [("standin", x)]
        labels = np.array(["a", "b"])
        out = rt._same_type((labels, np.ones(2, dtype=np.float32)), "standin")
        assert out[0] is labels and out[1][0] == "standin"
    finally:
        rt._DEVICE_CLASSES.pop(OnDevice, None)
        rt._FROM_DLPACK.pop("standin", None)
    assert "torch" in rt._HOST_FORMS and "cupy" in rt._HOST_FORMS
    assert "torch" in rt._HOST_FORM_SAME_LIBRARY and "cupy" not in rt._HOST_FORM_SAME_LIBRARY


# ---- DLPACK IN (old test_device_arrays.py): an admitted library's own export goes AS ITSELF (lane w691, ABI 17: the
# direct form, MOJOLEARN_LAYOUT_DLPACK; was described first through mojolearn_dlpack_describe, deleted); the stand-in
# describes it at the call's entry as the core does and records "layout=dlpack" then the description; what the core
# reads and refuses is the native check src/checks/native_tests/interchange_check.mojo

class _OnDevice:
    """A framework's array: its DLPack export is `capsule()` (NumPy's own, or a made tensor), its device
    `(kind, ordinal)`. `asked` counts the calls of its `__dlpack_device__`."""
    asked = 0

    def __init__(self, arr, kind=1, ordinal=0, capsule=None):
        self.arr, self.kind, self.ordinal, self.capsule = arr, kind, ordinal, capsule
        self.shape = arr.shape  # (a framework array's own shape: lane w691, the direct form's rank and extents)

    def __dlpack_device__(self):
        type(self).asked += 1
        return (self.kind, self.ordinal)

    def __dlpack__(self, stream=None, max_version=None):
        return self.capsule() if self.capsule is not None else self.arr.__dlpack__()


@pytest.fixture
def registered():
    """`_OnDevice` registered as the own array class of a framework named "standin" (the registry a framework adapter
    fills: `_runtime._DEVICE_CLASSES`), with a from_dlpack that tags its answer; removed after the test."""
    rt._DEVICE_CLASSES[_OnDevice] = "standin"
    rt._FROM_DLPACK["standin"] = lambda a: ("standin", a)
    try:
        yield
    finally:
        rt._DEVICE_CLASSES.pop(_OnDevice, None)
        rt._FROM_DLPACK.pop("standin", None)


class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32),
                ("ndim", ctypes.c_int32), ("code", ctypes.c_uint8), ("bits", ctypes.c_uint8),
                ("lanes", ctypes.c_uint16), ("shape", ctypes.c_void_p), ("strides", ctypes.c_void_p),
                ("byte_offset", ctypes.c_uint64)]


class _Managed(ctypes.Structure):
    _fields_ = [("tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", ctypes.c_void_p)]


class _Versioned(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32), ("manager_ctx", ctypes.c_void_p),
                ("deleter", ctypes.c_void_p), ("flags", ctypes.c_uint64), ("tensor", _DLTensor)]


def _tensor(arr, device_type, device_id=0, code=2, bits=32):
    """A DLManagedTensor over `arr`'s memory said to live on `device_type` (no deleter), and what keeps it alive."""
    shape = (ctypes.c_int64 * arr.ndim)(*arr.shape)
    m = _Managed(_DLTensor(arr.__array_interface__["data"][0], device_type, device_id, arr.ndim, code, bits, 1,
                           ctypes.addressof(shape), None, 0), None, None)
    return m, (shape, arr)


def _device_capsule(m):
    return lambda: rt._CAPSULE_NEW(ctypes.addressof(m), b"dltensor", None)  # (no destructor: `m` is the test's)


def test_a_registered_host_tensor_goes_as_itself(registered):
    # lane w691 (ABI 17): the direct form, the managed tensor's address with MOJOLEARN_LAYOUT_DLPACK (its shape the
    # object's own, unread by the core); the stand-in describes it at the call's entry, by pointer, as the core does
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    found = rt._array_in(_OnDevice(a), "X")
    assert found.dtype & rt.LAYOUT_DLPACK and not found.copied and found.addr != 0
    assert (found.ndim, found.rows, found.cols) == (2, 3, 4)
    assert not rt._writable(found.keep[1])  # (old: written in place only where its library lets it be)
    est = ml.Ridge().fit(_OnDevice(a), np.ones(3, np.float32))
    assert line(last_call(), "array X").startswith(
        "array X layout=dlpack dtype=F32 layout=strided rank=2 shape=3x4 strides=16,4")
    est.close()
    # a named value takes no tensor: the object's numpy layout (its library's own conversion), never the direct form
    named = rt._array_in(_OnDevice(a), "init", False)
    assert named.dtype == rt.LAYOUT_STRIDED and not named.dtype & rt.LAYOUT_DLPACK


# (Deleted, lane w691: test_the_device_words_and_the_refusals_of_the_description, which called the deleted
# mojolearn_dlpack_describe; the core's refusals of a tensor (a Metal or unknown device, an unknown major version) and its
# READ_ONLY mark are judged where they are made, src/checks/native_tests/interchange_check.mojo.)


def test_a_device_array_goes_marked_in_a_block_and_to_an_estimator(registered):
    a = np.ones((2, 2), dtype=np.float32)
    m, keep = _tensor(a, 2)
    lent = rt._device_array(_OnDevice(a, kind=2, capsule=_device_capsule(m)))
    assert lent is not None and lent.managed != 0
    spec = ("tensors", 0, ("F32",), False, True)
    n, keys, addrs, ranks, shapes, dtypes, held = rt._block_arrays((spec,), ((lent,),))
    assert n == 1 and keys is None
    # lane w687 (ABI 17): THE DIRECT FORM: the managed tensor's address with MOJOLEARN_LAYOUT_DLPACK, rank 0 (the core
    # describes the tensor)
    assert dtypes[0] == rt.LAYOUT_DLPACK | lent.flags and ranks[0] == 0
    assert ctypes.cast(addrs, ctypes.POINTER(ctypes.c_void_p))[0] == lent.managed
    with pytest.raises(TypeError, match="a device array of standin cannot be run here"):
        rt._torch_run(None, lambda block, stream: None, (_OnDevice(a[0], kind=2, capsule=_device_capsule(m)),))
    # an estimator given a device tensor: it goes as itself (lane w691, the direct form) and the core reads it where it
    # lies, or brings it home once (lane w1452); the stand-in records what was sent
    b = np.ones((4, 3), dtype=np.float32)
    mb, keep_b = _tensor(b, 2)
    est = ml.Ridge().fit(_OnDevice(b, kind=2, capsule=_device_capsule(mb)), np.ones(4, dtype=np.float32))
    assert line(last_call(), "array X").startswith("array X layout=dlpack")
    est.close()


def test_a_device_run_lends_the_inputs_synchronizes_once_and_wraps_each_core_output(registered):
    """Audit w683a (ABI 17): a run on device arrays hands the core the n_in inputs only (the core makes the outputs),
    synchronizes the framework ONCE before the call, and wraps each output the core answered with the framework's
    from_dlpack, once each (one output: itself; several: a tuple)."""
    a = np.ones((2, 2), dtype=np.float32)
    m, keep = _tensor(a, 2)
    b = np.ones((2, 2), dtype=np.float32)
    mb, keep_b = _tensor(b, 2)
    events, seen = [], []

    def call(block, stream):
        # lane w687 (ABI 17): the inputs go as their DLPack tensors (the direct form: the managed tensor's address,
        # its flags word) with the caller's stream handle; nothing is synchronized by the adapter
        events.append(("call", stream))
        seen.append([(type(x).__name__, x.managed != 0, x.flags in (0, 1)) for x in block])
        return ("out0", "out1")

    out = rt._device_run(call, (_OnDevice(a, kind=2, capsule=_device_capsule(m)),
                                _OnDevice(b, kind=2, capsule=_device_capsule(mb))),
                         lambda o: ("wrapped", o), 1234)
    assert events == [("call", 1234)]
    assert seen == [[("_DeviceArray", True, True), ("_DeviceArray", True, True)]]  # the two inputs, no output array
    assert out == (("wrapped", "out0"), ("wrapped", "out1"))
    one = rt._device_run(lambda block, stream: "out0", (_OnDevice(a, kind=2, capsule=_device_capsule(m)),),
                         lambda o: ("wrapped", o), 0)
    assert one == ("wrapped", "out0")


def test_imported_program_inputs_and_outputs_are_read_from_io_layout():
    """Audit w683a (the JSON method io deleted): ImportedProgram.inputs / .outputs are io_layout's typed rows and names
    as [(name, shape, dtype name)] (`_layout_attribute`)."""
    class _Layout:  # io_layout's answer: rows [rank, extents 0 .. 7, dtype code, element bytes, byte count], names
        inputs = np.array([[4, 1, 1, 28, 28, 0, 0, 0, 0, 0, 4, 3136]], dtype=np.int64)
        outputs = np.array([[2, 1, 10, 0, 0, 0, 0, 0, 0, 2, 4, 40]], dtype=np.int64)
        input_names = ["Input3"]
        output_names = ["Plus214_Output_0"]
    assert rt._layout_attribute(_Layout, "inputs", "input_names") == [("Input3", (1, 1, 28, 28), "float32")]
    assert rt._layout_attribute(_Layout, "outputs", "output_names") == [("Plus214_Output_0", (1, 10), "int32")]


def test_a_gpu_array_goes_as_itself_and_is_copied_by_its_library_only_where_the_core_takes_no_tensor(registered):
    # lane w1452: an array on a CUDA or ROCm GPU reaches the core as its own DLPack tensor, its library's queued work
    # finished and no host copy made; the library's copy serves another device (Metal), a named value, a Program's `run`
    # and what a call reads beside a host array it writes
    a = np.arange(12, dtype=np.float32).reshape(4, 3) / np.float32(4)
    y = np.array([1.0, 0.0, 2.0, 3.0], dtype=np.float32)
    copies, finished = [], []
    rt._HOST_FORMS["standin"] = lambda obj: copies.append(obj) or obj.arr.copy()
    rt._DEVICE_READY["standin"] = finished.append
    try:
        for kind in (2, 10):
            m, keep = _tensor(a, kind)
            x = _OnDevice(a, kind=kind, capsule=_device_capsule(m))
            found = rt._array_in(x, "X")
            assert found.addr == ctypes.addressof(m) and found.dtype & rt.LAYOUT_DLPACK and not found.copied
            assert not rt._writable(found.keep[1]) and finished[-1] is x
            ml.Ridge().fit(x, y)
            assert line(last_call(), "array X").startswith("array X layout=dlpack layout=device dtype=F32")
            assert copies == []
        reads = ("arrays", 0, (), False, True)
        writes = ("params", rt._ARRAY_INOUT_ROLE, (), False, True)
        assert rt._block_arrays((reads,), ([x],))[5][0] & rt.LAYOUT_DLPACK and copies == []
        assert not rt._block_arrays((reads,), ([x],), at_home=True)[5][0] & rt.LAYOUT_DLPACK and copies == [x]
        assert not rt._block_arrays((writes, reads), ([y.copy()], [x]))[5][1] & rt.LAYOUT_DLPACK and copies == [x, x]
        assert not rt._array_in(x, "init", False).dtype & rt.LAYOUT_DLPACK and copies == [x, x, x]
        m, keep = _tensor(a, 8)
        metal = _OnDevice(a, kind=8, capsule=_device_capsule(m))
        found = rt._array_in(metal, "X")
        assert found.copied and found.dtype == rt.LAYOUT_STRIDED and copies[-1] is metal
    finally:
        rt._HOST_FORMS.pop("standin", None)
        rt._DEVICE_READY.pop("standin", None)


def test_an_answer_left_on_the_device_is_adopted_in_every_form_an_answer_has(registered):
    # lane w1452: the core's device outputs reach the caller's library by its from_dlpack, itself and not a copy, in a
    # tuple, a named tuple, a dict and a record; a host output beside one is put on the input's device by the library
    import collections
    Pair = collections.namedtuple("Pair", "values labels")
    there = rt._DeviceOutput(None, (2, 0))
    host = np.ones(2, np.float32)
    root = rt._answer_library(_OnDevice(host, kind=2))
    assert type(root) is rt._DeviceAnswer and rt._device_answer(host) is None
    assert rt._device_answer(_OnDevice(host)) is None and rt._answer_library(_OnDevice(host)) == "standin"
    mine = ("standin", there)
    assert rt._same_type(there, root) == mine and rt._same_type((there, 2.0), root) == (mine, 2.0)
    pair = rt._same_type(Pair(there, None), root)
    assert type(pair) is Pair and pair == (mine, None)
    assert rt._same_type({"a": there, "b": "text"}, root) == {"a": mine, "b": "text"}
    record = rt._Record(x=there)
    assert rt._same_type(record, root) is record and record["x"] == mine
    moved = rt._same_type(host, root)
    assert moved[0] == "standin" and moved[1] is host
    found = rt._device_among([host, None, [host, _OnDevice(host, kind=2)]])
    assert type(found) is rt._DeviceAnswer and rt._device_among([host, [host]]) is None


class _TorchDevice:
    """A PyTorch device tensor as the adapter meets one (registered as torch's own class): its DLPack export says CUDA,
    `contiguous()` is asked of its detached view, `cpu()` must not be called, `device` is torch's meta device (a device
    that is not the CPU on every machine). Only the adapter's path is exercised; the move is PyTorch's own."""

    def __init__(self, arr):
        import torch
        self.arr = arr
        self.device = torch.device("meta")
        self.made = _tensor(arr, 2)

    def __dlpack_device__(self):
        return (2, 0)

    def __dlpack__(self, stream=None, max_version=None):
        return _device_capsule(self.made[0])()

    def detach(self):
        return self

    def contiguous(self):
        self.laid = True
        return self

    def cpu(self):
        raise AssertionError("a CUDA tensor was copied to the host by the adapter")


def test_a_pytorch_tensor_in_gives_a_tensor_out_and_a_device_one_goes_as_itself(monkeypatch):
    # (old test_device_arrays.py test_a_pytorch_host_tensor_gives_the_numpy_bytes_and_a_tensor_back and
    # test_pytorch_and_cupy_device_arrays_are_served_through_their_own_host_copy; torch is in the test environment)
    import torch
    x = np.arange(24, dtype=np.float32).reshape(8, 3) / np.float32(8)
    y = (x @ np.array([1.0, -2.0, 0.5], dtype=np.float32)).astype(np.float32)
    want = np.asarray(ml.Ridge().fit(x, y).predict(x)).tobytes()
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    got = ml.Ridge().fit(xt, yt).predict(xt)
    assert isinstance(got, torch.Tensor) and got.numpy().tobytes() == want
    # (lane w691: the tensor itself, the direct form, described by the stand-in at the call's entry as the core does)
    assert line(last_call(), "array X").startswith(
        "array X layout=dlpack dtype=F32 layout=strided rank=2 shape=8x3 strides=12,4")
    g = torch.from_numpy(x.copy()).requires_grad_(True)  # a tensor that requires grad: its detached view is read
    assert ml.Ridge().fit(g, yt).predict(g).numpy().tobytes() == want
    finished = []
    monkeypatch.setitem(rt._DEVICE_WRITES, "torch", finished.append)  # (torch.cuda's own wait needs a GPU)
    rt._DEVICE_CLASSES[_TorchDevice] = "torch"
    try:
        d = _TorchDevice(x)
        d.shape = x.shape
        found = rt._array_in(d, "X")
        # lane w1452: the tensor itself, laid out in C order on its device, its stream waited for
        assert not found.copied and found.addr == ctypes.addressof(d.made[0]) and found.dtype & rt.LAYOUT_DLPACK
        assert d.laid and finished == [d] and (found.rows, found.cols) == (8, 3)
        out = ml.Ridge().fit(d, y).predict(d)
        assert line(last_call(), "array X").startswith("array X layout=dlpack layout=device dtype=F32")
        assert isinstance(out, torch.Tensor) and out.device.type == "meta" and tuple(out.shape) == (8,)
    finally:
        rt._DEVICE_CLASSES.pop(_TorchDevice, None)


def test_a_cupy_array_goes_as_itself_and_is_answered_under_its_device(monkeypatch):
    # (CuPy is not in the test environment, so a module named cupy stands for it; the adapter's path is the one a CuPy
    # array takes: its own DLPack export says CUDA, cupy.ascontiguousarray lays it out there, cupy.asnumpy is never
    # called (lane w1452), a host answer is put by cupy.asarray under the input's device and one left on the device is
    # adopted by cupy.from_dlpack)
    import sys
    import types
    entered = []

    class Device:
        def __enter__(self):
            entered.append(True)

        def __exit__(self, *exc):
            return False

    class CupyArray:
        def __init__(self, arr):
            self.arr, self.device, self.made, self.shape = arr, Device(), _tensor(arr, 2), arr.shape

        def __dlpack_device__(self):
            return (2, 0)

        def __dlpack__(self, stream=None, max_version=None):
            return _device_capsule(self.made[0])()

    copies = []
    cupy = types.ModuleType("cupy")
    cupy.asnumpy = lambda a: copies.append(a) or a.arr.copy()
    cupy.asarray = lambda a: ("cupy", np.asarray(a))
    cupy.ascontiguousarray = lambda a: laid.append(a) or a
    cupy.from_dlpack = lambda a: ("adopted", a)
    laid, finished = [], []
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setitem(rt._DEVICE_WRITES, "cupy", finished.append)
    rt._DEVICE_CLASSES[CupyArray] = "cupy"
    try:
        x = np.arange(12, dtype=np.float32).reshape(4, 3)
        c = CupyArray(x)
        found = rt._array_in(c, "X")
        assert not found.copied and found.dtype & rt.LAYOUT_DLPACK and laid == [c] and finished == [c]
        out = ml.Ridge().fit(c, np.ones(4, np.float32)).predict(c)
        assert out[0] == "cupy" and out[1].shape == (4,) and entered and copies == []
        there = rt._DeviceOutput(None, (2, 0))
        assert rt._same_type(there, rt._answer_library(c)) == ("adopted", there)
    finally:
        rt._DEVICE_CLASSES.pop(CupyArray, None)


# ---- D. ARRAYS: the copy rule, each array one descriptor of the caller's memory (old test_runtime.py
# test_view_or_copy / test_arrays_the_core_converts_are_described_never_copied / test_rank_3_x / test_sparse_x /
# test_out_is_the_callers_buffer / test_without_numpy; test_boundary_value_forms.py strided / Fortran layouts;
# test_boundary_lifetime.py the caller's arrays). Each answer's value for such a layout is the core's (verify's
# fits; the C program's strided cases).

def test_every_array_is_one_descriptor_of_the_callers_memory():
    f = np.asfortranarray(_RX)
    tall = np.zeros((2 * _RX.shape[0], _RX.shape[1]))
    tall[::2] = _RX
    big_endian = _RX.astype(">f8")
    read_only = _RX.copy()
    read_only.setflags(write=False)
    for a in (_RX, f, _RX.astype(np.float32), np.round(_RX * 4).astype(np.int64), tall[::2], _RX.astype(np.float16),
              big_endian, _RX[::-1], np.asfortranarray(_RX)[:, ::2], read_only, _RX[:, 0]):
        found = rt._array_in(a, "X")
        assert found.dtype == rt.LAYOUT_STRIDED and not found.copied
        d = found.keep[0]
        assert d.data == a.__array_interface__["data"][0] and d.rank == a.ndim
        assert list(d.strides[:a.ndim]) == list(a.strides)
    assert rt._array_in(big_endian, "X").keep[0].flags & rt._W["STRIDED_SWAP"]
    assert rt._array_in(_RX.tolist(), "X").copied  # a list: laid out once (a list has no memory)
    for a in (np.asarray([[True, False]]), np.zeros((3, 4))[:, ::2], np.asarray(["2020-01-01"], "datetime64[D]")):
        found = rt._array_in(a, "X")
        assert found.dtype & rt.LAYOUT_STRIDED and not found.copied
    dense = rt._dense_in(_RX, rt._CORE_REALS, (1, 2), "X")
    assert dense.dtype == rt.DTYPE_F64 and dense.addr == _RX.__array_interface__["data"][0]
    block = rt._function_array(_RX, "X")[0]
    assert block.dtype & rt.LAYOUT_STRIDED and not block.copied
    d = rt._strided_in(np.asarray(["2020-01-01"], "datetime64[s]"), "t").keep[0]
    assert d.dtype == rt._W["DTYPE_DATETIME"] and d.unit == 7 and d.rank == 1


@pytest.mark.parametrize("layout", ["contiguous", "strided", "fortran", "list", "float64"])
def test_a_fits_x_in_every_layout_reaches_the_core_with_its_values(layout):
    # (old test_boundary_value_forms.py test_a_strided_or_fortran_input_answers_as_its_contiguous_copy;
    # test_boundary_parameter_admission.py list rows and float64 buffers)
    # (whole numbers, so the stand-in's float64 sum is exact in every order: 464)
    base = np.array([[float((3 * i + j) % 11) for j in range(4)] for i in range(24)], dtype=np.float32)
    wide = np.zeros((24, 8), dtype=np.float32)
    wide[:, ::2] = base
    x = {"contiguous": base, "strided": wide[:, ::2], "fortran": np.asfortranarray(base), "list": base.tolist(),
         "float64": base.astype(np.float64)}[layout]
    keep = np.array(x, copy=True)
    ml.Ridge(alpha=1.0).fit(x, _FY.repeat(4))
    got = line(call("stub.last"), "array X")
    assert "shape=24x4" in got and "sum=464" in got, got
    assert np.array_equal(np.asarray(x), keep)  # the caller's array is read, never written


def test_rank_3_x_is_one_descriptor_whose_steps_the_core_reads():
    X3 = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    found = rt._x_in(X3)
    d = found.keep[0]
    assert found.dtype == rt.LAYOUT_STRIDED and not found.copied and not hasattr(found, "steps")
    assert d.rank == 3 and list(d.extents[:3]) == [2, 3, 4] and d.data == X3.__array_interface__["data"][0]
    assert not rt._x_in(X3[:, ::-1, :]).copied
    found = rt._x_in(X3.tolist())
    held = found.keep
    while isinstance(held, tuple):
        held = held[0]
    assert found.dtype == rt.LAYOUT_STRIDED and found.copied and held.rank == 3


class _FakeCSR:
    """The attributes a scipy.sparse CSR matrix has (SciPy is never imported)."""
    format = "csr"

    def __init__(self):
        self.shape = (2, 3)
        self.data = np.asarray([1.0, 2.0, 3.0])
        self.indices = np.asarray([0, 2, 1], dtype=np.int32)
        self.indptr = np.asarray([0, 2, 3], dtype=np.int32)
        self.nnz = 3
        self.has_canonical_format = True


def test_sparse_x_is_one_descriptor_by_pointer():
    s = _FakeCSR()
    found = rt._x_in(s)
    assert found.dtype == rt.LAYOUT_SPARSE and (found.rows, found.cols) == (2, 3) and not found.copied
    d = found.keep[0]
    assert (d.layout, d.rows, d.cols, d.nnz) == (rt.SPARSE_CSR, 2, 3, 3)
    for address, keep, part, code in ((d.data, found.keep[1], s.data, rt.DTYPE_F64),
                                      (d.indices, found.keep[2], s.indices, rt.DTYPE_I32),
                                      (d.pointers, found.keep[3], s.indptr, rt.DTYPE_I32)):
        strided = keep[0]
        assert address == ctypes.addressof(strided) and strided.rank == 1 and strided.dtype == code
        assert strided.data == part.__array_interface__["data"][0]
    assert d.flags == rt.SPARSE_CANONICAL | rt.SPARSE_STRIDED_PARTS and ctypes.sizeof(d) == 8 * 12
    assert "scipy" not in rt.__dict__
    ml.Ridge().fit(s, _FY[:2])
    assert "layout=sparse format=csr rows=2 cols=3 nnz=3" in line(call("stub.last"), "array X")


class _CSRClass(_FakeCSR):
    """A sparse class that is built from its parts, as scipy.sparse.csr_matrix((data, indices, indptr), shape=...)."""

    def __init__(self, parts=None, shape=None):
        super().__init__()
        if parts is not None:
            self.data, self.indices, self.indptr = parts
            self.shape = shape
            self.nnz = len(self.data)


def test_transform_and_fit_transform_of_a_sparse_x_send_no_dst_and_answer_the_sparse_container():
    # (lane w481: fit_transform of a sparse X sent a dense dst, which the core refuses for an output that keeps X's
    # structure; it is now the one fit call transform's form is: op FIT with the fit output, no dst, a RESULT, read as
    # X's own sparse class)
    s = _CSRClass()
    model = ml.Log1pTransformer()
    for answer, op in ((lambda: model.fit_transform(s), rt.OP_FIT), (lambda: model.transform(s), rt.OP_TRANSFORM)):
        got = answer()
        rec = last_call()
        assert rec.startswith("member op=%d" % op), rec
        assert "layout=sparse format=csr rows=2 cols=3 nnz=3" in line(rec, "array X")
        assert line(rec, "out") == "out dst=0 result=1", rec
        assert type(got) is _CSRClass and got.shape == (2, 3)
        assert np.asarray(got.data).tolist() == [0.5, 1.5, 2.5]
        assert np.asarray(got.indices).tolist() == [0, 2, 1] and np.asarray(got.indptr).tolist() == [0, 2, 3]
        # (audit w481a: fitted by the fit itself, checked before transform runs)
        assert op != rt.OP_FIT or model.__dict__["_fitted"]


def test_a_fit_given_keyword_arrays_sends_x_none_as_no_x():
    # (lane w481, w480 cause I: UMAP.fit(None, graph=...) lays out a stored graph; X None was read as an object and
    # refused here, where every other fit sends no X and the core decides)
    ml.UMAP().fit(None, graph=_FakeCSR())
    rec = last_call()
    assert rec.startswith("member op=%d" % rt.OP_FIT) and "array X " not in rec, rec
    assert "layout=sparse" in line(rec, "array graph"), rec


def test_an_unweighted_graph_tuple_is_a_pattern_descriptor():
    # (lane w481, w480 cause G: Louvain / Leiden / PageRank's fit((indptr, indices, n)): the CSR descriptor with NULL data)
    indptr, indices = np.asarray([0, 2, 3, 3], dtype=np.int64), np.asarray([1, 2, 0], dtype=np.int64)
    found = rt._x_in((indptr, indices, 3))
    d = found.keep[0]
    assert found.dtype == rt.LAYOUT_SPARSE and (found.rows, found.cols) == (3, 3) and not found.copied
    assert (d.layout, d.rows, d.cols, d.nnz) == (rt.SPARSE_CSR, 3, 3, 3) and not d.data
    assert d.flags == rt.SPARSE_STRIDED_PARTS
    assert rt._x_in((1.0, 2.0, 3)).dtype != rt.LAYOUT_SPARSE  # (numbers: a row, as before)
    # (audit w481a: the two index arrays are held with the descriptor for the call; any scalar item keeps a row)
    assert found.keep[-1][0] is indptr and found.keep[-1][1] is indices
    assert rt._x_in((True, False, 3)).dtype != rt.LAYOUT_SPARSE


def test_library_of_reads_a_module_subclass_without_its_hook_and_caches_no_replaced_answer():
    # (audit w481a: a library module held in sys.modules as a module SUBCLASS (a lazy or wrapper module) is read through
    # the module type's own slot, its __getattribute__ never run; one that does not hold the class is undecided and not
    # cached, so the class is recognised once its own module is back)
    import sys
    import types
    calls = []

    class Wrapper(types.ModuleType):
        def __getattribute__(self, name):
            calls.append(name)
            raise AssertionError("module subclass hook executed")

    name = "torch._audit_w481a_module"
    cls = type("Holder", (), {"__module__": name})
    wrapper = Wrapper(name)
    rt._MODULE_DICT(wrapper)["Holder"] = cls
    sys.modules[name] = Wrapper(name)  # (a replaced namespace: holds no Holder)
    try:
        assert rt._library_of(cls) is None and cls not in rt._LIBRARY_OF
        sys.modules[name] = wrapper
        assert rt._library_of(cls) == "torch" and rt._LIBRARY_OF[cls] == "torch"
    finally:
        sys.modules.pop(name, None)
        rt._LIBRARY_OF.pop(cls, None)
    assert calls == [], calls


def test_a_programs_run_takes_its_inputs_in_order_or_by_name_and_answers_one_array_or_a_tuple():
    # (lane w481, from w482: the docs call program.run(images) and read one array; the slot's two words, made once)
    from mojolearn_capi import _generated_estimators as g
    assert g._M_ImportedProgram_run.inputs_either and g._M_ImportedProgram_run.one_or_tuple
    assert g._M_ImportedProgram_run_torch.one_or_tuple and not g._M_ImportedProgram_run_torch.inputs_either
    assert not g._M_ImportedProgram_decode.one_or_tuple  # (several outputs: a tuple of them, its outputs a list)


def test_out_is_the_callers_buffer():
    out = np.empty((2, 3), dtype=np.float32)
    addr, rank, shape, code = rt._out_buffer(out, "out")
    assert addr == out.__array_interface__["data"][0] and rank == 2 and list(shape) == [2, 3]
    assert code == rt.DTYPE_F32
    with pytest.raises(ValueError, match="C-contiguous"):
        rt._out_buffer(np.empty((3, 2), dtype=np.float32).T, "out")
    readonly = np.empty(3)
    readonly.flags.writeable = False
    with pytest.raises(ValueError):
        rt._out_buffer(readonly, "out")


def test_text_labels_go_as_one_text_buffer_with_its_byte_count():
    # (old test_runtime.py test_text_labels_and_pickling's NUL refusal; test_boundary_value_forms.py label forms: each
    # Python form of labels reaches the core as text or as its numbers, the order rule being the core's)
    for y in (["b", "a", "c", "a"], ("x", "y", "x"), np.array(["q", "p", "q"]), np.array(["u", "t", "u"], dtype=object)):
        assert rt._is_text_in(rt._y_in(y))
    assert rt._is_text_in(rt._y_in([1, "a"]))  # a mixed list: numpy's text layout, as scikit-learn reads it
    for y in ([3, 1, 2, 1, 3], np.array([2 ** 60 + 1, 5], np.int64), np.array([(5 * i) % 3 for i in range(20)],
                                                                             np.int32)[::2]):
        assert rt._y_in(y).dtype & rt.LAYOUT_STRIDED
    # (lanes w711, w712) the texts go with their byte count, 4 + 5 x 2 here, by which the CORE refuses the text holding a
    # NUL (core/text_values.mojo `text_values_hold`: src/checks/native_tests of lane w712); this runtime looks for none
    ml.LogisticRegression().fit(_FX, ["a\0b", "c", "c", "a", "c", "a"])
    assert "dtype=TEXT" in line(last_call(), "array y") and "bytes=14" in line(last_call(), "array y")


def test_text_labels_of_several_outputs_go_row_by_row_with_their_extents():
    rows = [["b", "x"], ["a", "yy"], ["b", ""]]
    objects = np.array(rows, dtype=object)
    for y in (rows, tuple(map(tuple, rows)), np.array(rows), np.asfortranarray(np.array(rows)), objects, objects.T.copy().T):
        found = rt._y_in(y)
        assert rt._is_text_in(found) and (found.ndim, found.rows, found.cols) == (2, 3, 2), y
    assert rt._y_in(objects).keep[1] == b"b\0x\0a\0yy\0b\0\0"
    assert not rt._is_text_labels(np.array([[1, 2]], dtype=object))  # (numbers held as objects are no labels of text)
    import pandas as pd
    found = rt._y_in(pd.DataFrame(rows, columns=["u", "v"]))
    assert rt._is_text_in(found) and (found.rows, found.cols) == (3, 2) and found.keep[1] == b"b\0x\0a\0yy\0b\0\0"
    ml.KNeighborsClassifier(n_neighbors=1).fit(_FX, [["a", "b"], ["c", "d"]] * 3)
    assert "dtype=TEXT" in line(last_call(), "array y") and "rank=2 shape=6x2" in line(last_call(), "array y")


def test_fixed_width_labels_are_encoded_by_the_core():
    # lane w711 (mojolearn_text_values): NumPy's '<U' and 'S' labels are given by their cells: the same bytes as a list
    # of the same texts, whatever the step, the order of the rows or the byte order; a NUL inside a value and bytes that
    # are no UTF-8 are refused naming the array
    words = ["b\u00e9", "", "\u4e2d\U0001f600", "a"]
    want = b"b\xc3\xa9\0" b"\0" b"\xe4\xb8\xad\xf0\x9f\x98\x80\0" b"a\0"
    fixed = np.array(words)
    grid = np.array(["b\u00e9", "\u4e2d\U0001f600", "", "a"]).reshape(2, 2)  # (the words by column)
    for y in (fixed, fixed[::-1][::-1], np.repeat(fixed, 2)[::2], fixed.astype(fixed.dtype.newbyteorder(">")),
              np.array([w.encode("utf-8") for w in words]), grid.T):
        found = rt._y_in(y)
        # (a matrix of texts is described, with its extents and its byte count)
        held = found.keep[1] if y.ndim == 2 else found.keep
        assert found.dtype & 255 == rt.DTYPE_TEXT and bytes(held[:len(want)]) == want, y
        assert (found.ndim, found.rows, found.cols) == ((2, 2, 2) if y.ndim == 2 else (1, 4, 1))
        assert y.ndim == 1 or rt._descriptor(found).count == len(want)
    described = rt._y_in(words)
    assert described.keep[1] == want and rt._descriptor(described).count == len(want)
    with pytest.raises(ValueError, match=r"labels holds a text value with a NUL character \(value 1\)"):
        rt._y_in(np.array(["c", "a\0b"]), "labels")
    with pytest.raises(ValueError, match=r"value 0\) is not valid UTF-8|value 0 is not valid UTF-8"):
        rt._y_in(np.array([b"\xff\xfe", b"a"]))


def test_without_numpy_the_answer_is_an_array_and_a_list_is_refused(monkeypatch):
    # (old test_runtime.py test_without_numpy: the answer's values are the core's)
    m = ml.KMeans(n_clusters=2).fit(_RX)
    monkeypatch.setattr(rt, "_np", None)
    flat = pyarray("d", _RX.ravel().tolist())
    view = memoryview(flat).cast("B").cast("d", _RX.shape)
    got = m.predict(view)
    assert isinstance(got, ml.Array) and got.shape[0] == _RX.shape[0]
    with pytest.raises(TypeError):
        m.predict(_RX.tolist())  # a list is not laid out without numpy
    assert pickle.loads(pickle.dumps(got)) == got


# ---- E. ESTIMATORS: lifetime, pickling, copies, clone, parameters and scikit-learn's surface (old test_runtime.py,
# test_boundary_lifetime.py, test_boundary_pickle_clone.py, test_boundary_device.py, test_boundary_returned_objects.py,
# test_boundary_signatures.py get_params defaults). A copy's or a clone's ANSWERS are the core's (verify's model round
# trip, core/verify_run.mojo `_roundtrip_check`; the state blob cases of member_cases_core_forms.json and
# member_cases_csmoke_a.json); here the objects, handles, classes and what reaches the core.

#: (class, construction keywords, fit arguments): one estimator of each family the old boundary tests pickled
_FAMILIES = [
    ("Ridge", {"alpha": 1.0}, (_FX, _FY)),
    ("LogisticRegression", {"max_iter": 50}, (_FX, np.array([0, 1, 0, 1, 0, 1]))),
    ("KMeans", {"n_clusters": 2, "n_init": 1, "random_state": 7}, (_FX,)),
    ("PCA", {"n_components": 2}, (_FX,)),
    ("RandomForestClassifier", {"n_estimators": 3, "max_depth": 3, "random_state": 0}, (_FX, np.array([0, 1] * 3))),
    ("IsolationForest", {"n_estimators": 8, "random_state": 5}, (_FX,)),
    ("DBSCAN", {"eps": 1.5, "min_samples": 2, "prediction_data": True}, (_FX,)),
    ("MLPRegressor", {"hidden_layer_sizes": (3,), "max_iter": 5, "random_state": 7}, (_FX, _FY)),
]


@pytest.mark.parametrize("name, kw, fit", _FAMILIES, ids=[f[0] for f in _FAMILIES])
def test_pickle_copy_and_deepcopy_make_a_new_state_of_the_class(name, kw, fit):
    model = getattr(ml, name)(**kw).fit(*fit)
    gc.collect()  # (states earlier tests left to the collector are freed before the count, not inside it)
    before = live_states()
    for twin in (pickle.loads(pickle.dumps(model)), copy.copy(model), copy.deepcopy(model),
                 pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(model))))):
        assert type(twin) is type(model) and twin._handle != model._handle
        assert twin.__sklearn_is_fitted__()  # the fitted flag travels with the copy
        assert twin.get_params(deep=False).keys() == model.get_params(deep=False).keys()
        assert ("class=%s expected=%s" % (name, name)) in last_call() and last_call().startswith("load state_load")
        twin.close()
    gc.collect()  # (the inner copy of the pickle of a pickle is freed by its finalizer)
    assert live_states() == before
    # the copy outlives the original
    restored = pickle.loads(pickle.dumps(model))
    model.close()
    del model
    gc.collect()
    assert restored._handle != 0 and restored.__sklearn_is_fitted__()
    restored.close()


def _every_value_sent(params):
    """A value for each parameter that the adapter SENDS at construction (it sends only a value that is not its
    default object, `_Estimator._make`): None stays None (absent on both sides), every other value one of the same kind
    that differs. The stand-in holds and returns what it was given and knows no default (the core answers a default
    where none was given: member_cases_old_python.json py_an_unfitted_state_blob_answers_every_parameter), so a
    comparison of every parameter over it needs every parameter given."""
    out = {}
    for k, v in params.items():
        if v is None:
            out[k] = None
        elif type(v) is bool:
            out[k] = not v
        elif type(v) is int or isinstance(v, np.integer):  # (a NumPy integer the construction was given)
            out[k] = np.int64(int(v) + 1)
        elif type(v) is float or isinstance(v, np.floating):
            out[k] = float(v) + 0.5
        elif type(v) is str:
            out[k] = v + "_given"
        else:
            raise AssertionError("no sent value written for %s=%r" % (k, v))
    return out


def test_an_unfitted_estimator_pickles_unfitted():
    model = ml.RandomForestClassifier(n_estimators=np.int64(3), max_depth=None)
    restored = pickle.loads(pickle.dumps(model))
    assert type(restored) is ml.RandomForestClassifier and not restored.__sklearn_is_fitted__()
    assert restored.get_params(deep=False).keys() == model.get_params(deep=False).keys()
    # what the construction gave comes back from the loaded state
    assert restored.get_params(deep=False)["n_estimators"] == 3
    # (old test_boundary_pickle_clone.py test_an_unfitted_estimator_pickles_with_its_params: the values too, read from
    # the loaded state, whose blob carries the values the construction gave: here every parameter is given)
    given = _every_value_sent(model.get_params(deep=False))
    model = ml.RandomForestClassifier(**given)
    restored = pickle.loads(pickle.dumps(model))
    assert not restored.__sklearn_is_fitted__()
    assert restored.get_params(deep=False) == model.get_params(deep=False) == given
    # and a clone of the loaded state holds the same values
    assert restored.__sklearn_clone__().get_params(deep=False) == given


@pytest.mark.parametrize("name, kw, fit", _FAMILIES, ids=[f[0] for f in _FAMILIES])
def test_clone_is_a_new_unfitted_state_with_the_same_params(name, kw, fit):
    model = getattr(ml, name)(**kw).fit(*fit)
    clone = model.__sklearn_clone__()
    assert type(clone) is type(model) and clone._handle != model._handle
    assert not clone.__sklearn_is_fitted__() and model.__sklearn_is_fitted__()
    assert clone.get_params(deep=False) == model.get_params(deep=False)
    defaults = inspect.signature(type(model)).parameters
    for key, value in kw.items():
        # (a value given as its default object is not sent, so the core keeps none for it: KMeans' n_init=1)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value is not defaults[key].default:
            assert clone._core_param(key) == value  # the core's clone carries the named values
    assert clone.fit(*fit) is clone
    if name == "KMeans":
        model.n_init = 3  # (an attribute set after the fit: carried by the next clone)
        assert model.__sklearn_clone__()._core_param("n_init") == 3


def test_scikit_learns_clone_tags_and_check_is_fitted():
    # (old test_runtime.py test_sklearn_surface; test_boundary_pickle_clone.py test_scikit_learn_clone_and_check_is_
    # fitted: scikit-learn is required, never skipped)
    from sklearn.base import clone, is_classifier, is_regressor
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted
    m = ml.KMeans(n_clusters=2, random_state=7)
    c = clone(m)
    assert c is not m and c.get_params() == m.get_params()
    assert not is_classifier(m) and is_regressor(ml.LinearRegression()) and is_classifier(ml.LogisticRegression())
    with pytest.raises(NotFittedError):
        check_is_fitted(m)
    check_is_fitted(m.fit(_FX))
    copied = clone(m)
    assert not copied.__sklearn_is_fitted__()
    assert pickle.loads(pickle.dumps(copied)).get_params(deep=False).keys() == copied.get_params(deep=False).keys()


def test_close_twice_with_and_the_collector_free_each_state_once():
    # (old test_runtime.py test_close_is_idempotent_and_a_closed_estimator_refuses, test_the_collector_frees;
    # test_boundary_lifetime.py test_a_fitted_queried_model_is_collected_after_del)
    gc.collect()
    live, doubles = counts()
    for _ in range(50):
        ml.KMeans(n_clusters=2).fit(_FX)  # dropped at once: freed by their finalizers
    gc.collect()
    m = ml.KMeans(n_clusters=2).fit(_FX)
    m.predict(_FX)
    fin = m._finalizer
    ref = weakref.ref(m)
    assert fin.alive
    del m
    gc.collect()
    assert not fin.alive and ref() is None  # no reference cycle through a kept form or a cache
    assert counts() == (live, doubles)


def test_the_package_keeps_no_reference_to_a_fits_inputs():
    # (old test_boundary_lifetime.py test_the_callers_arrays_may_change_after_fit / test_a_call_leaves_the_callers_
    # inputs: whether the CORE keeps what it needs is its contract, checked in C (smoke_p3svm.h, smoke_fam2g.h); the
    # package holds no reference to X, y or sample_weight after the call)
    x, y, w = _FX.copy(), _FY.copy(), np.ones(6, np.float32)
    keep = [a.copy() for a in (x, y, w)]
    model = ml.Ridge().fit(x, y, sample_weight=w)
    assert all(np.array_equal(a, b) for a, b in zip((x, y, w), keep))  # nothing written
    refs = [weakref.ref(a) for a in (x, y, w)]
    del x, y, w
    gc.collect()
    assert all(r() is None for r in refs)
    assert model._handle != 0


def test_an_answer_keeps_its_bytes_after_the_model_is_dropped():
    # (old test_boundary_lifetime.py test_answers_keep_their_bytes_after_the_model_is_dropped)
    model = ml.Ridge().fit(_FX, _FY)
    held = model.predict(_FX)
    want = np.asarray(held).tobytes()
    model.close()
    del model
    gc.collect()
    assert np.asarray(held).tobytes() == want


def test_a_query_leaves_the_estimators_public_namespace():
    # (old test_boundary_lifetime.py)
    model = ml.DBSCAN(eps=0.25, min_samples=2, prediction_data=True).fit(_FX)
    before = dict(vars(model))
    model.predict(_FX[:2])
    assert before.keys() == vars(model).keys()
    assert all(vars(model)[name] is value for name, value in before.items())
    # (old test_boundary_lifetime.py: a second query of another shape, whose form the package keeps beside the first,
    # rebinds nothing either)
    model.predict(_FX[2:5])
    assert before.keys() == vars(model).keys()
    assert all(vars(model)[name] is value for name, value in before.items())


def test_fit_returns_the_model_predict_an_ndarray_and_score_a_python_float():
    # (old test_boundary_returned_objects.py: fit returns self, set_params returns it, get_params a dict, a query an
    # ndarray (not a list, not the package's Array when NumPy is installed), a score a Python float. The answers' dtypes
    # and values are the core's: verify)
    model = ml.Ridge()
    assert model.fit(_FX, _FY) is model
    assert type(model.get_params()) is dict
    assert model.set_params(alpha=2.0) is model
    p = model.predict(_FX)
    assert type(p) is np.ndarray and p.shape[0] == _FX.shape[0]
    # a SCALAR output (a score) is a Python float
    assert type(call("stub.ranks", result_object=True).r0) is float


def test_parameters_are_the_values_given_and_set():
    # (old test_runtime.py test_parameters; test_boundary_pickle_clone.py test_set_params_of_its_own_params_then_fit;
    # test_boundary_device.py the constructor run again and type(est)(**get_params()))
    m = ml.KMeans(n_clusters=2, random_state=7)
    record = last_call()
    assert m.get_params()["n_clusters"] == 2 and m._core_param("n_clusters") == 2
    rebuilt = type(m)(**m.get_params(deep=False))
    assert last_call() == record  # the same construction: only the values given are sent
    assert rebuilt.get_params(deep=False) == m.get_params(deep=False)
    assert m.set_params(**m.get_params(deep=False)) is m
    m.set_params(n_clusters=3)
    assert m._core_param("n_clusters") == 3 and m.get_params()["n_clusters"] == 3
    m.n_clusters = 4  # an attribute set: set_params of it
    assert last_call().startswith("set_params") and "integer=4" in line(last_call(), "value n_clusters")
    assert m.get_params()["n_clusters"] == 4
    with pytest.raises(TypeError, match="bogus_name"):
        gen.KMeans(bogus_name=1)  # Python's own words: the signature is scikit-learn's
    m.__init__(n_clusters=5)
    assert "construct KMeans" in last_call() and "integer=5" in line(last_call(), "value n_clusters")
    assert m.get_params()["n_clusters"] == 5
    assert repr(ml.KMeans(n_clusters=2, random_state=7)) == "KMeans(n_clusters=2, random_state=7)"
    assert repr(gen.KMeans()) == "KMeans()"


def test_get_params_keeps_a_raw_numpy_value_as_given():
    # (old test_boundary_value_forms.py test_get_params_keeps_a_raw_numpy_integer, test_feature_fraction_keeps_the_raw_
    # float_and_refuses_false's Python half)
    count = np.int64(3)
    model = ml.RandomForestClassifier(n_estimators=count, max_depth=None)
    assert model.get_params()["n_estimators"] is count and model.max_depth is None
    fraction = np.float64(.5000000000001)
    gb = ml.GradientBoosting(feature_fraction=fraction)  # (lane w520-s4: the CatBoost-named parameter is GradientBoosting's)
    assert gb.get_params()["feature_fraction"] is fraction
    gb.set_params(feature_fraction=.25)
    assert gb.get_params()["feature_fraction"] == .25


@pytest.mark.parametrize("cls", ["KMeans", "Ridge", "PCA", "LogisticRegression", "RandomForestClassifier"])
def test_device_is_sent_as_given_and_its_default_is_none(cls):
    # (old test_boundary_device.py: the signature's default None and get_params' value; a given device reaches the core
    # as its text, which refuses an unknown one in words (the conformance E records' device refusal, replayed by the C
    # program's column_conformance_case; member_cases_w260.json device_word_*); set_params returns self and
    # get_params answers the value; clone and pickle carry it as the core keeps it)
    klass = getattr(ml, cls)
    assert inspect.signature(klass.__init__).parameters["device"].default is None
    est = klass()
    assert est.get_params(deep=False)["device"] is None and "value device" not in last_call()
    est = klass(device="cpu")
    assert "kind=TEXT" in line(last_call(), "value device") and "text=cpu" in line(last_call(), "value device")
    assert est.get_params(deep=False)["device"] == "cpu"
    assert est.__sklearn_clone__().get_params(deep=False)["device"] == "cpu"
    assert est.set_params(device=None) is est and est.get_params(deep=False)["device"] is None
    assert type(est)(**est.get_params(deep=False)).get_params(deep=False)["device"] is None


# Classes whose constructor needs data its signature cannot name (every keyword defaults to None, yet one must be given:
# ImportedTreeModel takes exactly one of model_file and model_str; the tokenizers a vocabulary), as the old
# test_boundary_device.py left them out
_NEEDS_DATA = frozenset(("ImportedTreeModel", "BpeTokenizer"))


def _device_classes():
    # (the package's generated classes, gen.ESTIMATORS: the stand-in describes no estimator by count, so
    # ml.estimator_names(), the library's own list, is empty over it)
    rows = []
    for name in sorted(set(gen.ESTIMATORS)):
        cls = getattr(ml, name, None)
        if not isinstance(cls, type) or "device" not in getattr(cls, "_PARAMS", ()) or name in _NEEDS_DATA:
            continue
        try:
            parameters = inspect.signature(cls.__init__).parameters
        except (TypeError, ValueError):
            continue
        if "device" not in parameters:
            continue
        required = [p.name for p in list(parameters.values())[1:]
                    if p.default is p.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
        if not required:
            rows.append(pytest.param(cls, id=name))
    return rows


_DEVICE_CLASSES = _device_classes()


def test_the_device_table_is_not_empty():
    # (old test_boundary_device.py)
    assert _DEVICE_CLASSES, "no estimator class takes device="


@pytest.mark.parametrize("cls", _DEVICE_CLASSES)
def test_every_device_class_defaults_to_none_and_sends_a_given_device_as_given(cls):
    # (old test_boundary_device.py over EVERY class whose constructor takes device and needs no other argument:
    # test_the_signature_default_is_none_and_get_params_returns_it, the adapter halves of
    # test_unknown_device_is_refused_in_words, test_a_refused_set_params_leaves_the_estimator,
    # test_clone_and_pickle_carry_the_device and test_a_constructor_run_again_keeps_the_rule: the default None is no value
    # sent; each value is sent as given, at construction, by set_params and by __init__ run again (the core refuses an
    # unknown one in its words: member_cases_w260.json device_word_*, member_cases_old_python.json py_a_device_given_as_
    # bytes_is_refused_naming_device, py_a_refused_device_set_params_leaves_the_device, the E records' device refusal);
    # get_params, a rebuild from it, the clone and pickle carry the device)
    assert inspect.signature(cls.__init__).parameters["device"].default is None
    est = cls()
    assert est.get_params(deep=False)["device"] is None and "value device" not in last_call()
    for bad, word in (("tpu", "text=tpu"), ("GPU", "text=GPU"), (" cpu", "text= cpu"), ("None", "text=None"),
                      (0, "kind=INT"), (False, "kind=BOOL"), (b"cpu", "kind=BYTES")):
        cls(device=bad)
        assert word in line(last_call(), "value device"), (bad, last_call())
    cls(device="")
    assert "kind=TEXT" in line(last_call(), "value device")
    if hasattr(est, "set_params"):
        assert est.set_params(device="tpu") is est  # (the stand-in takes it: the core refuses it in words)
        assert last_call().startswith("set_params") and "text=tpu" in line(last_call(), "value device")
        assert est.set_params(device=None) is est and est.get_params(deep=False)["device"] is None
    for device in (None, "cpu"):
        made = cls(device=device)
        assert made.get_params(deep=False)["device"] == device
        assert type(made)(**made.get_params(deep=False)).get_params(deep=False)["device"] == device
        clone = getattr(made, "__sklearn_clone__", None)
        if clone is not None:
            assert clone().get_params(deep=False)["device"] == device
        state_dict = getattr(gen, "_M_%s_state_dict" % type(made).__name__, None)
        if "_reduce_from_state" in type(made).__reduce__.__code__.co_names and state_dict is not None \
                and state_dict.refused is not None:
            # a class pickled as its get_params() and its state_dict() (`_reduce_from_state`: the recurrent models,
            # GradScaler, RandomStream) whose state_dict the stand-in does not answer: pickling's own rebuild from the
            # params it carries (an unfitted model's state_dict is the core's NotFittedError, so its state is None)
            rebuilt = rt._rebuild_from_state(type(made), made.get_params(deep=False), None)
            assert type(rebuilt) is type(made) and rebuilt.get_params(deep=False)["device"] == device
        else:
            assert pickle.loads(pickle.dumps(made)).get_params(deep=False)["device"] == device
    made.__init__(device="tpu")
    assert last_call().startswith("construct ") and "text=tpu" in line(last_call(), "value device")
    made.__init__()
    assert "value device" not in last_call() and made.get_params(deep=False)["device"] is None


def test_a_model_file_is_read_by_the_package_and_its_bytes_reach_the_core(tmp_path):
    # (old test_runtime.py test_save_and_load_through_the_core_model_file's Python half: the path read here, the bytes
    # and the class checked by the core; the loaded model's answers are verify's round trip)
    m = ml.KMeans(n_clusters=2).fit(_FX)
    path = tmp_path / "kmeans.mojolearn"
    m.save(path)
    loaded = gen.KMeans.load(path)
    assert type(loaded) is gen.KMeans and loaded._fitted and loaded._handle != m._handle
    assert "class=KMeans expected=KMeans" in last_call()
    assert type(gen.KMeans.load_bytes(m.save_bytes())) is gen.KMeans
    with pytest.raises(ValueError, match="device"):
        gen.KMeans.load(path, device="tpu")  # the core's device word refuses it
    with pytest.raises(TypeError, match="not a"):
        gen.Ridge.load(path)  # the file of another class: refused in the core's words
    calls = []
    with pytest.raises((TypeError, ValueError)):
        gen.KMeans.load(_Protocol(calls))
    assert calls == []


def test_a_user_subclass_keeps_its_own_parameters():
    # (old test_runtime.py; a deepcopy's core parameters are read from the loaded state: the core's)
    class Tagged(gen.KMeans):
        def __init__(self, n_clusters=2, random_state=7, tag="t"):
            super().__init__(n_clusters=n_clusters, random_state=random_state)
            self.tag = tag

    m = Tagged(tag="x")
    assert m.get_params()["tag"] == "x"
    m.set_params(tag="y")
    assert m.tag == "y"
    c = m.__sklearn_clone__()
    assert type(c) is Tagged and c.tag == "y" and c.get_params()["n_clusters"] == 2
    d = copy.deepcopy(m)
    assert type(d) is Tagged and d.tag == "y"


def test_named_members_of_a_list_parameter():
    # (old test_runtime.py: scikit-learn's _BaseComposition surface; the deep keys "lr", "lr__C" are the core's
    # (mojolearn_estimator_param_names); over the stand-in, which keeps only the keys it was given, what is SENT)
    inner = ml.LogisticRegression()
    v = ml.VotingClassifier(estimators=[("lr", inner)])
    got = line(last_call(), "value estimators")
    assert "kind=ESTIMATOR_LIST" in got and "count=1" in got, got
    assert v.get_params(deep=False)["estimators"][0][1] is inner
    assert v.set_params(**{"lr__C": 2.0}) is v
    assert last_call().startswith("set_params") and "value lr__C" in last_call()


def test_a_nested_estimator_is_sent_as_its_handle():
    # (old test_runtime.py test_nested_estimators_are_state_handles: the meta's judgment of it is the core's)
    inner = ml.Ridge()
    for meta, param in (("BaggingRegressor", "estimator"), ("GridSearchCV", "estimator"), ("RFE", "estimator"),
                        ("SplitConformalRegressor", "estimator"), ("IterativeImputer", "estimator")):
        extra = {"param_grid": {"alpha": [1.0]}} if meta == "GridSearchCV" else {}
        outer = getattr(ml, meta)(**{param: inner}, **extra)
        assert ("handle=%d" % inner._handle) in line(last_call(), "value " + param)
        assert outer._handle != 0
    inner.close()  # cloned at construction: the outer estimators do not need it


def test_a_random_stream_is_sent_as_a_seed_by_its_handle():
    # random_state=RandomStream(42): the stream's state handle, which the core draws from; never read or copied here
    rng = ml.RandomStream(42)
    kf = ml.KFold(n_splits=3, shuffle=True, random_state=rng)
    got = line(last_call(), "value random_state")
    assert "kind=ESTIMATOR" in got and ("handle=%d" % rng._handle) in got, got
    assert kf.get_params()["random_state"] is rng
    assert kf.__sklearn_clone__().get_params()["random_state"] is rng  # the clone shares the stream, as the core's does
    ml.KFold(n_splits=3, shuffle=True).set_params(random_state=rng)
    assert ("handle=%d" % rng._handle) in line(last_call(), "value random_state")


def test_lent_buffers_outlive_a_nested_estimators_set_params():
    # (old test_runtime.py)
    est = ml.KMeans(n_clusters=2)
    fake = np.arange(4, dtype=np.float64)
    est.__dict__["_lent"]["fake"] = [fake]
    named = rt._Named()
    rt._pack(named, b"estimator", est, "")
    held = named.keep[-1]
    assert held[0] is est and any(x is fake for group in held[1] for x in group)
    est.__dict__["_lent"].pop("fake")
    assert any(x is fake for group in held[1] for x in group)


def test_used_device_and_mode_are_the_libraries():
    # (old test_runtime.py test_core_version_numeric_mode_and_vendor_used; test_boundary_returned_objects.py
    # test_vendor_used_answers_the_same_for_either_mode)
    col = ml.column()
    m = ml.KMeans(n_clusters=2)  # needs no fit
    assert m.numeric_mode_used() == col["numeric_mode"] and m.vendor_used() == col["vendor"]
    rsf = ml.RandomSurvivalForest()
    assert rsf.vendor_used(numeric_mode="fast") == rsf.vendor_used() == rsf.vendor_used(numeric_mode="identical")


# ---- F. the package's own Python helpers (old test_runtime.py adapt2 cases): layout only, no core call

def test_the_digest_encoder_writes_the_cores_structure_text():
    tree, items, whole = rt._digest_tree([None, True, 3, "ab", b"\x00\x01", 1.0, {"k": np.asarray([1, 2], np.int32)}])
    kinds = [w & 255 for w in tree.words[0::2]]
    assert whole is None and len(items) == 1 and tree.texts[5] == b"\x00\x01" and tree.words[2 * 5 + 1] == 3
    assert kinds == [20, 4, 2, 0, 3, rt._TREE_BYTES, 1, 22, 3, 23]
    assert rt._digest_tree(np.asarray([1.0, 2.0]))[2] is not None

    class Box:
        def __init__(self):
            self.mask = np.asarray([True, False])
            self._private = 1

    tree, items, _whole = rt._digest_tree(Box())
    assert tree.words[0] == rt._TREE_RECORD | (2 << 8) and tree.texts[0] == b"Box" and items[0].dtype == np.bool_


def test_a_text_array_has_one_axis_of_values():
    # lane w675 (item 4): a function's TEXT array is one list of str, as every other language sends it (rank 1; the
    # header's rank 2 is [values, bytes], never a second axis): numpy's 1-D str array is digest's TEXT value; an (n, 1)
    # column goes as its n values; any other 2-D array of str as its rows x cols DESCRIBED texts, which the core takes as
    # the labels of several outputs or refuses (src/capi/tests/function_conformance_model_selection.json)
    words = np.asarray(["a", "bb", ""])
    tree, items, whole = rt._digest_tree(words)
    assert tree is None and items is None and whole is words
    found, rank, shape = rt._function_array(words, "value")
    assert found.dtype == rt.DTYPE_TEXT and rank == 1 and shape == (3,)
    for column in (np.asarray([["a"], ["bb"]]), np.asarray([["a"], ["bb"]], dtype=object)):
        found, rank, shape = rt._function_array(column, "value")
        assert found.dtype & 255 == rt.DTYPE_TEXT and rank == 1 and shape == (2,)
        assert rt._descriptor(found).rank == 1 and rt._descriptor(found).extents[0] == 2
    for matrix in (np.asarray([["a", "b"], ["c", "d"]]), [["a", "b"], ["c", "d"]]):
        found, rank, shape = rt._function_array(matrix, "y")
        d = rt._descriptor(found)
        assert found.dtype == rt.LAYOUT_STRIDED | rt.DTYPE_TEXT and rank == 2 and shape == (2, 2)
        assert (d.rank, d.extents[0], d.extents[1], d.count) == (2, 2, 2, 8)
    with pytest.raises(ValueError, match=r"digest\(\): a 2-dimensional array of str is not hashed"):
        rt._digest_tree(np.asarray([["a", "b"], ["c", "d"]]))


def test_a_flat_dict_nests_and_flattens_back():
    nested = rt._nest_flat({"state.0.exp_avg": np.asarray([1.0, 2.0], np.float32), "param_groups.0.lr": 0.5,
                            "param_groups.0.betas.0": 0.9, "param_groups.0.betas.1": 0.99,
                            "@nesting": ["param_groups.0.betas", "param_groups"], "@nesting_forms": [2, 1],
                            "@nesting_counts": [2, 1]})  # (the core's order: the deepest path first)
    assert list(nested["state"][0]["exp_avg"]) == [1.0, 2.0] and nested["param_groups"][0]["lr"] == 0.5
    assert nested["param_groups"][0]["betas"] == (0.9, 0.99)
    arrays, numbers = rt._flatten_dict({"state": {0: {"exp_avg": np.zeros(2, np.float32)}},
                                        "param_groups": {0: {"lr": 0.5, "betas": (0.9, 0.99)}}})
    assert list(arrays) == ["state.0.exp_avg"]
    assert numbers == {"param_groups.0.lr": 0.5, "param_groups.0.betas.0": 0.9, "param_groups.0.betas.1": 0.99}


def test_held_groups_names_dict_tensor_ids_and_fit_arrays():
    a, b = np.zeros(2, np.float32), np.ones(3, np.float32)
    held, block, trees = rt._held_block([a, b], "params", None)
    assert held[0] is a and held[1] is b and block[0][1] is a and block[1][1] is b and trees is None
    groups = [{"params": [a], "lr": 0.1}, {"params": [b]}]
    held, block, trees = rt._held_block(groups, "params", "ParamGroup")
    assert held[0] is a and held[1] is b and block is None and trees["params"] is groups
    named, arrays = rt._Named(), []
    rt._pack_tree(named, b"params", groups, arrays)
    assert named.kinds == [rt._TREE_KIND] and named.integers == [11] and arrays[0] is a and arrays[1] is b
    assert rt._names_dict({"names": ["w", "b"], "b": 2, "w": 1}, "names") == {"w": 1, "b": 2}
    assert rt._is_tensor_id(3) and rt._is_tensor_id([1, 2]) and not rt._is_tensor_id(True) and not rt._is_tensor_id(a)
    assert rt._with_arrays(None, (("graph", None),)) is None
    given = rt._with_arrays([(b"k", 1, "")], (("graph", a),))
    assert given[0] == (b"k", 1, "") and given[1][0] == b"graph" and given[1][1] is a and given[1][2] == "array"
    assert rt._given_value(given, "graph") is a and rt._given_value(given, "other") is None
    assert rt._kw_given(None, {"w": a}, "array") == [(b"w", a, "array")]
    assert rt._kw_given(None, {"w": a}) == [(b"w", a, "")]
    assert rt._tuple_items(None, (1, 2)) == (1, 2) and rt._tuple_items(a, (1, 2))[0] is a


def test_an_array_the_core_writes_is_never_a_framework_copy_or_a_read_view(registered):
    # lane w701 (nn.init / clip_grad_norm_ / an optimizer's params joined with the direct DLPack form): a tensor its
    # library never lets be written (JAX; here "standin", which is not in _FRAMEWORK_WRITES) is refused before the call,
    # as is a read-only buffer; a writable host tensor of torch / MAX passes
    a = np.zeros(3, np.float32)
    for obj in (_OnDevice(a), _OnDevice(a, kind=2)):
        with pytest.raises(TypeError, match="tensor is written in place, and this array of standin cannot be"):
            rt._inplace_writable(obj, "nn.init.zeros_", "tensor")
        with pytest.raises(TypeError, match="params is written in place"):
            rt._held_block([a, obj], "params", None)
        with pytest.raises(TypeError, match="params is written in place"):
            rt._group_arrays({"params": [obj]})
    m, keep = _tensor(a, 2)
    on_device = _OnDevice(a, kind=2, capsule=_device_capsule(m))
    finished = []
    before = rt._DEVICE_WRITES.pop("max", None)
    rt._DEVICE_CLASSES[_OnDevice] = "max"
    try:
        assert rt._inplace_writable(_OnDevice(a), "nn.init.zeros_", "tensor") is None
        with pytest.raises(TypeError, match="a host copy would be written instead"):
            rt._inplace_writable(on_device, "nn.init.zeros_", "tensor")
        # lane w701a: a device tensor of a library that lets it be written goes as itself (the direct DLPack form, no
        # host copy) once its library finished its queued work on it, and the call answers the tensor itself; the core
        # writes it where it lies or refuses it in its words (the native check nn_init_check)
        rt._DEVICE_WRITES["max"] = finished.append
        found, rank, shape = rt._inplace_writable(on_device, "nn.init.zeros_", "tensor")
        assert found.addr == ctypes.addressof(m) and found.dtype == rt.LAYOUT_DLPACK and not found.copied
        assert (rank, shape) == (0, ()) and finished == [on_device]
        assert ml.nn.init.zeros_(on_device) is on_device and finished == [on_device, on_device]
        assert line(last_call(), "array tensor").startswith("array tensor layout=dlpack layout=device dtype=F32")
        # lane w701b: an optimizer's parameters likewise: the estimator keeps the tensor itself, and the block carries it
        # in the direct form; add_param_group's too
        held, block, trees = rt._held_block([on_device], "params", None)
        assert held[0] is on_device and trees is None and type(block[0][1]) is rt._DeviceArray
        assert block[0][1].managed == ctypes.addressof(m) and finished == [on_device] * 3
        assert rt._group_arrays({"params": [on_device]})[0] is on_device
        # a method's array block: an array the call writes (role INOUT) goes as itself, and the arrays it reads beside it
        # do too; with a host array written, a read device array is its library's host copy, as before
        inout = ("params", rt._ARRAY_INOUT_ROLE, (), False, True)
        reads = ("grads", 0, (), False, True)
        n, _keys, _at, _ranks, _shapes, dtypes, keep = rt._block_arrays((inout, reads), ([on_device], [on_device]))
        assert n == 2 and dtypes[0] == rt.LAYOUT_DLPACK and dtypes[1] == rt.LAYOUT_DLPACK
        # (lane w711: both tensors lie on one device: its library's queued work is waited for ONCE a call)
        assert finished == [on_device] * 4 and sum(type(k) is rt._DeviceArray for k in keep) == 2
        n, _keys, _at, _ranks, _shapes, dtypes, keep = rt._block_arrays((inout,), ([a],))
        assert n == 1 and dtypes[0] == rt.DTYPE_F32 | rt.ARRAY_INOUT and finished == [on_device] * 4
        # lane w703c: a method that only reads gradients where they lie (step_all_reduce, grads_to_device) lends them too
        n, _keys, _at, _ranks, _shapes, dtypes, keep = rt._block_arrays((reads,), ([on_device],), lent=True)
        assert n == 1 and dtypes[0] == rt.LAYOUT_DLPACK and type(keep[4]) is rt._DeviceArray
        assert finished == [on_device] * 5
        assert {b"step_all_reduce", b"grads_to_device"} == rt._DEVICE_READ_METHODS
    finally:
        rt._DEVICE_CLASSES[_OnDevice] = "standin"
        rt._DEVICE_WRITES.pop("max", None)
        if before is not None:
            rt._DEVICE_WRITES["max"] = before
    # lane w701a: a lent tensor goes to the core, which refuses one lent from a read-only array (the mark in the record)
    # and writes one lent from a writable array where that array lies
    fixed = np.zeros(3, np.float32)
    fixed.flags.writeable = False
    for source, mark in ((a, False), (fixed, True)):
        with ml.dlpack_lend(source) as lent:
            assert rt._inplace_writable(lent, "nn.init.zeros_", "tensor") is None
            assert ("read_only=1" in line(call("stub.echo", (("a", lent),)), "array a")) is mark
    with pytest.raises(ValueError, match="read-only"):
        rt._inplace_writable(bytes(12), "nn.init.zeros_", "tensor")
    rt._inplace_writable(a, "nn.init.zeros_", "tensor")


def test_a_call_given_out_answers_the_callers_own_array(monkeypatch):
    # lane w701b: the core answers no RESULT for a call given `out` (the values are in that array): the answer is the
    # caller's array itself, as SciPy's ufuncs return it (was None); a call without one is untouched
    monkeypatch.setattr(rt, "_function_call_body", lambda f, arrays, values, outs=(): None)
    x, out = np.zeros(2), np.empty(2)
    assert ml.special.expit(x, out=out) is out and ml.special.expit(x) is None


def test_torch_group_dicts_are_the_construction_groups_with_counts():
    # lane w667 (task O): torch's params=[{'params': [...], 'lr': ...}] is the construction's `groups` (each dict with
    # its arrays' count, the core lifting it into a ParamGroup) and the arrays in group order; add_param_group's dict
    # gives its arrays and a list of one dict with their count
    a, b, c = np.zeros(2, np.float32), np.ones(3, np.float32), np.ones(1, np.float32)
    params, groups = rt._groups_of([{"params": [a, b], "lr": 0.1}, {"params": c}], None)
    assert params[0] is a and params[1] is b and params[2] is c and len(params) == 3
    assert groups == [{"params": 2, "lr": 0.1}, {"params": 1}]
    plain, none = rt._groups_of([a, b], None)
    assert plain[0] is a and plain[1] is b and none is None
    try:
        rt._groups_of([{"params": [a]}], [{"params": 1}])
        raise AssertionError("groups given both ways were taken")
    except TypeError as e:
        assert "not both" in str(e)
    assert rt._group_arrays({"params": [a, b]})[1] is b and rt._group_arrays({"params": c})[0] is c
    assert rt._group_value({"params": [a, b], "lr": 0.5}) == [{"params": 2, "lr": 0.5}]
    assert rt._group_value({"lr": 0.5}) == [{"lr": 0.5}]


def test_the_nested_reader_decodes_the_key_segments_and_an_empty_mapping():
    fields = {"d.a%2Eb": 1.0, "d.%s7": 2.0, "d.%i-1": 3.0, "d.%r0%2E5": 4.0, "d.%T": 5.0, "d.%N": 6.0, "d.3": 7.0,
              "d.x%25y": 8.0, "@nesting": ["e", "f.g"], "@nesting_forms": [3, 3], "@nesting_counts": [0, 0]}
    got = rt._nest_flat(fields)
    assert got["d"] == {"a.b": 1.0, "7": 2.0, -1: 3.0, 0.5: 4.0, True: 5.0, None: 6.0, 3: 7.0, "x%y": 8.0}
    assert got["e"] == {} and got["f"] == {"g": {}}


def test_a_key_segment_crosses_into_the_core_once_not_once_per_read(monkeypatch):
    # (AGENTS.md "No refactor adds cost on a hot path": the old decoder was pure Python; a read repeated in a user's loop
    # makes no core call for a segment already decoded, and a prefix shared by fields is decoded once)
    rt._segment.cache_clear()
    calls = []
    real = rt._result_key

    def counted(*args):
        calls.append(args[1])
        return real(*args)

    monkeypatch.setattr(rt, "_result_key", counted)
    fields = {"d.a%2Eb": 1.0, "d.c": 2.0}
    for _ in range(3):
        assert rt._nest_flat(fields) == {"d": {"a.b": 1.0, "c": 2.0}}
    # "d" once, "a%2Eb" twice (its length, then its changed text), "c" once; nothing on the second and third reads
    assert len(calls) == 4, calls
    rt._segment.cache_clear()


# ---- G. the package's load, signatures, public names, module layout and docstrings (old test_rocm_runtime.py,
# test_runtime.py loading / ABI / module layout, test_boundary_signatures.py, test_parallel_docstrings.py,
# test_boundary_lifetime.py the import of no framework): the package's own Python, generated from the schema

class _Fn:
    def __init__(self, rc, text):
        self.rc, self.text = rc, text

    def __call__(self, libdir, explicit, out, cap):
        out.value = self.text.encode()
        return self.rc


class _Note:
    def __init__(self, text):
        self.text = text

    def __call__(self, out, cap):
        out.value = self.text.encode()
        return 1 if self.text else 0


class _Sel:
    def __init__(self, rc, text, note=""):
        self.mojolearn_select_library = _Fn(rc, text)
        self.mojolearn_select_note = _Note(note)


def _selector(monkeypatch, rc, text, note=""):
    monkeypatch.setattr(rt.os.path, "isfile", lambda p: True)
    monkeypatch.setattr(rt, "_open", lambda p: _Sel(rc, text, note))


def test_the_selectors_rc0_answers_the_library_name(monkeypatch):
    _selector(monkeypatch, 0, "mojolearn_core_gfx942_identical")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rt._choose("/lib", "") == "mojolearn_core_gfx942_identical"


def test_the_selectors_message_of_a_fall_back_is_one_python_warning(monkeypatch):
    note = "mojolearn: using the CPU library (mojolearn_core), not the GPU library mojolearn_core_metal_identical: why"
    _selector(monkeypatch, 0, "mojolearn_core", note)
    with pytest.warns(RuntimeWarning) as said:
        assert rt._choose("/lib", "") == "mojolearn_core"
    assert [str(w.message) for w in said] == [note]


def test_the_selectors_rc2_is_the_rocm_conflict(monkeypatch):
    _selector(monkeypatch, 2, "mojolearn: this process already has a ROCm runtime loaded")
    with pytest.raises(rt.RocmRuntimeConflict) as info:
        rt._choose("/lib", "")
    assert "ROCm runtime loaded" in str(info.value)
    assert isinstance(info.value, ImportError)


def test_the_selectors_rc1_is_a_library_error_not_the_rocm_class(monkeypatch):
    _selector(monkeypatch, 1, "Mojolearn's Linux files are built for x86-64-v3 CPUs")
    with pytest.raises(rt.LibraryError) as info:
        rt._choose("/lib", "")
    assert not isinstance(info.value, rt.RocmRuntimeConflict)
    assert "x86-64-v3" in str(info.value)


def test_no_selector_takes_the_explicit_name_or_the_cpu_library(monkeypatch):
    monkeypatch.setattr(rt.os.path, "isfile", lambda p: False)
    assert rt._choose("/lib", "") == "mojolearn_core"
    assert rt._choose("/lib", "mojolearn_core_sm_80_fast") == "mojolearn_core_sm_80_fast"


class _FakeEntry:
    def __init__(self, value):
        self.value = value

    def __call__(self, *args):
        return self.value


class _FakeLibrary:
    """A library object with only some entries (the round-two failure: an older ABI's library)."""

    def __init__(self, abi):
        self.mojolearn_core_abi_version = _FakeEntry(abi)


def test_abi_version_is_read_first_and_a_missing_entry_is_named():
    from mojolearn_capi import _generated_constants as K
    abi = rt.RUNTIME_ABI
    assert rt._library_abi(rt._LIB) == K.ABI_VERSION == abi
    with pytest.raises(rt.LibraryError) as info:
        rt._library_abi(_FakeLibrary(abi - 1))
    assert "version %d" % (abi - 1) in str(info.value) and "needs version %d" % abi in str(info.value)
    with pytest.raises(rt.LibraryError) as info:
        rt._declare(_FakeLibrary(abi), abi)
    text = str(info.value)
    first = next(name for name in rt._SIGNATURES if not hasattr(_FakeLibrary(abi), name))
    assert "reports C API version %d" % abi in text and ("has no %s," % first) in text


def test_the_column_and_the_estimator_names():
    col = ml.column()
    assert col["device"] in ("cpu", "gpu")
    assert col["numeric_mode"] in ("identical", "fast")
    assert col["vendor"] in ("cpu", "metal", "cuda", "hip")
    assert "KMeans" in gen.ESTIMATORS and ml.KMeans is gen.KMeans


def test_the_old_module_layout():
    assert isinstance(gen.MODULES, dict)
    for module, names in gen.MODULES.items():
        sub = ml
        for part in module.split("."):  # driver-loop: over the module path's parts
            sub = getattr(sub, part)
        for name in names:
            if name in gen.ESTIMATORS:
                assert getattr(sub, name) is getattr(ml, name)
            else:
                assert callable(getattr(sub, name))
    from mojolearn_capi.linear_model import Ridge
    assert Ridge is ml.Ridge
    from mojolearn_capi.naive_bayes import GaussianNB
    assert GaussianNB is ml.GaussianNB


_CONV = ["self", "x", "weight", "bias", "stride", "padding", "dilation", "groups"]
_TRANSPOSE = ["self", "x", "weight", "bias", "stride", "padding", "output_padding", "groups", "dilation"]
_MAX = ["self", "x", "kernel_size", "stride", "padding", "dilation", "ceil_mode", "return_indices"]
_AVG = ["self", "x", "kernel_size", "stride", "padding", "ceil_mode", "count_include_pad", "divisor_override"]

#: the reference APIs' names (PyTorch's functional ops, ONNX's ScatterND / NonMaxSuppression), as the old
#: test_boundary_signatures.py pinned them
SESSION_OPS = [
    ("conv1d", _CONV), ("conv2d", _CONV), ("conv3d", _CONV),
    ("conv_transpose1d", _TRANSPOSE), ("conv_transpose2d", _TRANSPOSE), ("conv_transpose3d", _TRANSPOSE),
    ("sequence_mask", ["self", "lengths", "max_length"]),
    # lane w642b (N6): torch's dim / keepdim, NumPy's axis / keepdims their keyword-only aliases
    ("topk", ["self", "x", "k", "dim", "largest", "sorted", "axis"]),
    ("gather", ["self", "x", "dim", "index", "axis"]),
    ("logsumexp", ["self", "x", "dim", "keepdim", "axis", "keepdims"]),
    ("sum", ["self", "x", "dim", "keepdim", "axis", "keepdims"]),
    ("var", ["self", "x", "dim", "correction", "keepdim", "axis", "keepdims"]),
    ("softmax", ["self", "x", "dim", "axis"]),
    ("cat", ["self", "tensors", "dim", "axis"]),
    ("permute", ["self", "x", "dims", "axes"]),
    ("sort", ["self", "x", "dim", "descending", "axis"]),
    ("leaky_relu", ["self", "x", "negative_slope"]),
    ("hardsigmoid", ["self", "x", "alpha", "beta"]),
    ("hardswish", ["self", "x"]),
    ("randperm", ["self", "n", "seed", "epoch"]),
    # torch.nn.functional.cross_entropy's order, then Mojolearn's keyword-only probabilities and position_weight
    ("cross_entropy", ["self", "input", "target", "weight", "size_average", "ignore_index", "reduce", "reduction",
                       "label_smoothing", "probabilities", "position_weight"]),
    ("max_pool1d", _MAX), ("max_pool2d", _MAX), ("max_pool3d", _MAX),
    ("avg_pool1d", _AVG[:-1]), ("avg_pool2d", _AVG), ("avg_pool3d", _AVG),
    ("adaptive_avg_pool1d", ["self", "x", "output_size"]),
    ("adaptive_avg_pool2d", ["self", "x", "output_size"]),
    ("adaptive_avg_pool3d", ["self", "x", "output_size"]),
    ("adaptive_max_pool1d", ["self", "x", "output_size", "return_indices"]),
    ("adaptive_max_pool2d", ["self", "x", "output_size", "return_indices"]),
    ("interpolate", ["self", "x", "size", "scale_factor", "mode", "align_corners", "recompute_scale_factor",
                     "antialias"]),
    ("pixel_shuffle", ["self", "x", "upscale_factor"]),
    ("pixel_unshuffle", ["self", "x", "downscale_factor"]),
    # lane w642 (PyTorch alignment N5): torch.nn.functional.pad, torch.take, torch.flatten, torch.argmax / argmin
    # (then Mojolearn's keyword-only int32 and NumPy's aliases), torch.eq and torch.equal
    ("pad", ["self", "input", "pad", "mode", "value"]),
    ("take", ["self", "input", "index"]),
    ("flatten", ["self", "input", "start_dim", "end_dim"]),
    ("argmax", ["self", "input", "dim", "keepdim", "int32", "axis", "keepdims"]),
    ("argmin", ["self", "input", "dim", "keepdim", "int32", "axis", "keepdims"]),
    ("eq", ["self", "input", "other"]),
    ("equal", ["self", "input", "other"]),
    ("batch_norm", ["self", "input", "running_mean", "running_var", "weight", "bias", "training", "momentum", "eps"]),
    ("group_norm", ["self", "input", "num_groups", "weight", "bias", "eps"]),
    ("instance_norm", ["self", "input", "running_mean", "running_var", "weight", "bias", "use_input_stats",
                       "momentum", "eps"]),
    ("prelu", ["self", "input", "weight"]),
    ("mish", ["self", "input"]),
    ("multihead_attention", ["self", "query", "key", "value", "num_heads", "in_proj_weight", "in_proj_bias",
                              "out_proj_weight", "out_proj_bias", "key_lengths", "attn_mask", "is_causal",
                              "dropout_p", "training", "seed", "counter"]),
    ("positional_encoding", ["self", "x", "dropout_p", "training", "seed", "counter"]),
    ("smooth_l1_loss", ["self", "input", "target", "reduction", "beta"]),
    ("nll_loss", ["self", "input", "target", "weight", "ignore_index", "reduction"]),
    ("kl_div", ["self", "input", "target", "reduction", "log_target"]),
    ("binary_cross_entropy_with_logits", ["self", "input", "target", "weight", "reduction", "pos_weight"]),
    ("ctc_loss", ["self", "log_probs", "targets", "input_lengths", "target_lengths", "blank", "reduction",
                  "zero_infinity"]),
    ("selective_scan", ["self", "u", "delta", "A_log", "B", "C", "D"]),
    ("ssd_scan", ["self", "x", "dt", "A_log", "D"]),
    ("trapezoid_scan", ["self", "v", "k", "q", "dt", "A", "trap", "D", "heads"]),
    ("mse_loss", ["self", "input", "target", "reduction", "weight"]),
    ("l1_loss", ["self", "input", "target", "reduction", "weight"]),
    # lane w642 (PyTorch alignment N4): torch.nn.functional's names and positional orders
    ("huber_loss", ["self", "input", "target", "reduction", "delta", "weight"]),
    ("embedding", ["self", "input", "weight", "padding_idx", "max_norm", "norm_type", "scale_grad_by_freq",
                   "sparse"]),
    ("layer_norm", ["self", "input", "normalized_shape", "weight", "bias", "eps"]),
    ("rms_norm", ["self", "input", "normalized_shape", "weight", "eps"]),
    ("attention", ["self", "query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"]),
    ("lstm", ["self", "x", "weight_ih", "weight_hh", "bias_ih", "bias_hh", "h_0", "c_0", "lengths", "reverse",
              "return_state", "weight_hr"]),
    ("gru", ["self", "x", "weight_ih", "weight_hh", "bias_ih", "bias_hh", "h_0", "lengths", "reverse",
             "return_state"]),
    ("rnn", ["self", "x", "weight_ih", "weight_hh", "bias_ih", "bias_hh", "h_0", "lengths", "reverse",
             "return_state"]),
    ("scatter_add", ["self", "x", "dim", "index", "src"]),
    ("segment_sum", ["self", "data", "segment_ids", "num_segments"]),
    ("segment_mean", ["self", "data", "segment_ids", "num_segments"]),
    ("segment_max", ["self", "data", "segment_ids", "num_segments"]),
    ("scatter_nd", ["self", "data", "indices", "updates", "reduction"]),
    ("non_max_suppression", ["self", "boxes", "scores", "max_output_boxes_per_class", "iou_threshold",
                             "score_threshold", "center_point_box"]),
]


@pytest.mark.parametrize("name,expected", SESSION_OPS, ids=[s[0] for s in SESSION_OPS])
def test_session_op_parameter_names(name, expected):
    assert list(inspect.signature(getattr(ml.ops.Session, name)).parameters) == expected


def test_pool_defaults_are_torchs():
    p = inspect.signature(ml.ops.Session.avg_pool2d).parameters
    assert (p["stride"].default, p["padding"].default, p["ceil_mode"].default, p["count_include_pad"].default,
            p["divisor_override"].default) == (None, 0, False, True, None)
    p = inspect.signature(ml.ops.Session.max_pool3d).parameters
    assert (p["dilation"].default, p["return_indices"].default) == (1, False)


@pytest.mark.parametrize("name,method", [("relu", "relu"), ("softmax", "softmax"), ("linear", "linear"),
                                         ("cross_entropy", "cross_entropy"), ("conv2d", "conv2d"),
                                         ("scaled_dot_product_attention", "attention"), ("pad", "pad")])
def test_nn_functional_is_the_session_methods(name, method):
    # lane w647 (PyTorch alignment, Session leftover f): torch.nn.functional's names, each the Session method's own
    # signature without self (the receiver is the first argument's session), one call of the same C function
    fn = getattr(ml.nn.functional, name)
    expected = list(inspect.signature(getattr(ml.ops.Session, method)).parameters)[1:]
    assert list(inspect.signature(fn).parameters) == expected


def test_session_n4_defaults_are_torchs():
    # lane w642 (PyTorch alignment N4): torch.nn.functional's defaults (torch 2.14.1 nn/functional.py:2509, :2972,
    # :2998, :4107, the scaled_dot_product_attention docstring :6369; nn/utils/clip_grad.py:185)
    p = inspect.signature(ml.ops.Session.rms_norm).parameters
    assert (p["weight"].default, p["eps"].default) == (None, None)
    p = inspect.signature(ml.ops.Session.layer_norm).parameters
    assert (p["weight"].default, p["bias"].default, p["eps"].default) == (None, None, 1e-05)
    p = inspect.signature(ml.ops.Session.huber_loss).parameters
    assert (p["reduction"].default, p["delta"].default, p["weight"].default) == ("mean", 1.0, None)
    p = inspect.signature(ml.ops.Session.attention).parameters
    assert (p["attn_mask"].default, p["dropout_p"].default, p["is_causal"].default, p["scale"].default,
            p["enable_gqa"].default) == (None, 0.0, False, None, False)
    p = inspect.signature(ml.ops.Session.embedding).parameters
    assert p["input"].default is inspect.Parameter.empty and p["weight"].default is inspect.Parameter.empty
    assert (p["padding_idx"].default, p["max_norm"].default, p["norm_type"].default, p["scale_grad_by_freq"].default,
            p["sparse"].default) == (None, None, 2.0, False, False)
    p = inspect.signature(ml.clip_grad_norm_).parameters
    assert list(p)[:5] == ["grads", "max_norm", "norm_type", "error_if_nonfinite", "foreach"]
    assert p["error_if_nonfinite"].default is False and p["numeric_mode"].kind is inspect.Parameter.KEYWORD_ONLY
    p = inspect.signature(ml.training.embedding_forward).parameters
    assert list(p)[:2] == ["input", "weight"] and p["numeric_mode"].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("name, taken", [
    ("SGD", {"foreach": None, "differentiable": False, "fused": None}),
    ("Adam", {"foreach": None, "capturable": False, "differentiable": False, "fused": None}),
    ("AdamW", {"foreach": None, "capturable": False, "differentiable": False, "fused": None}),
    ("Adagrad", {"differentiable": False, "fused": None}),
    ("Adamax", {"differentiable": False, "capturable": False}),
    ("NAdam", {"capturable": False, "differentiable": False}),
    ("RAdam", {"foreach": None, "capturable": False, "differentiable": False}),
    ("Adadelta", {"capturable": False, "differentiable": False})])
def test_the_optimizers_take_pytorchs_implementation_arguments_by_name(name, taken):
    # audit w1104a: keyword-only as in torch.optim, at PyTorch's defaults; they were in no Python signature, so
    # Adam(params, foreach=None) was Python's TypeError and the core's words were never reached
    p = inspect.signature(getattr(ml.optim, name)).parameters
    for key, default in taken.items():
        assert p[key].default is default and p[key].kind is inspect.Parameter.KEYWORD_ONLY, (name, key)


def test_the_penalised_regressions_have_scikit_learns_path_and_the_boosters_its_monitor():
    # audit w1104a: scikit-learn's ElasticNet.path = staticmethod(enet_path), LassoCV.path = staticmethod(lasso_path);
    # GradientBoosting*.fit(X, y, sample_weight=None, monitor=None)
    for cls in ("ElasticNet", "Lasso", "ElasticNetCV", "LassoCV"):
        assert isinstance(inspect.getattr_static(getattr(ml.linear_model, cls), "path"), staticmethod), cls
    for cls in ("GradientBoostingClassifier", "GradientBoostingRegressor"):
        assert list(inspect.signature(getattr(ml.ensemble, cls).fit).parameters)[:6] == [
            "self", "X", "y", "sample_weight", "monitor", "eval_set"]


def test_sequential_configure_takes_param_groups_and_no_decay_defaulting_to_none():
    # lane w640 (S6): compile is renamed configure (no alias)
    params = inspect.signature(ml.Sequential.configure).parameters
    assert params["param_groups"].default is None and params["no_decay"].default is None
    assert not hasattr(ml.Sequential, "compile")


def test_sequential_configure_takes_objects():
    # lane w650 (S6): configure(loss, optimizer, scheduler=None, *, ...) takes objects; the string tables and the
    # flattened options are gone (no alias)
    params = inspect.signature(ml.Sequential.configure).parameters
    assert list(params)[1:4] == ["loss", "optimizer", "scheduler"]
    assert params["scheduler"].default is None
    for gone in ("lr", "momentum", "schedule", "huber_delta", "reduction", "ignore_index", "weight", "milestones"):
        assert gone not in params
    for name in ("max_grad_norm", "clip_grad_value", "accumulation_steps", "tol", "n_iter_no_change",
                 "param_groups", "no_decay"):  # audit w673: param_groups and no_decay keyword-only too
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("name, defaults", [
    ("MSELoss", {"reduction": "mean"}), ("L1Loss", {"reduction": "mean"}),
    ("CrossEntropyLoss", {"weight": None, "ignore_index": -100, "reduction": "mean", "label_smoothing": 0.0}),
    ("NLLLoss", {"weight": None, "ignore_index": -100, "reduction": "mean"}),
    ("BCEWithLogitsLoss", {"weight": None, "reduction": "mean", "pos_weight": None}),
    ("HuberLoss", {"reduction": "mean", "delta": 1.0}), ("SmoothL1Loss", {"reduction": "mean", "beta": 1.0}),
    ("KLDivLoss", {"reduction": "mean", "log_target": False}),
    ("CTCLoss", {"blank": 0, "reduction": "mean", "zero_infinity": False}),
    ("PoissonNLLLoss", {"log_input": True, "full": False, "eps": 1e-08, "reduction": "mean"}),
    ("MultiMarginLoss", {"p": 1, "margin": 1.0, "weight": None, "reduction": "mean"}),
])
def test_loss_classes_take_torchs_arguments(name, defaults):
    # lane w650 (S6): the loss objects of mojolearn.nn, PyTorch's names, arguments and defaults
    params = inspect.signature(getattr(ml.nn, name).__init__).parameters
    for key, value in defaults.items():
        assert params[key].default == value, (name, key)


@pytest.mark.parametrize("name", ["StepLR", "ExponentialLR", "OneCycleLR", "ConstantWithWarmupLR", "WarmupLinearLR",
                                  "WarmupCosineLR", "Generator", "LayerNorm", "MoEBlock", "SGD", "Adam", "AdamW",
                                  "RMSprop", "Adagrad", "Lion", "Adafactor", "LAMB", "Adamax", "NAdam"])
def test_device_is_keyword_only_with_default_none(name):
    parameter = inspect.signature(getattr(ml, name).__init__).parameters["device"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default is None


def test_every_signal_function_takes_device():
    module = ml.signal
    names = [n for n in dir(module) if not n.startswith("_") and inspect.isfunction(getattr(module, n))]
    assert names
    for name in names:
        assert "device" in inspect.signature(getattr(module, name)).parameters, name


@pytest.mark.parametrize("name", ["RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier",
                                  "ExtraTreesRegressor"])
def test_numeric_mode_is_in_the_forest_signatures(name):
    assert "numeric_mode" in inspect.signature(getattr(ml, name)).parameters


def test_agglomerative_clusterings_default_linkage_is_ward():
    assert inspect.signature(ml.AgglomerativeClustering).parameters["linkage"].default == "ward"
    model = ml.AgglomerativeClustering()
    assert model.linkage == "ward" and model.get_params()["linkage"] == "ward"


@pytest.mark.parametrize("name", ["Conv3d", "ConvTranspose2d", "ConvTranspose3d", "Upsample"])
def test_layer_names_are_importable(name):
    assert isinstance(getattr(ml, name), type) and name in ml.__all__


def test_the_package_exports_the_tokenizer_class_in_both_places():
    assert "BpeTokenizer" in ml.__all__ and "tokenizer" in ml.__all__
    assert ml.BpeTokenizer is ml.tokenizer.BpeTokenizer and "BpeTokenizer" in ml.tokenizer.__all__


def test_gpt2_tokenizer_is_gone():
    # lane w520-d1 (plan NO_DUPLICATES T6): the deprecated alias GPT2Tokenizer was deleted; BpeTokenizer is the one name
    assert not hasattr(ml, "GPT2Tokenizer") and not hasattr(ml.tokenizer, "GPT2Tokenizer")
    assert "GPT2Tokenizer" not in ml.__all__ and "GPT2Tokenizer" not in ml.tokenizer.__all__


def test_dpss_is_signal_windows():
    # lane w671 (T6, decision D3): dpss is SciPy's scipy.signal.windows', with no alias left in signal
    assert callable(ml.signal.windows.dpss)
    assert not hasattr(ml.signal, "dpss")


def test_pharmacometrics_holds_its_five_names_and_expm_is_linalgs():
    pmx = ml.pharmacometrics
    assert set(pmx.__all__) == {"simulate", "vpc", "npde", "read_nmtran", "NonlinearMixedEffects"}
    assert not hasattr(pmx, "expm") and not hasattr(pmx, "expm_multiply")   # linalg.expm (plan NO_DUPLICATES T4)
    # lane w641 (T3, decision D3): expm_multiply is SciPy's sparse.linalg's, with no alias in linalg
    assert callable(ml.linalg.expm) and callable(ml.sparse.linalg.expm_multiply)
    assert not hasattr(ml.linalg, "expm_multiply")
    # lane w641 (T3, decision D5): the linalg_fast module is gone; its kernels serve linalg.to_bf16 / from_bf16 /
    # matmul_bf16 in the fast Apple library, and its has_bf16 is linalg.profile()'s field
    assert not hasattr(ml, "linalg_fast")
    assert ml.NonlinearMixedEffects is pmx.NonlinearMixedEffects
    for gone in ("nlme", "pkpd"):
        assert not hasattr(ml, gone), gone


def test_pharmadev_exports_its_four_functions():
    assert set(ml.pharmadev.__all__) == {"nca", "bioequivalence", "drm", "pbpk_simulate"}


def test_a_schedules_call_forms_are_pythons():
    # (old test_boundary_signatures.py test_a_schedules_keyword_and_arity_forms_are_pythons: the arity refusals are
    # Python's own, raised before any call; lr_at(t=5) and lr_at(5) are one binding of `t`)
    # (lane w662: a schedule takes its optimizer first, as torch's; the peak is the optimizer's lr)
    schedule = ml.WarmupCosineLR(ml.SGD(lr=3e-4), warmup_steps=50, total_steps=900, min_lr=3e-5)
    p = inspect.signature(ml.WarmupCosineLR.lr_at).parameters
    assert list(p) == ["self", "t"] and p["t"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    with pytest.raises(TypeError, match="unexpected keyword argument 'step'"):
        schedule.lr_at(step=5)
    with pytest.raises(TypeError, match="multiple values for argument 't'"):
        schedule.lr_at(5, t=5)
    with pytest.raises(TypeError, match="missing 1 required positional argument: 't'"):
        schedule.bits_at()
    with pytest.raises(TypeError, match="takes 2 positional arguments but 3 were given"):
        schedule.lr_at(1, 2)


def test_an_edited_schedule_setting_is_set_params_of_it():
    # (old test_boundary_signatures.py test_an_edited_schedule_setting_is_used_by_the_next_call: the next rate is the
    # core's, member_cases_w260.json schedule_edited_*; here the assignment reaches the core as set_params)
    # (lane w655 (task O): renamed from ConstantLR; lane w662: over its optimizer, as torch's: the peak is the
    # optimizer's lr, and the schedule's own setting edited here is warmup_steps)
    opt = ml.SGD(lr=1e-3)
    schedule = ml.ConstantWithWarmupLR(opt, warmup_steps=10)
    schedule.warmup_steps = 20
    assert last_call().startswith("set_params") and "integer=20" in line(last_call(), "value warmup_steps")
    step = ml.StepLR(opt, 70, 0.5)
    step.gamma = 0.25
    assert last_call().startswith("set_params") and "number=0.25" in line(last_call(), "value gamma")


def test_causal_defaults_read_back_through_get_params():
    causal = ml.causal
    p = causal.DRLearner().get_params(deep=False)
    assert p["model_propensity"] == "auto" and p["model_regression"] == "auto" and p["cv"] == 2
    assert p["min_propensity"] == 1e-6 and p["random_state"] is None and p["model_final"] is None
    p = causal.IPWEstimator().get_params(deep=False)
    assert p["estimand"] == "ate" and p["weighting"] == "hajek" and p["propensity_model"] is None
    assert tuple(p["clip_bounds"]) == (1e-3, 0.999) and p["trim"] is None and p["alpha"] == 0.05
    assert p["device"] is None
    m = causal.LogisticRegressionPropensityModel().get_params(deep=False)
    assert m["C"] == 1.0 and m["penalty"] == "l2" and m["max_iter"] == 1000 and m["fit_intercept"] is True
    p = causal.NearestNeighborMatch().get_params(deep=False)
    assert p["caliper"] == 0.2 and p["replace"] is False and p["ratio"] == 1 and p["shuffle"] is True
    assert p["random_state"] is None and p["n_jobs"] == -1


def test_mcmc_defaults_follow_numpyro():
    import math
    bayes = ml.bayes
    model = bayes.MultivariateNormalModel(np.array([1.0, -1.0], dtype=np.float32),
                                          np.array([[1.0, 0.5], [0.5, 2.0]], dtype=np.float32))
    n = bayes.NUTS(model)
    assert (n.step_size, n.adapt_step_size, n.adapt_mass_matrix, n.dense_mass, n.target_accept_prob,
            n.max_tree_depth) == (1.0, True, True, False, 0.8, 10)
    h = bayes.HMC(model)
    assert h.num_steps is None and h.trajectory_length == pytest.approx(2 * math.pi)
    m = bayes.MCMC(n, num_warmup=10, num_samples=20)
    assert (m.num_chains, m.thinning, m.postprocess_fn, m.chain_method, m.progress_bar, m.jit_model_args,
            m.device) == (1, 1, None, "parallel", True, False, None)
    assert bayes.RandomWalkMetropolis(model).scale == 1.0


def test_vpc_takes_no_callback_keyword():
    assert not any("callback" in p or p.startswith("on_") for p in inspect.signature(ml.pharmacometrics.vpc).parameters)


def _params(fn):
    return [(p.name, p.kind.name, p.default) for p in inspect.signature(fn).parameters.values()]


_PK, _KO, _VP, _VK = "POSITIONAL_OR_KEYWORD", "KEYWORD_ONLY", "VAR_POSITIONAL", "VAR_KEYWORD"
_E = inspect.Parameter.empty


@pytest.mark.parametrize("name", ["Mamba1Block", "Mamba2Block", "Mamba3Block", "TransformerBlock"])
def test_a_blocks_to_takes_the_device_by_position(name):
    assert _params(getattr(ml, name).to)[:3] == [("self", _PK, _E), ("device", _PK, None), ("dtype", _PK, None)]


@pytest.mark.parametrize("name", ["Mamba1Block", "Mamba2Block", "Mamba3Block"])
def test_a_block_is_callable_as_its_forward(name):
    cls = getattr(ml, name)
    assert cls.__call__ is cls.forward


def test_causal_lm_is_callable_as_its_forward():
    assert ml.models.CausalLM.__call__ is ml.models.CausalLM.forward


def test_batch_feed_and_rate_table_take_their_step_by_position():
    assert [n for n, _k, _d in _params(ml.cross_vendor.BatchFeed.__call__)] == ["self", "step", "shard"]
    assert [k for _n, k, _d in _params(ml.cross_vendor.BatchFeed.__call__)] == [_PK, _PK, _PK]
    assert _params(ml.cross_vendor.LearningRateTable.__call__) == [("self", _PK, _E), ("step", _PK, _E)]


def test_hdbscan_functions_keep_the_hdbscan_librarys_names():
    assert _params(ml.hdbscan.approximate_predict) == [
        ("clusterer", _PK, _E), ("points_to_predict", _PK, _E), ("device", _KO, None)]
    assert _params(ml.hdbscan.membership_vector) == [
        ("clusterer", _PK, _E), ("points_to_predict", _PK, _E), ("batch_size", _PK, 4096), ("device", _KO, None)]
    assert _params(ml.hdbscan.all_points_membership_vectors) == [
        ("clusterer", _PK, _E), ("batch_size", _PK, 4096), ("device", _KO, None)]


def test_sequential_append_takes_the_layers_arguments():
    # lane w640 (S4): PyTorch's nn.Sequential.append(module) (was add(kind)); no add is left
    assert _params(ml.Sequential.append) == [("self", _PK, _E), ("module", _PK, _E), ("args", _VP, _E),
                                             ("kwargs", _VK, _E)]
    assert not hasattr(ml.Sequential, "add")


def test_sequential_takes_its_layers_as_nn_sequential_does():
    # lane w640 (S4): nn.Sequential(*modules); the Mojolearn parameters keyword-only after them; the layer classes live
    # in mojolearn.nn with PyTorch's signatures; len() and [i] read the layers the core answers
    assert _params(ml.Sequential.__init__) == [("self", _PK, _E), ("layers", _VP, _E), ("numeric_mode", _KO, None),
                                               ("input_shape", _KO, None), ("device", _KO, None)]
    assert _params(ml.nn.Linear.__init__) == [
        ("self", _PK, _E), ("in_features", _PK, _E), ("out_features", _PK, _E), ("bias", _PK, True),
        ("device", _KO, None), ("dtype", _KO, None)]
    assert [n for n, _k, _d in _params(ml.nn.LazyLinear.__init__)] == [
        "self", "out_features", "bias", "device", "dtype"]
    # audit w1104a: PyTorch's arguments with one value here stand in the signature, at PyTorch's default
    assert _params(ml.nn.Softmax.__init__) == [("self", _PK, _E), ("dim", _PK, -1)]
    assert _params(ml.nn.Flatten.__init__) == [("self", _PK, _E), ("start_dim", _PK, 1), ("end_dim", _PK, -1)]
    assert _params(ml.nn.Softplus.__init__) == [("self", _PK, _E), ("beta", _PK, 1.0), ("threshold", _PK, 20.0)]
    assert _params(ml.nn.LazyConv3d.__init__)[-3:] == [
        ("padding_mode", _PK, "zeros"), ("device", _KO, None), ("dtype", _KO, None)]
    assert [n for n, _k, d in _params(ml.nn.Dropout.__init__)] == ["self", "p", "inplace"]
    assert dict((n, d) for n, _k, d in _params(ml.nn.Dropout.__init__))["p"] == 0.5
    assert [n for n, _k, _d in _params(ml.nn.ReLU.__init__)] == ["self", "inplace"]
    assert [n for n, _k, _d in _params(ml.nn.LazyConv2d.__init__)] == [
        "self", "out_channels", "kernel_size", "stride", "padding", "dilation", "groups", "bias", "padding_mode",
        "device", "dtype"]
    linear, relu = ml.nn.Linear(784, 128), ml.nn.ReLU()
    model = ml.nn.Sequential(linear, relu, input_shape=(784,))
    record = last_call()
    assert "value layers" in record and "value input_shape" in record, record
    assert ml.nn.Sequential is ml.Sequential
    assert callable(type(model).__len__) and callable(type(model).__getitem__)


def test_sequential_convolutions_take_pytorchs_positional_order():
    # lane w640 (S3): torch.nn.LazyConv2d / LazyConv1d(out_channels, kernel_size, stride=1, padding=0, dilation=1,
    # groups=1, bias=True, padding_mode='zeros'); before, the fifth positional was bias and dilation did not exist
    want = [("self", _PK, _E), ("out_channels", _PK, _E), ("kernel_size", _PK, _E), ("stride", _PK, 1),
            ("padding", _PK, 0), ("dilation", _PK, 1), ("groups", _PK, 1), ("bias", _PK, True),
            ("padding_mode", _PK, "zeros")]
    assert _params(ml.Sequential.conv2d) == want
    assert _params(ml.Sequential.conv1d) == want
    for method in ("conv2d", "conv1d"):
        model = ml.Sequential()
        assert getattr(model, method)(4, 3, 1, 1, 2, 1, False) is model
        record = last_call()
        assert "integer=2" in line(record, "value dilation"), record
        assert "integer=1" in line(record, "value groups"), record
        assert "kind=BOOL" in line(record, "value bias") and "number=0" in line(record, "value bias"), record


def test_sequential_load_takes_numeric_mode_and_device_by_position():
    assert [(n, k) for n, k, _d in _params(ml.Sequential.load)] == [("path", _PK), ("numeric_mode", _PK),
                                                                     ("device", _PK)]


def test_star_arguments_of_the_session_and_sequential():
    Session = ml.ops.Session
    assert _params(Session.checkpoint)[:3] == [("self", _PK, _E), ("segment", _PK, _E), ("inputs", _VP, _E)]
    assert [n for n, _k, _d in _params(Session.checkpoint)[3:]] == ["params", "counter", "recompute"]
    assert _params(Session.custom) == [("self", _PK, _E), ("op", _PK, _E), ("inputs", _VP, _E)]
    assert _params(Session.einsum) == [("self", _PK, _E), ("equation", _PK, _E), ("operands", _VP, _E)]
    assert _params(ml.Sequential.parallel) == [("self", _PK, _E), ("branches", _VP, _E)]


def test_sequential_fit_takes_the_graph():
    assert ("graph", _KO, None) in _params(ml.Sequential.fit)


def test_program_fit_if_takes_its_targets_array():
    got = _params(ml.ops.Program.fit_if)
    assert got[:4] == [("self", _PK, _E), ("condition", _PK, _E), ("otherwise", _PK, _E), ("arrays", _VP, _E)]
    assert ("targets", _KO, None) in got and ("optimizer", _KO, _E) in got


def test_causal_lm_takes_devices_one_per_layer():
    # lane w540-p4 (NO_DUPLICATES P4): ParallelCausalLM(..., layer_devices=...) is CausalLM(..., devices=...); no alias
    for ctor in (ml.models.CausalLM.__init__, ml.models.CausalLM.load):
        got = {(n, k): d for n, k, d in _params(ctor)}
        assert got.get(("devices", _KO), _E) is None, ctor
    assert not hasattr(ml.models, "ParallelCausalLM") and not hasattr(ml, "ParallelCausalLM")


def test_causal_lm_check_names_its_ids():
    assert _params(ml.models.CausalLM.check)[:3] == [("self", _PK, _E), ("ids", _PK, _E), ("method", _KO, None)]


def test_vendor_used_takes_numeric_mode():
    assert _params(ml.RandomSurvivalForest.vendor_used) == [("self", _PK, _E), ("numeric_mode", _KO, None)]


def test_kernel_pca_fit_transform_takes_fit_params():
    assert _params(ml.KernelPCA.fit_transform)[-1] == ("params", _VK, _E)


def test_medimage_predict_labels_is_a_module_function():
    got = [n for n, _k, _d in _params(ml.adapters.medimage.predict_labels)]
    assert got[:2] == ["model", "X"] and "device" in got and "dtype" in got


def test_the_tuple_defaults_are_tuples():
    assert inspect.signature(ml.MLPClassifier).parameters["hidden_layer_sizes"].default == (100,)
    assert inspect.signature(ml.MLPRegressor).parameters["hidden_layer_sizes"].default == (100,)
    for fn in (ml.medimg.register_rigid, ml.medimg.register_affine):
        ps = inspect.signature(fn).parameters
        assert ps["shrink_factors"].default == (4, 2, 1) and ps["smoothing_sigmas"].default == (2.0, 1.0, 0.0)
    assert inspect.signature(ml.model_selection.learning_curve).parameters["train_sizes"].default == (
        0.1, 0.325, 0.55, 0.775, 1.0)
    for cls, methods in ((ml.mcrisk.GaussianCopula, ("rvs", "logpdf", "pdf")),
                         (ml.mcrisk.ClaytonCopula, ("rvs", "logpdf", "pdf", "cdf"))):
        for method in methods:
            assert inspect.signature(getattr(cls, method)).parameters["args"].default == ()


@pytest.mark.parametrize("name", ["delta", "gamma", "vega", "theta", "rho", "implied_volatility"])
def test_the_greeks_dividend_yield_defaults_to_zero(name):
    assert inspect.signature(getattr(ml.mcrisk, name)).parameters["q"].default == 0.0


def test_model_families_keep_the_old_index_positions():
    row = ml.models.FAMILIES["llama"]
    assert len(row) == 3 and row[0] is None
    assert row[1] == "bytelevel-bpe (Llama 3) or sentencepiece (Llama 2, refused)"
    assert row[2] == "Llama 2/3, TinyLlama, SmolLM, SmolLM2 (model_type llama)"


@pytest.mark.parametrize("cls, name", [("MaxPool2d", "indices_"), ("BaggingClassifier", "estimators_"),
                                       ("SGD", "exp_avg"), ("Adam", "exp_avg_sq"), ("RMSprop", "state"),
                                       ("Adafactor", "state")])
def test_a_property_setter_is_not_shadowed_by_its_attribute(cls, name):
    assert type(vars(getattr(ml, cls))[name]).__name__ == "_PropertySetter"


#: (old test_parallel_docstrings.py) text that belongs in an engineering comment, never in a user docstring
_NOT_USER_VOICE = re.compile(r"lane/|\b20\d\d-\d\d-\d\d\b|\.mojo\b|\.py:\d|\bTODO\b|NOT YET|\bIDENTICAL\b")
#: lane w520-d2 (docs/plans/NO_DUPLICATES_2026-12-20.md P1 to P3): the function modules whose functions became the
#: estimators' `devices` (and resample's and cross_val_score's); no alias of them is kept. Lane w540-p4 (P4): the
#: modules of the four holder classes, whose classes became the estimators' own devices, are gone the same way
_GONE_MODULES = ("parallel_classical", "parallel_graph", "parallel_preprocessing", "parallel_forecasting",
                 "parallel_gaussian_process", "parallel_model_selection", "parallel_ensemble", "parallel_neighbors",
                 "parallel_neighbors_reference", "parallel_ivf")
#: lane w540-p4: the classes merged into the estimators' devices; no alias of them is kept
_GONE_CLASSES = ("ParallelForestPredictor", "ParallelQueries", "ReferenceShardedNeighbors", "DistributedIVFIndex")


@pytest.mark.parametrize("name", _GONE_MODULES)
def test_a_deleted_parallel_function_module_is_gone(name):
    assert not hasattr(ml, name) and name not in ml.__all__, name


@pytest.mark.parametrize("cls, width", [("SVC", None), ("LogisticRegression", None), ("KMeans", None),
                                        ("RandomForestClassifier", "trees_per_shard"),
                                        ("StandardScaler", "columns_per_shard"), ("RBFSampler", "rows_per_shard"),
                                        ("ARIMA", "series_per_shard")])
def test_devices_is_a_parameter_of_the_estimator(cls, width):
    params = inspect.signature(getattr(ml, cls)).parameters
    assert "devices" in params and params["devices"].default is None, cls
    if width:
        assert width in params and params[width].default is None, (cls, width)


def test_the_user_voice_pattern_catches_what_it_exists_for():
    for text in ("see lane/x6", "added 2026-12-09", "core/x.mojo", "tools/a.py:12", "TODO: later", "NOT YET",
                 "IDENTICAL only"):
        assert _NOT_USER_VOICE.search(text), text
    assert not _NOT_USER_VOICE.search("Fit on every GPU of `devices`; the answer is the one-device estimator's.")


@pytest.mark.parametrize("name", _GONE_CLASSES)
def test_a_merged_parallel_class_is_gone(name):
    assert not hasattr(ml, name) and name not in ml.__all__, name


@pytest.mark.parametrize("cls, widths", [("NearestNeighbors", ("rows_per_shard", "reference_rows_per_shard")),
                                         ("KNeighborsClassifier", ("rows_per_shard", "reference_rows_per_shard")),
                                         ("KNeighborsRegressor", ("rows_per_shard", "reference_rows_per_shard")),
                                         ("KernelDensity", ("rows_per_shard",)), ("IVFIndex", ())])
def test_the_holders_devices_are_parameters_of_the_estimator(cls, widths):
    # lane w540-p4 (P4): ParallelQueries, ReferenceShardedNeighbors and DistributedIVFIndex became these
    params = inspect.signature(getattr(ml, cls)).parameters
    assert "devices" in params and params["devices"].default is None, cls
    for width in widths:
        assert width in params and params[width].default is None, (cls, width)


def test_importing_the_package_imports_no_framework():
    # (old test_boundary_lifetime.py test_importing_the_package_imports_no_framework and test_anndata_adapter.py's
    # import checks: a fresh interpreter that imports this package over the same stand-in library; each framework is
    # imported only by the adapter that uses it)
    import subprocess
    import sys
    code = ("import sys, mojolearn_capi\n"
            "print(sorted(m for m in ('nibabel', 'pydicom', 'SimpleITK', 'torch', 'pandas', 'scipy', 'sklearn',"
            " 'anndata', 'mudata', 'pyarrow', 'polars') if m in sys.modules))\n")
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=here + os.pathsep + os.environ.get("PYTHONPATH", ""))
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "[]"


# ---- H. FITTED ATTRIBUTES (old test_runtime.py, test_boundary_returned_objects.py, test_boundary_lifetime.py,
# test_boundary_pickle_clone.py): each read BY NAME from the core at its first read after a fit, in the form the core
# presents, kept in the instance until the next fit; an assignment is the core's set_attribute. Over the stand-in the
# values are canned (src/capi/tests/stand_in/canned.json group "attributes"); the values a fit learns and the dtype and
# shape the core presents for each class are the C program's (member_cases_old_python.json) and verify's.

def test_an_unfitted_attribute_is_not_there():
    # (old test_runtime.py test_an_unfitted_attribute_is_not_there; test_boundary_returned_objects.py
    # test_fit_loop_before_fit_raises_as_the_other_fitted_attributes)
    for make in (lambda: ml.KMeans(n_clusters=2), lambda: ml.MiniBatchKMeans(n_clusters=2)):
        m = make()
        with pytest.raises(AttributeError) as info:
            m.cluster_centers_
        assert isinstance(info.value, ml.NotFittedError)
        assert rt.core_text(info.value).startswith("NotFittedError: ")
        assert not hasattr(m, "n_iter_") and not hasattr(m, "fit_loop_")
        assert hasattr(m.fit(_FX), "cluster_centers_")


def test_attributes_are_read_by_name_kept_read_only_and_cleared_by_a_fit():
    # (old test_runtime.py test_attributes_by_name_and_their_cache; test_boundary_lifetime.py
    # test_a_fitted_array_is_read_only_and_a_replacement_of_its_values_keeps_the_answers, the read-only half)
    m = ml.KMeans(n_clusters=2).fit(_FX)
    centers = m.cluster_centers_
    assert type(centers) is np.ndarray and centers.dtype == np.float64 and centers.shape == (2, 2)
    assert centers.tolist() == [[0.5, 1.5], [2.5, 3.5]]
    assert m.cluster_centers_ is centers  # kept after the first read
    with pytest.raises(ValueError):
        np.asarray(centers)[...] = 0  # read-only: a write would change nothing the model answers
    assert type(m.n_iter_) is int and m.n_iter_ == 3
    assert type(m.inertia_) is float and m.inertia_ == 2.5
    assert m.n_features_in_ == 2
    m.fit(_FX + 1.0)  # a fit clears the kept values
    assert m.cluster_centers_ is not centers


def test_without_numpy_an_attribute_is_the_packages_array(monkeypatch):
    # (old test_runtime.py test_without_numpy_an_attribute_is_an_array)
    m = ml.KMeans(n_clusters=2)
    monkeypatch.setattr(rt, "_np", None)
    view = memoryview(pyarray("d", _RX.ravel().tolist())).cast("B").cast("d", _RX.shape)
    centers = m.fit(view).cluster_centers_
    assert isinstance(centers, ml.Array) and centers.shape == (2, 2)
    assert centers.tolist() == [[0.5, 1.5], [2.5, 3.5]]


def test_an_attribute_keeps_its_stored_dtype_and_a_scalar_is_a_python_number():
    # (old test_boundary_returned_objects.py test_dbscan_returns_the_model_labels_and_int32_core_indices,
    # test_linear_svr_scalar_attributes_are_python_numbers, test_a_manifold_returns_itself_and_float32_arrays: the array
    # in the dtype the core stores it, a rank-0 attribute a Python int or float by that dtype)
    db = ml.DBSCAN(eps=0.25, min_samples=2, prediction_data=True).fit(_FX)
    assert np.asarray(db.core_sample_indices_).dtype == np.int32 and db.components_.shape == (2, 2)
    svr = ml.LinearSVR(fit_intercept=False, max_iter=200, random_state=0).fit(_FX, _FY)
    assert type(svr.objective_) is float and type(svr.retcode_) is int and svr.n_features_in_ == 2
    assert svr.coef_.dtype == np.float32 and svr.coef_.shape == (1, 2)
    for name in ("ClassicalMDS", "Isomap", "TSNE"):
        model = getattr(ml, name)()
        assert model.fit(_FX) is model
        assert model.embedding_.dtype == np.float32


def test_a_fitted_attribute_keeps_its_bytes_after_the_model_is_dropped_and_a_copy_does_not_alias():
    # (old test_boundary_lifetime.py test_fitted_arrays_keep_their_bytes_after_the_model_is_dropped;
    # test_boundary_pickle_clone.py test_a_deep_copy_copies_and_does_not_alias; test_boundary_returned_objects.py
    # test_linear_svr_scalar_attributes_are_python_numbers' pickled copy read after the original is closed)
    model = ml.PCA(n_components=2).fit(_FX)
    held = {name: getattr(model, name) for name in ("components_", "mean_")}
    want = {name: np.asarray(value).tobytes() for name, value in held.items()}
    twin = copy.deepcopy(model)
    restored = pickle.loads(pickle.dumps(model))
    for name in held:
        assert getattr(twin, name) is not held[name] and np.asarray(getattr(twin, name)).tobytes() == want[name]
    model.close()
    del model
    gc.collect()
    assert {name: np.asarray(value).tobytes() for name, value in held.items()} == want
    assert np.asarray(restored.components_).tobytes() == want["components_"]  # the copy is fitted on its own


def test_an_assigned_attribute_reaches_the_core_described_and_clears_the_kept_read():
    # (old test_boundary_returned_objects.py test_assigned_fitted_arrays_are_the_models; test_boundary_lifetime.py
    # test_replaced_centers_answer_the_next_query_and_are_detached and the replacement half of
    # test_a_fitted_array_is_read_only_and_a_replacement_of_its_values_keeps_the_answers: the array goes as the caller's
    # memory described (THE COPY RULE), the core converts and copies it once, a kept read of it is dropped, and the
    # package keeps no reference to it; that the next call uses it is the core's, which the case runner cannot ask yet:
    # it has no set_attribute call)
    sampler = ml.SkewedChi2Sampler(n_components=3, random_state=0).fit(_FX)
    before = sampler.random_weights_
    w = np.full((2, 3), 0.25, dtype=np.float32)
    sampler.random_weights_ = w
    got = line(last_call(), "array random_weights_")
    assert last_call().startswith("set_attribute random_weights_") and "layout=strided" in got and "shape=2x3" in got
    assert "sum=1.5" in got, got
    assert sampler.random_weights_ is not before  # the kept read is stale: read again from the core
    ref = weakref.ref(w)
    del w
    gc.collect()
    assert ref() is None  # the package holds no reference to the assigned array
    ml.BatchNorm1d(2).running_mean_ = np.array([1.0, 2.0], dtype=np.float32)
    assert "shape=2" in line(last_call(), "array running_mean_") and "sum=3" in line(last_call(), "array running_mean_")
    m = ml.KMeans(n_clusters=2).fit(_FX)
    with pytest.raises(AttributeError, match="cannot be assigned"):
        m.inertia_ = np.zeros(1)  # the core's refusal of an attribute it does not take, in its words


# ---- I. calls whose sizing the package does itself (old test_predict_dispatch.py)

def test_columns_are_packed_once_for_sizing_and_execution(monkeypatch):
    # (old test_predict_dispatch.py: X given as its columns goes as the named arrays "X.0", "X.1", laid out once for
    # the sizing ask (mojolearn_member_call_form_named) and the call; that the core stacks them as X is the C program's
    # src/capi/tests/smoke_core_asks.h ca_columns_form)
    model = ml.LinearRegression().fit(_RX[:, :2], _FY)
    packed = []
    pack = rt._Named.c

    def count(named):
        if b"X.0" in named.keys:
            packed.append(tuple(named.keys))
        return pack(named)

    monkeypatch.setattr(rt._Named, "c", count)
    got = model.predict(rt._Columns((_RX[:, 0], _RX[:, 1])))
    assert packed == [(b"X.0", b"X.1")]
    assert np.asarray(got).shape == (6,)
    monkeypatch.setattr(rt._Named, "c", pack)
    record = call("stub.last")
    assert "kind=ARRAY" in line(record, "value X.0") and "kind=ARRAY" in line(record, "value X.1")


def test_array_keyword_sized_and_passed_to_a_result(monkeypatch):
    # (old test_predict_dispatch.py, as it was: the sizing and the call are replaced, so no library answers here)
    model = ml.Sequential()
    called = []

    def size(*args):
        assert args[-2] == 1
        args[-1][7] = rt._W["CALL_FORM_RESULT"]
        return 0

    def call_named(*args):
        # mojolearn_member_call_named's handles argument is at 21, so the keyword array count is 22, its keys 23 and the
        # dst count 28
        assert args[22] == 1 and args[23][0] == b"lengths"
        assert args[28] == 0 and args[-1] is not None
        called.append(True)
        return 0

    monkeypatch.setattr(rt, "_member_call_form", size)
    monkeypatch.setattr(rt, "_member_call_named", call_named)
    model.predict(np.ones((2, 1), np.float32), lengths=np.array([2], np.int64))
    assert called == [True]


def test_cached_call_retries_only_a_prewrite_stale_form(monkeypatch):
    # (old test_predict_dispatch.py, over the stand-in: its sizing answers word 16 for a plain call, so the form is kept,
    # and it refuses a kept dst of other rows with MOJOLEARN_FORM_STALE before writing, as the core does)
    x = np.ascontiguousarray(_RX[:, :2])
    model = ml.LinearRegression().fit(x, _FY)
    expected = np.asarray(model.predict(x))
    calls = []
    size, call_named = rt._member_call_form, rt._member_call_named

    def sized(*args):
        calls.append("size")
        return size(*args)

    def called(*args):
        calls.append("call")
        return call_named(*args)

    monkeypatch.setattr(rt, "_member_call_form", sized)
    monkeypatch.setattr(rt, "_member_call_named", called)
    np.testing.assert_array_equal(model.predict(x), expected)
    assert calls == ["call"]  # the kept form: no sizing ask
    # a larger stale destination: the core refuses it before writing, the package sizes again and retries once
    calls.clear()
    _, form = next(iter(model.__dict__["_forms"].values()))
    form[0] += 1
    form[4] += 1
    form[9] += 1
    np.testing.assert_array_equal(model.predict(x), expected)
    assert calls == ["call", "size", "call"]

    def refused(*args):
        calls.append("call")
        return 1

    monkeypatch.setattr(rt, "_member_call_named", refused)
    monkeypatch.setattr(rt, "_text_of_error", lambda *args: rt._python_words("ValueError: input refused"))
    calls.clear()
    with pytest.raises(ValueError, match="input refused"):
        model.predict(x)
    assert calls == ["call"]  # any other refusal is raised, never retried


def test_an_imported_models_file_text_and_mixed_rows_reach_the_core():
    # (old test_catboost_import.py, the Python half: the path and the text go as the core's TEXT values, rows of
    # numbers and UTF-8 text, as lists or an object matrix, go as ONE table X, and predict's keywords as given; the
    # model's answers are the core's: src/checks/native_tests/xtrees_tree_import_check.mojo
    # test_catboost_exported_models, tests/native/parity_b_trees_check.mojo, member_cases_old_python.json
    # py_imported_tree_* and py_a_malformed_catboost_json_*)
    from_path = ml.ImportedTreeModel(model_file="/models/onehot.json")
    assert "text=/models/onehot.json" in line(last_call(), "value model_file")
    ml.ImportedTreeModel(model_str="{}", format="catboost")
    assert "kind=TEXT" in line(last_call(), "value model_str") and "text=catboost" in line(last_call(), "value format")
    rows = [[0, "rouge"], [0, "blå"], [1, "緑"], [0, "new"]]
    for X in (rows, np.array(rows, dtype=object)):
        from_path.predict(X, output_margin=True, strict_shape=True)
        record = call("stub.last")
        got = line(record, "array X")
        assert "layout=table" in got and "shape=4x2" in got, got
        assert "kind=BOOL" in line(record, "value output_margin") and "kind=BOOL" in line(record, "value strict_shape")


def test_a_json_text_answer_is_its_python_value_and_a_new_one_per_call():
    # (old test_runtime_functions.py, the Python half: runtime_report, numeric_mode, vendor, gpu_arch, numeric_profiles
    # and numeric_profile_measured answer the JSON text of their Python value, decoded here once per call, so changing
    # one answer changes no later one; a TEXT answer of one value is its str. The values are the C program's:
    # function_conformance_f9.json and member_cases_old_python.json py_runtime_report_*, py_numeric_profiles_*)
    text = '{"vendor": "cpu", "numeric_mode": "identical", "cpu_only": true, "gpu_arch": null, "fallbacks": []}'
    first, second = rt._decode_text(text, "json"), rt._decode_text(text, "json")
    assert first == {"vendor": "cpu", "numeric_mode": "identical", "cpu_only": True, "gpu_arch": None, "fallbacks": []}
    assert first is not second
    first["vendor"] = "changed"
    assert second["vendor"] == "cpu"
    assert rt._decode_text('"identical"', "json") == "identical" and rt._decode_text("null", "json") is None
    assert rt._decode_text("{}", "json") == {}
    assert rt._decode_text(np.array(["fp32_v1"], dtype=object), "utf8") == "fp32_v1"
    # lowbit.FORMATS is the package's tuple of exactly the formats lowbit.pack takes
    assert tuple(ml.lowbit.FORMATS) == ("float32", "bfloat16", "int8")


def test_gpu_plugins_writes_the_install_commands():
    # (old test_boundary_returned_objects.py, as it was: the package's own gpu_plugins module, no core call)
    gp = ml.gpu_plugins
    assert gp.vendors() == ("cuda", "hip")
    assert gp.plugin("cuda")["distribution"] == "mojolearn-nvidia" and gp.by_profile("amd") == "hip"
    assert gp.install_command("mojolearn-nvidia", "1.0.0") == 'pip install "mojolearn-nvidia==1.0.0"'
    assert gp.reinstall_command("1.0.0") == 'pip install --force-reinstall "mojolearn-core==1.0.0"'
    assert gp.meta_requirements("1.0.0") == ["mojolearn-core==1.0.0", "mojolearn-nvidia==1.0.0",
                                             "mojolearn-amd==1.0.0"]
    assert gp.core_requirements("1.0.0") == []


@pytest.mark.parametrize("name", ["ks_2samp", "mannwhitneyu"])
def test_a_test_result_unpacks_and_reads_by_name(name):
    # (old test_boundary_returned_objects.py: the result object unpacks to (statistic, pvalue) and reads them by name;
    # that a one-dimensional sample's statistic is one Python float is the core's form of the answer)
    x = np.array([0.1, 0.5, 0.9, 1.3, 2.0, 2.2], dtype=np.float32)
    y = np.array([0.3, 1.1, 1.9, 2.5, 3.0, 3.4], dtype=np.float32)
    res = getattr(ml.stats, name)(x, y)  # (lane w530-t14: the tests live in mojolearn.stats only)
    statistic, pvalue = res
    assert np.array_equal(np.asarray(statistic), np.asarray(res.statistic))
    assert np.array_equal(np.asarray(pvalue), np.asarray(res.pvalue))
    if hasattr(res, "_asdict"):
        assert list(res._asdict())[:2] == ["statistic", "pvalue"]


def test_a_result_class_answer_is_its_object_of_the_answered_fields():
    # (old test_boundary_function_results.py test_a_portfolio_answer_is_a_result_object: the stand-in answers a function
    # whose result is a result class, tools/ops/gen_expected_calls.py `answer_of`; the adapter builds the class from the
    # RESULT's fields, each in its declared dtype. The weights' values and extent are the library's: verify)
    res = ml.portfolio.min_variance(np.array([[0.04, 0.006], [0.006, 0.09]], dtype=np.float32))
    assert type(res).__name__ == "PortfolioResult"
    weights = np.asarray(res.weights)
    assert weights.dtype == np.float32 and weights.ndim == 1
    # (old test_boundary_function_results.py test_solve_qp_answers_its_result_objects_and_leaves_the_inputs: the result
    # class with a part, QPResult.info a QPInfo, and the caller's arrays left as they were)
    arrays = [np.array([[4.0, 1.0], [1.0, 2.0]], np.float32), np.ones(2, np.float32),
              np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], np.float32), np.array([1.0, 0.0, 0.0], np.float32),
              np.array([1.0, 0.7, 0.7], np.float32)]
    keep = [a.tobytes() for a in arrays]
    qp = ml.optimize.solve_qp(*arrays)
    assert type(qp).__name__ == "QPResult" and type(qp.info).__name__ == "QPInfo"
    assert np.asarray(qp.x).dtype == np.float32 and np.asarray(qp.y).dtype == np.float32
    assert [a.tobytes() for a in arrays] == keep


def test_a_str_where_a_list_of_texts_is_taken_is_refused_here():
    # (old test_boundary_returned_objects.py test_chem_fingerprints_and_descriptors_return_their_dtypes: names="TPSA",
    # a str where a list of str is taken, is no array: refused in Python's words before any C call, never sent as its
    # characters, as scikit-learn refuses a bare str where it takes a list; the descriptors' values are the C
    # program's, member_cases_old_python.json py_chem_fingerprint_counts_and_descriptors). Every function array goes
    # through the one packing, `_function_array` (the generated molecular_descriptors hands names to it,
    # _generated_functions.py); the stand-in does not answer chem.molecular_descriptors (its molecules have parts,
    # tools/ops/gen_expected_calls.py `function_case`), so the packing is read through stub.echo, which records every
    # call it is given: a TypeError here is the adapter's, before the call.
    with pytest.raises(TypeError, match=r"a takes an array or a list of texts, not one str: give a list, \['TPSA'\]"):
        call("stub.echo", (("a", "TPSA"),))
    # the one text as a list is one TEXT value, not four
    got = line(call("stub.echo", (("a", ["TPSA"]),)), "array a")
    assert "dtype=TEXT" in got and "texts=TPSA" in got and "texts=T|" not in got, got


# ---- the Python objects of the last returned-object rows (old test_boundary_returned_objects.py): the stand-in answers
# MCMC's RESULT methods, a RESULT attribute (canned.json groups "attribute:<name>"), a manifold's fit output, Sequential's
# layer methods and model_selection.scorer_call; what the library answers for each (shapes, dtypes, values) is the C
# program's member cases named in each test

def test_mcmc_run_is_none_and_its_samples_extra_fields_and_last_state_are_dicts_by_name():
    # (old test_mcmc_run_returns_none_and_samples_by_site; the library half: member case
    # py_mcmc_samples_by_site_grouped_by_chain_and_its_last_state)
    bayes = ml.bayes
    model = bayes.MultivariateNormalModel(np.array([1.0, -1.0], dtype=np.float32),
                                          np.array([[1.0, 0.5], [0.5, 2.0]], dtype=np.float32))
    m = bayes.MCMC(bayes.NUTS(model), num_warmup=50, num_samples=40, num_chains=3)
    assert m.run(7) is None  # numpyro's MCMC.run returns None (7: a key other than the default 0, so it is sent)
    rec = last_call()
    assert rec.startswith("member op=%d" % rt.OP_FIT) and "integer=7" in line(rec, "value rng_key"), rec
    s = m.get_samples()
    assert type(s) is dict and list(s) == ["x"]  # the sites the core answers, by name; no absent site's key
    assert type(s["x"]) is np.ndarray and s["x"].dtype == np.float32 and s["x"].shape == (4, 2)
    grouped = m.get_samples(group_by_chain=True)
    assert "kind=BOOL" in line(last_call(), "value group_by_chain") and list(grouped) == ["x"]
    e = m.get_extra_fields()
    assert type(e) is dict and list(e) == ["diverging"]
    state = m.last_state  # the core's named container: a dict of its three arrays
    assert type(state) is dict and list(state) == ["z", "step_size", "inverse_mass_matrix"]
    assert all(type(v) is np.ndarray and v.dtype == np.float32 for v in state.values())
    assert state["z"].shape == (2, 2) and state["step_size"].shape == (2,)


_MANIFOLDS = [("ClassicalMDS", {}), ("Isomap", {"n_neighbors": 2}), ("LocallyLinearEmbedding", {"n_neighbors": 3}),
              ("MDS", {"max_iter": 2, "n_init": 1}), ("TSNE", {"perplexity": 2, "max_iter": 2, "init": "random"})]


@pytest.mark.parametrize("name,settings", _MANIFOLDS, ids=[m[0] for m in _MANIFOLDS])
def test_a_manifold_returns_itself_its_fit_transform_and_a_subclass_answers_as_it(name, settings):
    # (old test_a_manifold_returns_itself_and_float32_arrays; the library half, float32 (8, 2) rows of each: member
    # case py_a_manifold_answers_float32_rows_of_its_components)
    cls = getattr(ml, name)
    x = np.array([[((5 * i + 3 * j) % 13) / 6.5 - 1.0 for j in range(4)] for i in range(8)], dtype=np.float32)
    model = cls(**settings)
    assert model.fit(x) is model
    assert type(model.get_params()) is dict
    assert model.set_params(n_components=2) is model
    assert "integer=2" in line(last_call(), "value n_components")
    got = model.fit_transform(x)
    rec = last_call()
    assert rec.startswith("member op=%d" % rt.OP_FIT) and "shape=8x4" in line(rec, "array X"), rec
    assert type(got) is np.ndarray and got.dtype == np.float32 and got.shape == (8, 2)  # the core's form, as answered
    assert model.embedding_.dtype == np.float32
    if name == "Isomap":
        error = model.reconstruction_error()
        assert type(error) is float and error == 0.25

    class Passive(cls):
        pass

    sub = Passive(**settings)
    assert last_call().startswith("construct %s" % name)  # a user subclass is its class's state
    out = sub.fit_transform(x)
    assert type(out) is np.ndarray and out.dtype == np.float32 and out.shape == (8, 2)


@pytest.mark.parametrize("make", [lambda: ml.KMeans(n_clusters=2, init="random", n_init=2, max_iter=3, tol=1e30,
                                                    random_state=7),
                                  lambda: ml.MiniBatchKMeans(n_clusters=2, max_iter=3, batch_size=6, tol=0.0,
                                                             max_no_improvement=None, random_state=7)],
                         ids=["KMeans", "MiniBatchKMeans"])
def test_fit_loop_is_a_tuple_of_a_python_int_and_float(make):
    # (old test of the same name: the core answers fit_loop_ as its tuple container, fields 0 and 1 under the nesting
    # root ""; the adapter's one nested reader makes the Python tuple. The library half, an integer of at least one
    # iteration and a float of at least 0 ms: member case py_fit_loop_is_an_int_and_a_float_kmeans_and_minibatch)
    rows = np.array([[-1, 0], [0, 0], [1, 0], [9, 0], [10, 0], [11, 0]], dtype=np.float32)
    loop = make().fit(rows).fit_loop_
    assert type(loop) is tuple and len(loop) == 2
    iterations, milliseconds = loop
    assert type(iterations) is int and type(milliseconds) is float
    assert (iterations, milliseconds) == (3, 1.5)  # the canned fields, read as they are


def test_an_unfitted_causal_objects_digest_is_the_cores_answer():
    # (old test_unfitted_causal_objects_have_no_digest: digest_ is the core's digest of the state, mojolearn_member_digest,
    # whose NotFittedError the package raises as its class, an AttributeError (test_not_fitted_is_a_value_error_and_an_
    # attribute_error), so hasattr is False; the library half, the refusal of each unfitted class: member case
    # py_an_unfitted_causal_object_has_no_digest. The stand-in answers no digest: the call reaches the core by name)
    causal = ml.causal
    for obj in (causal.LogisticRegressionPropensityModel(), causal.IPWEstimator(), causal.DRLearner(),
                causal.NearestNeighborMatch(), causal.SLearner(), causal.TLearner(), causal.XLearner()):
        with pytest.raises(NotImplementedError, match="mojolearn_member_digest"):
            obj.digest_


def test_lowbit_weights_are_classes_made_by_one_call_whose_repr_is_the_cores():
    # (old test_lowbit_weights_are_classes: the classes, their constant format, an instance made by ONE call of the core's
    # lowbit.BF16Weight / Int8Weight with its arrays, its fields the RESULT's, its repr the core's one text; the core's
    # format, shape and repr: member case py_lowbit_weight_classes_answer_their_format_shape_and_repr)
    lowbit = ml.lowbit
    assert isinstance(lowbit.BF16Weight, type) and isinstance(lowbit.Int8Weight, type)
    assert lowbit.BF16Weight.format == "bfloat16" and lowbit.Int8Weight.format == "int8"
    w = lowbit.BF16Weight(np.zeros((2, 3), dtype=np.int32))
    rec = last_call()
    assert isinstance(w, lowbit.BF16Weight) and rec.startswith("function lowbit.BF16Weight")
    assert "dtype=I32" in line(rec, "array bits") and "shape=2x3" in line(rec, "array bits"), rec
    q = lowbit.Int8Weight(np.zeros((2, 3), dtype=np.int8), np.zeros(2, dtype=np.int32))
    assert isinstance(q, lowbit.Int8Weight) and "dtype=I8" in line(last_call(), "array codes")
    # the repr is the core's "repr" field of ONE text, read as a list or a NumPy array of one str: that str
    for held in (["BF16Weight(shape=(2, 3))"], np.array(["BF16Weight(shape=(2, 3))"], dtype=object)):
        made = rt._record_type("BF16Weight", lambda bits, _held=held: {"repr": _held, "format": "bfloat16"},
                               {"format": "bfloat16"}, "repr")
        assert repr(made(None)) == "BF16Weight(shape=(2, 3))"


def test_a_scorer_is_called_with_an_estimator_as_the_cores_scorer_call():
    # (old test_a_scorer_is_called_with_an_estimator: scorer(est, X, y) is ONE call of model_selection.scorer_call with
    # the scorer and the estimator as their handles and X, y as arrays; its score a Python float. The library half,
    # accuracy 1.0: member case py_a_scorer_scores_a_fitted_estimator)
    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    est = ml.LogisticRegression().fit(X, y)
    scorer = ml.metrics.make_scorer(ml.metrics.accuracy_score)
    assert "kind=CALLABLE" in line(last_call(), "value score_func") and "accuracy_score" in last_call()
    score = scorer(est, X, y)
    rec = last_call()
    assert rec.startswith("function model_selection.scorer_call"), rec
    assert "kind=ESTIMATOR" in line(rec, "value scoring") and "kind=ESTIMATOR" in line(rec, "value estimator"), rec
    assert "shape=4x1" in line(rec, "array X") and "shape=4" in line(rec, "array y"), rec
    assert type(score) is float and score == 1.0


def test_multilabel_binarizer_takes_label_sets_as_one_entry_a_sample():
    # (old test_multilabel_binarizer_takes_label_sets: each sample's labels one array-block entry, unkeyed (the record's
    # "array " with an empty key: the block passes no key words, its entries are the method's label sets), as the sample
    # holds them (a list, a Python set or tuple listed, an empty sample, a NumPy sample in its own dtype, texts one TEXT
    # entry), no X; fit answers the estimator. The indicators the core answers: member cases p3prep_multilabel,
    # p3prep_multilabel_text (member_cases_csmoke_c.json) and py_multilabel_binarizer_takes_an_empty_set_and_another_
    # integer_dtype)
    mlb = ml.MultiLabelBinarizer()
    assert mlb.fit([[1, 2], [3], [2, 3]]) is mlb
    rec = last_call()
    assert rec.startswith("member op=%d" % rt.OP_FIT) and "array X" not in rec, rec
    samples = [text for text in rec.splitlines() if text.startswith("array  ")]
    assert len(samples) == 3 and "shape=2" in samples[0] and "sum=3" in samples[0] and "shape=1" in samples[1], rec
    ml.MultiLabelBinarizer().fit([{1, 2}, set(), (3,), np.asarray([2], dtype=np.int16)])
    samples = [text for text in last_call().splitlines() if text.startswith("array  ")]
    assert len(samples) == 4 and "shape=0" in samples[1] and "dtype=I16" in samples[3], samples
    ml.MultiLabelBinarizer().fit([["a", "b"], ["c"], ["b", "c"]])
    samples = [text for text in last_call().splitlines() if text.startswith("array  ")]
    assert len(samples) == 3 and "dtype=TEXT" in samples[0] and "texts=a|b" in samples[0], samples


def test_sequential_append_with_arguments_is_the_layer_method_and_append_of_a_name_is_the_cores_append():
    # (old test_sequential_add_with_arguments_is_the_layer_method: append("linear", 8) is the Python method linear(8),
    # the same call; append("relu") with no arguments is the core's append, its module sent as given. That the two
    # models then hold the same layers: member case py_sequential_add_of_a_layer_name_is_that_layer. Lane w640: add(kind)
    # is PyTorch's append(module), linear's units its out_features)
    added = ml.Sequential()
    assert added.append("linear", 8) is added
    by_add = last_call()
    plain = ml.Sequential()
    assert plain.linear(8) is plain
    assert last_call() == by_add and "integer=8" in line(by_add, "value out_features"), by_add
    assert added.append("relu") is added
    assert "text=relu" in line(last_call(), "value module")
    with pytest.raises(TypeError, match="no layer method"):
        added.append("bogus", 8)


def test_kernel_pca_fit_transform_sends_its_fit_params_as_one_value():
    # (old test_kernel_pca_fit_transform_ignores_fit_params: scikit-learn's **params go as ONE value, params, beside the
    # same X; the core ignores it: member case py_kernel_pca_fit_transform_ignores_its_fit_params)
    X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]], dtype=np.float32)
    plain = np.asarray(ml.KernelPCA(n_components=1).fit_transform(X))
    first = last_call()
    with_params = np.asarray(ml.KernelPCA(n_components=1).fit_transform(X, sample_weight=None))
    second = last_call()
    assert "value params" not in first and "kind=TREE" in line(second, "value params"), second
    assert line(first, "array X") == line(second, "array X")
    assert with_params.tobytes() == plain.tobytes()


# ---- the runtime's last rows (old test_runtime.py): what the package sends and how it lays out the core's answers;
# the library halves are member_cases_old_python.json's py_* cases named in each test

def test_a_refit_is_sized_from_its_own_input():
    # (old test of the same name: each fit_transform asks the form of THIS call, its own X; the stand-in sizes it by
    # the X it is given, so a wider refit answers its own width. Library: py_standard_scaler_refits_from_its_own_input_
    # and_keeps_its_fit_through_set_params)
    s = ml.StandardScaler()
    assert s.fit_transform(_RX).shape == _RX.shape
    wide = np.hstack([_RX, _RX])
    assert s.fit_transform(wide).shape == wide.shape
    assert last_call().startswith("member op=%d" % rt.OP_FIT) and "shape=6x8" in line(last_call(), "array X")


def test_a_shared_table_answer_is_one_table_under_every_decoded_key():
    # (old test_scores_keys_share_one_table: the core answers scores_ as RESULT_SHARED_TABLE, one table under every
    # label's key segment; the package decodes the segments ("%s@form" is "@form", "a%2Eb" is "a.b") and hands the ONE
    # table under each key. Library: py_scores_keys_are_the_labels_and_share_one_table)
    m = gen.LogisticRegressionCV(cv=2).fit(_FX, np.array(["a.b", "@form", "notices", "a.b", "@form", "notices"]))
    scores = m.scores_
    assert set(scores) == {"@form", "a.b", "notices"}
    table = next(iter(scores.values()))
    assert np.asarray(table).ndim == 2 and all(a is table for a in scores.values())


def test_keyed_states_are_a_dict_by_the_numbers_the_core_states():
    # (lane w712a: the canned group "attribute:fitters_": two new states, the names "2", "5" and "@keys" int64 2, 5)
    m = gen.CauseSpecificCoxFitter().fit(_FX, np.arange(1.0, 7.0), np.array([2.0, 5.0, 2.0, 0.0, 5.0, 2.0]))
    before = live_states()
    fitters = m.fitters_
    assert list(fitters) == [2, 5] and all(type(k) is int for k in fitters)
    assert all(type(f) is gen.CoxPHFitter for f in fitters.values())
    assert live_states() == before + 2


def test_an_attribute_of_rank_3_is_read_in_its_shape():
    # (old test_an_attribute_shaped_by_a_setting: the attribute laid out in the rank and extents the core presents;
    # the shape of each covariance type: py_a_gaussian_mixtures_covariances_are_shaped_by_their_type)
    g = ml.GaussianMixture(n_components=2, covariance_type="full", random_state=0).fit(_FX)
    assert np.asarray(g.covariances_).shape == (2, 2, 2)


def test_names_folds_and_a_grids_candidates_are_pythons_forms():
    # (old test_get_feature_names_out_is_text, test_a_splitter_yields_train_and_test_rows,
    # test_parameter_grid_is_a_sequence_of_dicts: names a sequence of str; split a generator of (train, test) pairs;
    # len() an int; iteration dicts of Python values; an item by its index, a negative one as given. The library's
    # names, folds and candidates: py_pca_names_kfold_folds_and_naive_bayes_partial_classes,
    # src/capi/tests/smoke_p3split.h p3s_param_grid, core_forms_check.mojo B3)
    names = ml.PCA(n_components=2).fit(_FX).get_feature_names_out()
    assert len(names) == 2 and all(isinstance(n, str) for n in names)
    cv = ml.KFold(n_splits=2)
    folds = cv.split(_FX)
    assert iter(folds) is folds  # a generator, as scikit-learn's
    folds = list(folds)
    assert len(folds) == 2 == cv.get_n_splits() and all(type(f) is tuple and len(f) == 2 for f in folds)
    seen = []
    for train, test in folds:
        assert not set(np.asarray(train).tolist()) & set(np.asarray(test).tolist())
        seen += np.asarray(test).tolist()
    assert sorted(seen) == list(range(8))
    g = ml.ParameterGrid({"b": ["x", "y", "z"], "a": [1, 2]})
    assert len(g) == 6 and type(len(g)) is int
    every = list(g)
    assert every == [{"a": 1, "b": "x"}, {"a": 1, "b": "y"}]
    assert [type(c) for c in every] == [dict, dict] and type(every[0]["a"]) is int and type(every[0]["b"]) is str
    assert g[-1] == {"a": 2, "b": "z"} and "integer=-1" in line(last_call(), "value ind")
    assert g[0] == {"a": 2, "b": "z"} and "integer=0" in line(last_call(), "value ind")


def test_a_grid_candidate_estimator_is_read_back_as_the_callers_object():
    # (old test_parameter_grid_answers_an_estimator_candidate_as_the_callers_object: the construction notes each
    # estimator the grid passes by its handle, and an ESTIMATOR field the core answers (the handle given: core_forms_check
    # .mojo B3) is read back as that object)
    a, b = ml.Ridge(alpha=1.0), ml.Ridge(alpha=2.0)
    g = ml.ParameterGrid({"estimator": [a, b]})
    nested = g.__dict__["_nested"]
    ha, hb = a.__dict__["_handle"], b.__dict__["_handle"]
    assert nested[ha] is a and nested[hb] is b
    cells = (ctypes.c_int64 * 2)(ha, hb)
    got = rt._field_of((rt.DTYPE_ESTIMATOR, 1, (2,), 16, ctypes.addressof(cells), -1), nested)
    assert got[0] is a and got[1] is b
    one = (ctypes.c_int64 * 1)(hb)
    assert rt._field_of((rt.DTYPE_ESTIMATOR, 0, (), 8, ctypes.addressof(one), -1), nested) is b


def test_partial_fit_sends_its_classes_as_given():
    # (old test_partial_fit_takes_classes: classes= goes as a named value, integers or texts as given; a text y as one
    # TEXT buffer. Library: py_pca_names_kfold_folds_and_naive_bayes_partial_classes)
    nb = ml.GaussianNB()
    assert nb.partial_fit(_FX, np.array([0, 1, 0, 1, 0, 1]), classes=[0, 1]) is nb
    rec = last_call()
    assert rec.startswith("member op=%d" % rt.OP_PARTIAL_FIT) and "value classes" in rec, rec
    t = ml.GaussianNB().partial_fit(_FX, np.array(["no", "yes"] * 3), classes=["no", "yes"])
    rec = last_call()
    assert "kind=TEXT_COLUMN" in line(rec, "value classes") and "no|yes" in line(rec, "value classes"), rec
    assert "dtype=TEXT" in line(rec, "array y"), rec
    assert type(t).__name__ == "GaussianNB"


def test_train_test_split_answers_each_arrays_train_then_test():
    # (old test_train_test_split_takes_its_arrays_positionally: *arrays go as the one array list, each item as given;
    # the core's per-item train and test lists come back as scikit-learn's list X_train, X_test, y_train, y_test. The
    # library's rows: py_a_conditional_output_a_label_encoder_and_a_split_of_two_arrays)
    from mojolearn_capi.model_selection import train_test_split
    Xs = np.arange(20, dtype=np.float64).reshape(10, 2)
    ys = np.arange(10, dtype=np.float64)
    parts = train_test_split(Xs, ys, test_size=0.2, shuffle=False)
    rec = last_call()
    assert rec.startswith("function model_selection.train_test_split"), rec
    items = [text for text in rec.splitlines() if text.startswith("array arrays")]
    assert len(items) == 2 and "shape=10x2" in items[0] and "shape=10" in items[1], rec
    assert "number=0.2" in line(rec, "value test_size") and "kind=BOOL" in line(rec, "value shuffle")
    assert isinstance(parts, list) and len(parts) == 4
    assert [np.asarray(p).shape for p in parts] == [(3, 2), (1, 2), (3,), (1,)]
    # a Python list goes as its row positions there (0 + ... + 9), and its rows come back as the caller's own objects
    rows = [object() for _ in range(10)]
    parts = train_test_split(Xs, rows, test_size=0.2, shuffle=False)
    items = [text for text in last_call().splitlines() if text.startswith("array arrays")]
    assert "dtype=I64" in items[1] and "sum=45" in items[1], items
    assert parts[2] == rows[:3] and all(p is q for p, q in zip(parts[2], rows)) and parts[3] == [rows[3]]


def test_args_a_function_computes_with_go_as_the_values_they_hold():
    # lane w1214a: a list given to block_diag(*arrs) went as its row positions (sum 1 and 0) and the call answered None
    made = ml.linalg.block_diag([10.0, 20.0], [5.0])
    items = [text for text in last_call().splitlines() if text.startswith("array arrs")]
    assert len(items) == 2 and "sum=30" in items[0] and "sum=5" in items[1], items
    assert made is not None and not isinstance(made, (list, tuple))


def test_a_function_of_several_results_answers_them_and_takes_out_as_one_tuple():
    # lane w1214a: special.airy answered None, and out= was no argument of it (it was read as *out)
    z = np.array([1.0, 2.0, 3.0])
    answer = ml.special.airy(z)
    assert isinstance(answer, tuple) and len(answer) == 4 and all(x is not None for x in answer)
    assert "array out" not in last_call()
    ml.special.airy(z, out=tuple(np.zeros(3) for _ in range(4)))
    items = [text for text in last_call().splitlines() if text.startswith("array out")]
    assert len(items) == 4 and all("shape=3" in text for text in items), items
    assert str(inspect.signature(ml.special.airy)).startswith("(z, out=None, *, where=None")


def test_a_method_spelled_as_a_module_function_is_the_same_call():
    # (old test_a_method_spelled_as_a_module_function: hdbscan.approximate_predict(model, X) is model.
    # approximate_predict(X), the same C call and the same answer)
    pts = np.array([[0.1 * (i % 5), 0.1 * (i % 3)] for i in range(10)], dtype=np.float32)
    model = ml.HDBSCAN(min_cluster_size=5, prediction_data=True).fit(pts)
    via_function = ml.hdbscan.approximate_predict(model, pts[:4])
    by_function = last_call()
    via_method = model.approximate_predict(pts[:4])
    assert last_call() == by_function
    assert np.array_equal(np.asarray(via_function[0]), np.asarray(via_method[0]))
    assert np.array_equal(np.asarray(via_function[1]), np.asarray(via_method[1]))


def test_a_kmeans_default_is_the_signatures():
    # (old test_parameters_after_a_fit: a KMeans given nothing has the signature's default, 8; the core's own answer of
    # that default (get_params of a KMeans made with no value) is py_kmeans_parameters_after_a_fit_and_its_model_file's,
    # since the stand-in answers only the values it was given)
    assert inspect.signature(gen.KMeans).parameters["n_clusters"].default == 8


# ---- feature names and warnings (old test_boundary_threads_warnings.py; its Python threads over the real library are
# python_capi/install_check/install_check.py's, its library halves member_cases_old_python.json
# py_a_query_without_the_fits_feature_names_answers_the_same_values, py_partial_fit_keeps_the_first_feature_names and
# tests/native/parity_a_refusals_check_suite.mojo case 14)

@pytest.mark.parametrize("make", [lambda: ml.Ridge(alpha=1.0), lambda: ml.IsolationForest(n_estimators=4,
                                                                                         random_state=0)],
                         ids=["Ridge", "IsolationForest"])
def test_a_dataframes_names_are_sent_and_a_notice_is_the_callers_warning_an_error_filter_stops(make, monkeypatch):
    # (old test_the_feature_name_warning_is_the_callers_and_an_error_filter_stops_the_call: a DataFrame's columns go as
    # the reserved feature_names_in, a NumPy X's as none; a notice the core leaves on the call (MOJOLEARN_NOTICED, its
    # words read with mojolearn_estimator_notice) is raised as its UserWarning at the CALLER's line, and an error
    # filter stops the call. The stand-in leaves no notice: the one call answers NOTICED and the notice read gives the
    # core's words here)
    import pandas as pd
    x = np.array([[((3 * i + j) % 7) / 7.0 for j in range(3)] for i in range(20)], dtype=np.float32)
    frame = pd.DataFrame(x, columns=["a", "b", "c"])
    y = np.array([float(i % 4) for i in range(20)], dtype=np.float32)
    model = make()
    model.fit(frame, y) if isinstance(model, ml.Ridge) else model.fit(frame)
    got = line(last_call(), "value feature_names_in")
    assert "kind=TEXT_COLUMN" in got and "count=3" in got and "a|b|c" in got, got
    want = np.asarray(model.predict(frame)).tobytes()
    assert "a|b|c" in line(last_call(), "value feature_names_in")
    words = "X does not have valid feature names, but %s was fitted with feature names" % type(model).__name__
    real = rt._member_call_named
    monkeypatch.setattr(rt, "_member_call_named", lambda *args: real(*args) or rt.NOTICED)
    monkeypatch.setattr(rt._Estimator, "_notices", lambda self, h: [(words, UserWarning)])
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        got = model.predict(x)  # the caller's line
    assert "value feature_names_in" not in last_call()  # a NumPy X names no columns
    names = [w for w in seen if issubclass(w.category, UserWarning) and "feature names" in str(w.message)]
    assert names, [str(w.message) for w in seen]
    assert str(names[0].message) == words and names[0].filename == __file__
    assert np.asarray(got).tobytes() == want
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning):
            model.predict(x)


def test_partial_fit_sends_each_dataframes_columns_in_its_order():
    # (old test_partial_fit_keeps_the_first_dataframes_columns: each partial step sends the columns it is given, a
    # NumPy X none; that the core keeps the first and refuses them reordered: member case
    # py_partial_fit_keeps_the_first_feature_names)
    import pandas as pd
    frame = pd.DataFrame(np.eye(2, dtype=np.float32), columns=["left", "right"])
    model = ml.MLPRegressor(hidden_layer_sizes=(2,), random_state=2)
    model.partial_fit(frame, [0., 1.])
    rec = last_call()
    assert rec.startswith("member op=%d" % rt.OP_PARTIAL_FIT) and "left|right" in line(rec, "value feature_names_in")
    model.partial_fit(frame.to_numpy(), [0., 1.])
    assert "value feature_names_in" not in last_call()
    model.partial_fit(frame[["right", "left"]], [0., 1.])
    assert "right|left" in line(last_call(), "value feature_names_in")


def test_a_fits_notice_is_raised_as_its_warning_class_at_the_callers_line(monkeypatch):
    # (old test_a_weighted_bagging_without_bootstrap_warns_in_scikit_learns_words, the Python half: a notice the core
    # leaves on a fit is raised as its Python warning class at the caller's line; the words of the weighted Bagging fit
    # without bootstrap are the core's: tests/native/parity_a_refusals_check_suite.mojo case 14)
    words = "When fitting BaggingClassifier with sample_weight it is recommended to use bootstrap=True, got False."
    real = rt._member_call_named
    monkeypatch.setattr(rt, "_member_call_named", lambda *args: real(*args) or rt.NOTICED)
    monkeypatch.setattr(rt._Estimator, "_notices", lambda self, h: [(words, UserWarning)])
    x = np.array([[((3 * i + j) % 7) / 7.0 for j in range(3)] for i in range(20)], dtype=np.float32)
    y = np.array([i % 2 for i in range(20)], dtype=np.int64)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        ml.BaggingClassifier(n_estimators=2, bootstrap=False, random_state=0).fit(
            x, y, sample_weight=np.ones(20, dtype=np.float32))
    assert "shape=20" in line(last_call(), "array sample_weight")
    found = [w for w in seen if w.category is UserWarning and str(w.message) == words]
    assert found and found[0].filename == __file__, [(w.category, str(w.message), w.filename) for w in seen]


# ---- J. THE TABLE X (old test_gbdt_categorical_inputs.py): which piece each column of a numpy, pandas, Arrow or Polars
# X becomes (the stand-in records the table's pieces, src/capi/tests/stand_in/stand_in.mojo `_table_pieces`:
# <KIND>@<feature>:<rows>, a CODES / FIXED_TEXT piece's flags, a CELLS piece's cell tags). What the core keys, fits and
# refuses from them is the C program's (member_cases_old_python.json py_gbdt_table_*) and the core's checks. pandas,
# pyarrow and polars are in the test environment (pixi.toml [feature.test]): a missing one fails here, never skips.

_TCAT = ["red", "green", "blue", "teal", "red", "green", "blue", "teal"]
_TNUM = [0.5, -1.25, 2.0, 0.0, 1.5, -0.5, 3.25, -2.0]
_TY = np.arange(8, dtype=np.float32) % 4


def _table_x(X):
    """The record of GradientBoosting(cat_features=[0]).fit(X, y)'s X."""
    ml.GradientBoosting(n_estimators=8, max_depth=3, cat_features=[0]).fit(X, _TY)
    return line(call("stub.last"), "array X")


def test_numpy_object_columns_are_cells_and_unicode_or_bytes_columns_fixed_text():
    X = np.empty((8, 2), dtype=object)
    X[:, 0] = _TCAT
    X[:, 1] = _TNUM
    got = _table_x(X)
    assert "layout=table" in got and "shape=8x2" in got and "pieces=CELLS@0:8:TTTTTTTT,CELLS@1:8:RRRRRRRR" in got, got
    wide = np.empty((8, 4), dtype=object)  # a strided object view is read through its own strides
    wide[:, 0] = _TCAT
    wide[:, 2] = _TNUM
    assert "pieces=CELLS@0:8:TTTTTTTT,CELLS@1:8:RRRRRRRR" in _table_x(wide[:, ::2])
    U = np.array([[_TCAT[i], repr(_TNUM[i])] for i in range(8)])  # numeric text: the core parses it
    got = _table_x(U)
    assert "pieces=FIXED_TEXT@0:8:%d,FIXED_TEXT@1:8:%d" % (rt._FIXED_UCS4, rt._FIXED_UCS4) in got, got
    assert "pieces=FIXED_TEXT@0:8:0,FIXED_TEXT@1:8:0" in _table_x(U.astype("S"))
    rows = [[_TCAT[i], _TNUM[i]] for i in range(8)]  # list rows: one CELLS piece a column
    assert "pieces=CELLS@0:8:TTTTTTTT,CELLS@1:8:RRRRRRRR" in _table_x(rows)


def test_pandas_columns_are_cells_codes_or_arrow_by_their_dtype():
    import pandas as pd

    def frame(column):
        return pd.DataFrame({"c": column, "x": _TNUM})

    got = _table_x(frame(pd.Series(_TCAT, dtype=object)))
    assert "pieces=CELLS@0:8:TTTTTTTT,NUMBERS@1:8" in got, got
    got = _table_x(frame(pd.Series(_TCAT, dtype="category")))
    assert "pieces=CODES@0:8:0,NUMBERS@1:8" in got, got  # the codes; the categories are the piece's own pieces
    missing = list(_TCAT)
    missing[1] = None
    got = _table_x(frame(pd.Series(missing, dtype=object)))
    assert "pieces=CELLS@0:8:TNTTTTTT" in got, got  # a missing cell is its own kind: the core makes it one category
    got = _table_x(frame(pd.Series(_TCAT, dtype=pd.StringDtype("pyarrow"))))
    assert "pieces=ARROW@0:8" in got, got  # an Arrow-backed column by its chunk, by pointer
    codes = pd.DataFrame({"c": pd.Series([i % 4 for i in range(8)], dtype="category"), "x": _TNUM})
    assert "pieces=CODES@0:8:0,NUMBERS@1:8" in _table_x(codes)  # numeric categories: still codes and categories


def test_arrow_and_polars_columns_are_arrow_pieces_by_chunk():
    import polars as pl
    import pyarrow as pa
    got = _table_x(pa.table({"c": pa.array(_TCAT), "x": pa.array(_TNUM)}))
    assert "shape=8x2" in got and "pieces=ARROW@0:8,ARROW@1:8" in got, got
    got = _table_x(pa.table({"c": pa.array(_TCAT, type=pa.large_string()), "x": pa.array(_TNUM)}))
    assert "pieces=ARROW@0:8,ARROW@1:8" in got, got
    chunked = pa.table({"c": pa.chunked_array([_TCAT[:3], _TCAT[3:]]), "x": pa.chunked_array([_TNUM[:3], _TNUM[3:]])})
    got = _table_x(chunked)
    assert got.count("ARROW@0:") == 2 and "ARROW@0:3" in got and "ARROW@0:5" in got, got  # one piece a chunk
    got = _table_x(pa.table({"c": pa.array(_TCAT), "x": pa.array(_TNUM)}).slice(2, 5))
    assert "shape=5x2" in got and "ARROW@0:5" in got, got  # a slice's offset is the core's to read
    got = _table_x(pa.table({"c": pa.array(_TCAT).dictionary_encode(), "x": pa.array(_TNUM)}))
    assert "pieces=ARROW@0:8,ARROW@1:8" in got, got  # a dictionary column as Arrow gives it
    got = _table_x(pl.DataFrame({"c": _TCAT, "x": _TNUM}))
    assert "shape=8x2" in got and got.count("ARROW@") == 2, got


def test_an_eval_set_frame_and_arrow_backed_categories_go_as_table_pieces():
    # (old test_eval_set_text_forms_agree and test_arrow_categories_of_a_categorical: eval_set's held-out X goes in the
    # call's array block as the same table form X takes; a Categorical whose categories are an Arrow-backed Index is
    # its codes. The keys of both: interchange_check.mojo test_an_eval_set_table_is_keyed_as_x_and_refused_under_its_
    # own_name and test_a_category_is_one_key_whatever_piece_carries_it)
    import pandas as pd
    rows = [[_TCAT[i], _TNUM[i]] for i in range(8)]
    frame = pd.DataFrame({"c": pd.Series(_TCAT[4:], dtype="category"), "x": _TNUM[4:]})
    ml.GradientBoosting(n_estimators=8, max_depth=3, cat_features=[0]).fit(rows, _TY, eval_set=(frame, _TY[4:]))
    rec = call("stub.last")
    tables = [t for t in rec.splitlines() if t.startswith("array eval_set") and "layout=table" in t]
    assert len(tables) == 1 and "pieces=CODES@0:4:0,NUMBERS@1:4" in tables[0], rec
    arrow_categories = pd.CategoricalDtype(pd.Index(["blue", "green", "red", "teal"], dtype=pd.StringDtype("pyarrow")))
    got = _table_x(pd.DataFrame({"c": pd.Series(_TCAT, dtype=arrow_categories), "x": _TNUM}))
    assert "pieces=CODES@0:8:0,NUMBERS@1:8" in got, got


def test_one_constraint_or_a_sequence_of_them_goes_as_array_lists():
    """lane w747b: optimize.milp's constraints, SciPy's one (A, b_l, b_u) or a sequence of such tuples: each C array
    list holds one item a constraint; a side no constraint gives is left out; a single constraint's nested tuples
    are never read as several constraints."""
    a = np.ones((2, 2))
    inf = float("inf")
    items = rt._items_of_tuples
    assert items((), 0) is None and items(None, 0) is None
    one = (a, -inf, [4.0, 6.0])
    assert items(one, 0)[0] is a and len(items(one, 0)) == 1
    assert items(one, 1) == [-inf] and items(one, 2) == [[4.0, 6.0]]
    assert items((a, None, 4.0), 1) is None and items((a,), 2) is None
    b = np.ones(2)
    for several in ([(a, 0.0, 4.0), (b, 0.5, 0.5)], ((a, 0.0, 4.0), (b, 0.5, 0.5))):
        matrices = items(several, 0)
        assert matrices[0] is a and matrices[1] is b and len(matrices) == 2
        assert items(several, 1) == [0.0, 0.5] and items(several, 2) == [4.0, 0.5]
    assert items([(a, 0.0, 4.0)], 1) == [0.0]
    nested = (((1.0, 1.0), (1.0, -1.0)), (1.7, 0.5), (4.0, 0.5))
    assert [items(nested, k) for k in range(3)] == [[nested[0]], [nested[1]], [nested[2]]]


def test_a_tuple_of_ints_is_sent_as_ints():
    """(3, 1) as INTEGERS, exact; (3.0, 1.0) and (3, 1.0) as NUMBERS; ints outside int64 keep the double form. The
    neural layers tell (3, 1) from (3.0, 1.0) (autograd/sequential_admit.mojo `_items`): sent as doubles,
    Sequential(input_shape=(3, 1)), reshape((2, 8)) and permute((1, 0)) were refused (2026-12-17)."""
    for given in ((3, 1), [3, 1], (-1,)):
        named = rt._pack(rt._Named(), b"k", given, "")
        assert named.kinds == [rt._VALUE["integers"] | rt.VALUE_STRIDED], given
    for given in ((3.0, 1.0), (3, 1.0), (1 << 70, 1)):
        named = rt._pack(rt._Named(), b"k", given, "")
        assert named.kinds == [rt._VALUE["tuple"]], given


def method_body(module, name):
    """The Python function of a row that is a method's body (tools/ops/method_bodies.py): no name of its module."""
    from mojolearn_capi import _generated_functions as gen
    assert name not in dir(getattr(ml, module)) and name not in gen.FUNCTIONS[module], name
    return gen.METHOD_BODIES[module][name]


def test_a_method_s_body_is_no_public_function():
    """lane w1105: one public name for one thing. What a class's method calls is not exported a second time; a function
    the reference has under its own name (splev, pairwise_distances) stays, and so does every method."""
    from mojolearn_capi import _generated_functions as gen
    for module, bodies in gen.METHOD_BODIES.items():
        assert bodies and not set(bodies) & set(gen.FUNCTIONS[module]), module
        for name, body in bodies.items():
            assert body.__name__.startswith("_") and callable(body), (module, name)
    assert "splev" in dir(ml.interpolate) and "pairwise_distances" in dir(ml.metrics)
    assert callable(ml.interpolate.PPoly.from_spline) and callable(ml.interpolate.interp1d.__call__)
    for module, name in (("interpolate", "interp1d_values"), ("interpolate", "ppoly_from_spline")):
        assert method_body(module, name) is not None
        with pytest.raises(AttributeError):
            getattr(getattr(ml, module), name)


def test_an_interpolator_object_makes_its_functions_calls():
    """lane w779: scipy.interpolate's classes hold what their functions take besides a method's own arguments: interp1d(x,
    y, kind)(t) makes exactly the C call interp1d_values(x, y, t, kind) makes, so its answer is the function's. A value of
    the call that is also held stands for the held one when it is given; None leaves it. SciPy's names and order, a
    wrong name refused; the arguments are attributes."""
    x, y, t = np.array([0.0, 1.0, 3.0]), np.array([0.0, 10.0, 30.0]), np.array([0.5, 2.0])
    ip = ml.interpolate
    method_body("interpolate", "interp1d_values")(x, y, t, "nearest")
    want = last_call()
    line = ip.interp1d(x, y, "nearest")
    line(t)
    assert last_call() == want and want.startswith("function interpolate.interp1d_values\n")
    assert line.x is x and line.y is y and line.kind == "nearest"
    axes, values, xi = (np.array([0.0, 1.0]),) * 2, np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[0.5, 0.5]])
    grid = ip.RegularGridInterpolator(axes, values, method="nearest")
    for own, method in (({}, "nearest"), ({"method": "linear"}, "linear"), ({"method": None}, "nearest")):
        ip.interpn(axes, values, xi, method=method)
        want = last_call()
        grid(xi, **own)
        assert last_call() == want and want.startswith("function interpolate.interpn\n"), own
    with pytest.raises(TypeError):
        ip.interp1d(x, y, kinds="nearest")
    with pytest.raises(TypeError):
        ip.interp1d(x)
    for name in ("PPoly", "CubicSpline", "CubicHermiteSpline", "PchipInterpolator", "Akima1DInterpolator", "BPoly",
                 "BSpline", "RBFInterpolator", "NearestNDInterpolator", "LinearNDInterpolator",
                 "CloughTocher2DInterpolator"):
        assert isinstance(getattr(ip, name), type) and getattr(ip, name).__name__ == name, name


def test_an_interpolator_object_s_own_method_changes_it():
    """lane w785: as SciPy's, set_yi changes the object itself and answers nothing: the object then makes the calls of one
    made with the new values. A derivative has no data. The class's constructors (PPoly.from_spline) make their function's
    call and answer the object, with the extrapolate asked for, and BSpline has tck."""
    x, y, z, t = np.array([0.0, 1.0, 3.0]), np.array([0.0, 10.0, 30.0]), np.array([5.0, 6.0, 8.0]), np.array([0.5, 2.0])
    ip = ml.interpolate
    ip.BarycentricInterpolator(x, z)(t)
    want = last_call()
    curve = ip.BarycentricInterpolator(x, y)
    curve(t)
    assert last_call() != want and want.startswith("function interpolate.barycentric_interpolate\n")
    assert curve.set_yi(z) is None
    assert last_call().startswith("function interpolate.barycentric_weights\n") and "\narray yi " in last_call()
    assert curve.yi is z and curve.xi is x
    curve(t)
    assert last_call() == want
    spline = ip.UnivariateSpline(x, y)
    slope = spline.derivative()
    assert type(slope) is ip.UnivariateSpline and slope.x is None and slope.y is None and spline.x is x
    knots, coefs = np.array([0.0, 0.0, 1.0, 1.0]), np.array([0.0, 1.0])
    from mojolearn_capi import _generated_functions as gen
    made = gen.interpolate_ppoly_from_spline((knots, coefs, 1))  # (its function's form that answers the object)
    want = last_call()
    pieces = ip.PPoly.from_spline((knots, coefs, 1), extrapolate="periodic")
    assert last_call() == want and type(pieces) is type(made) is ip.PPoly
    assert pieces.extrapolate == "periodic" and made.extrapolate is True
    lines = ip.BSpline(knots, coefs, 1, extrapolate=False)
    assert ip.PPoly.from_spline(lines).extrapolate is False
    assert lines.tck[0] is lines.t and lines.tck[1] is lines.c and lines.tck[2] == lines.k
    with pytest.raises(TypeError):
        ip.PPoly.from_spline(3)
    ip.BSpline(knots, coefs, 1)
    want = last_call()
    fast = ip.BSpline.construct_fast(knots, coefs, 1, extrapolate=False, axis=1)
    assert last_call() == want and type(fast) is ip.BSpline and fast.extrapolate is False and fast.axis == 1
    # the options of SciPy's query go by name behind any number of coordinate arrays
    values = np.array([5.0, 7.0])
    method_body("interpolate", "nearest_nd_interpolator")(np.eye(2), values, (x, y), p=1.0)
    want = last_call()
    ip.NearestNDInterpolator(np.eye(2), values)(x, y, p=1.0)
    assert last_call() == want


def test_a_nonlinear_constraint_is_sent_whole_and_given_by_its_handle():
    """lane w819: NonlinearConstraint's program goes as its handle, a side as one number or one a value (infinite ones too),
    keep_feasible as given; minimize's and shgo's constraints take the object itself."""
    opt = ml.optimize
    rule = opt.NonlinearConstraint(ml.UserObjective("g.prog"), 1.0, [2.0, np.inf], keep_feasible=True)
    rec = last_call()
    assert "kind=ESTIMATOR" in line(rec, "value fun") and "kind=FLOAT" in line(rec, "value lb")
    assert " count=2" in line(rec, "value ub") and "kind=BOOL" in line(rec, "value keep_feasible")
    opt.minimize("rosenbrock", np.array([1.5, 0.5]), method="trust-constr", constraints=rule)
    got = line(last_call(), "value ineq_constraint")
    assert "kind=ESTIMATOR" in got and ("handle=%d" % rule._handle) in got, got


def test_a_tree_and_a_rectangle_are_given_as_themselves():
    """lane w819: a method that takes another k-d tree, or another Rectangle, takes the object: the call with its points,
    or its bounds; count_neighbors' weights are SciPy's pair, or one array for both trees."""
    sp = ml.spatial
    points, others = np.eye(2, dtype=np.float32), np.ones((3, 2), dtype=np.float32)
    tree = sp.KDTree(points)
    for call in (lambda other: tree.query_ball_tree(other, 1.0), lambda other: tree.count_neighbors(other, 1.0),
                 lambda other: tree.sparse_distance_matrix(other, 1.0)):
        call(others)
        want = last_call()
        call(sp.cKDTree(others))
        assert last_call() == want and "\narray other " in want
    assert "\narray weights " not in want
    w = np.array([2.0, 3.0])
    tree.count_neighbors(tree, 1.0, 2.0, (w, w))
    want = last_call()
    assert "\narray weights " in want and "\narray other_weights " in want
    tree.count_neighbors(tree, 1.0, weights=w)
    assert last_call() == want
    tree.count_neighbors(tree, 1.0, weights=(w, None))
    assert "\narray weights " in last_call() and "\narray other_weights " not in last_call()
    box = sp.Rectangle([1.0, 1.0], [0.0, 0.0])
    box.min_distance_rectangle(box.bounds)
    want = last_call()
    box.min_distance_rectangle(box)
    assert last_call() == want and want.startswith("function spatial.rectangle_min_distance_rectangle\n")


def test_an_object_is_its_array_where_a_function_takes_one_and_has_its_operators():
    """lane w813: minimize's hess given a BFGS object is the call with hess_strategy, the object's strategy; StateSpace's
    operators are its methods' calls, with another system, a number on either side, and alone."""
    opt, x0 = ml.optimize, np.array([1.5, 0.5])
    rule = opt.BFGS(init_scale=2.0)
    opt.minimize("rosenbrock", x0, method="trust-constr", hess_strategy=rule.strategy)
    want = last_call()
    assert want.startswith("function optimize.minimize\n") and "\narray hess_strategy " in want
    opt.minimize("rosenbrock", x0, method="trust-constr", hess=rule)
    assert last_call() == want
    one = np.array([[1.0]])
    a, b = ml.signal.StateSpace(one, one, one, one), ml.signal.StateSpace(one, one, one, one)
    for symbol, made in (("series", lambda: a * b), ("parallel", lambda: a + b), ("difference", lambda: a - b)):
        assert type(made()) is ml.signal.StateSpace
        assert last_call().startswith("function signal.system_%s\n" % symbol) and "\narray other_A " in last_call()
    k = np.array(2.0)
    for method, made in (("scaled", lambda: a * k), ("scaled_output", lambda: k * a), ("divided", lambda: a / k),
                         ("offset", lambda: a + k), ("offset_less", lambda: a - k), ("offset_from", lambda: k - a)):
        getattr(a, method)(k)
        want = last_call()
        made()
        assert last_call() == want and want.startswith("function signal.system_%s\n" % method), method
    a.negated()
    want = last_call()
    -a
    assert last_call() == want


def test_a_path_object_brings_its_knots_and_its_interpolation():
    """lane w1325: a control path is its coefficients where cdeint takes a path, and its knots and its interpolation go with
    them."""
    func, z0, t = ml.UserObjective("g.prog"), np.array([1.0]), np.array([0.0, 2.0])
    path = ml.cde.LinearInterpolation(np.array([0.0, 1.0, 3.0]))
    ml.cde.cdeint(path.X, func, z0, t, grid_points=path.grid_points, interpolation="linear")
    want = last_call()
    ml.cde.cdeint(path, func, z0, t)
    rec = last_call()
    assert rec.startswith("function cde.cdeint\n") and "kind=ESTIMATOR" in line(rec, "value func")
    for head in ("array X", "array grid_points", "value interpolation"):
        assert line(rec, head) == line(want, head)
    assert "text=linear" in line(rec, "value interpolation")


def test_a_frozen_distribution_makes_its_function_forms_call():
    """lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4): scipy.stats' frozen form. stats.norm(loc, scale).cdf(x) makes
    exactly the C call stats.norm.cdf(x, loc, scale) makes (the same record: function, arrays, values), so its answer
    is the function form's, bit for bit; a shape parameter (stats.t's df) is held the same way and is required, as
    SciPy's t(df); the module stays the function form's namespace; the object holds args / kwds and its dist, and
    has exactly the module's functions as methods (no stub of a method the core does not serve)."""
    x = np.array([0.0, 1.0, 2.0])
    ml.stats.norm.cdf(x, 1.0, 2.0)
    want = last_call()
    frozen = ml.stats.norm(1.0, scale=2.0)
    frozen.cdf(x)
    assert last_call() == want and want.startswith("function stats.norm.cdf\n")
    assert "array loc " in want and "array scale " in want
    ml.stats.t.ppf(0.25, 3.0, loc=0.5, device="cpu")
    want = last_call()
    ml.stats.t(3.0, loc=0.5, device="cpu").ppf(0.25)
    assert last_call() == want and want.startswith("function stats.t.ppf\n")
    # audit w656a: args and kwds AS GIVEN, as SciPy's rv_frozen holds them (norm(1.0, scale=2.0).args is (1.0,))
    assert frozen.args == (1.0,) and frozen.kwds == {"scale": 2.0}
    assert frozen.dist is ml.stats.norm and callable(ml.stats.norm) and callable(ml.stats.norm.cdf)
    assert ml.stats.t(3.0).args == (3.0,) and ml.stats.t(3.0).kwds == {}
    # audit w656a: logcdf and logsf joined (function forms of the one tail body), the same call as the function form
    ml.stats.norm.logcdf(x, 1.0, 2.0)
    want = last_call()
    frozen.logcdf(x)
    assert last_call() == want and want.startswith("function stats.norm.logcdf\n")
    for name in ("cdf", "sf", "ppf", "isf", "pdf", "logpdf", "logcdf", "logsf"):
        assert callable(getattr(frozen, name)), name
    # lane w705b: the methods of none, one or several own arguments, each its function form's call
    heavy = ml.stats.t(3.0, 1.0, scale=2.0)
    for name, own, keywords in (("mean", (), {}), ("var", (), {}), ("std", (), {}), ("median", (), {}),
                                ("support", (), {}), ("entropy", (), {}), ("interval", (0.9,), {}),
                                ("moment", (3,), {}), ("stats", (), {}), ("stats", (), {"moments": "sk"}),
                                ("expect", (), {"lb": 0.0, "conditional": True}),
                                ("rvs", (), {"size": (2, 3), "random_state": 7})):
        getattr(ml.stats.t, name)(*own, 3.0, 1.0, scale=2.0, **keywords)
        want = last_call()
        getattr(heavy, name)(*own, **keywords)
        assert last_call() == want and want.startswith("function stats.t.%s\n" % name), name
    ml.stats.norm.rvs(1.0, 2.0, 3, 7)
    want = last_call()
    frozen.rvs(3, 7)  # (SciPy's rv_frozen.rvs(size, random_state): by position too)
    assert last_call() == want
    with pytest.raises(TypeError):
        ml.stats.t()  # df is required, as SciPy's t(df)
    with pytest.raises(TypeError):
        ml.stats.norm(1.0, 2.0, 3.0)  # two positional arguments at most (loc, scale)
    with pytest.raises(TypeError):
        ml.stats.norm(locc=1.0)  # audit w656a: a wrong name is refused at construction, as SciPy's _parse_args

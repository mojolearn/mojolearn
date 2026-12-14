# SPDX-License-Identifier: Apache-2.0
"""THE LIGHT FORMS TEST of the Python adapter (lane w18-stub, 2026-12-12): the adapter over the STUB core library
(src/capi/tests/stub/mojolearn_stub.c, built by tools/ops/adapter_forms.sh into a directory of its own and named by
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


# ---- THE SIZING CALL: mojolearn_function_call_form takes no data, so each array's real rank, shape and element dtype
# must reach it in its words (a described array's bare MOJOLEARN_LAYOUT_STRIDED word read as float32)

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

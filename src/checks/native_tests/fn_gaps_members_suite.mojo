# SPDX-License-Identifier: Apache-2.0
"""THE MEMBER ROWS checks-fn left without a successor (lane fn-gaps, 2026-12-09): the old tests of the spherical
transforms, Pelt and WaveletPacket (216b2387dc bindings/mojolearn/tests/test_fft_boundary.py test_sht_constant_field,
test_sht_refusals, test_vector_sht_roundtrip_and_shapes, test_vector_sht_refusals; test_signal_filters.py
test_changepoint_forms_and_refusals, test_wavelet_shapes_and_refusals), run through the core's own steps: a state
made by name (core/member_state_ops.mojo `member_state_new_named`), fitted (`member_state_fit`) and called
(core/member_host_door.mojo `member_host_call_result`), as the C library runs them. The numerics are already checked
by oracle_sht.mojo, x_fft_check.mojo and oracle_signal.mojo; these are the defaults, attributes, shapes, node paths,
orders and refusals:

  RealSHT / InverseRealSHT   lmax, mmax defaults per grid (lmax=0 reads as None), nlat / nlon kept; grid 'healpix',
                             norm 'unit', mmax 10 and device 'tpu' refused; a row of the wrong field size refused; a
                             real input to the inverse refused; one forward row answers one row of coefficients
  RealVectorSHT / Inverse    defaults (lmax = nlat, mmax = nlon // 2 + 1); a scalar field refused; real input to the
                             inverse refused; grid 'healpix' refused
  Pelt                       model='l2', jump=5 on 20 zeros, 20 fives, 20 minus twos: predict(pen=1.0) is [20, 40, 60];
                             model='rbf' and pen=-1 refused; predict before fit refused ("call fit")
  WaveletPacket              haar, maxlevel 2 on 32 samples: get_level(2) paths aa ad da dd, freq order aa ad dd da;
                             tree['ad'] is node 'ad', tree[''] the data; order 'bogus', level 3 and path 'aaa' refused;
                             reconstruct() answers 32 samples equal to the data (haar is exact) and becomes the data

Light: one small construction per row; serial (each body is a handful of calls on one state).
"""
from checks.native_tests.testsuite_cases import require
from checks.native_tests.parity_b_common import (
    Kw, Failures, pb_new, pb_free, pb_new_refusal, pb_fit, pb_call_kw, pb_field, pb_attr, texts_of, has_words,
    shown, shown_texts, same_texts,
)
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_FAMILY_QUERY
from core.member_schema_types import SchemaValue
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find
from core.member_state_table import member_state_find
from core.member_host_door import member_host_call_result
from core.result_store import ResultArray


def _texts(results: List[ResultArray], name: String) raises -> List[String]:
    """The TEXT result field named `name`."""
    for i in range(len(results)):  # small-loop(a few fields)
        if results[i].name == name:
            return texts_of(results[i])
    raise Error("no result field " + name)


def _transform(handle: Int, words: List[Float32], rows: Int, cols: Int, dtype: Int) raises -> List[ResultArray]:
    """`__call__` of a spherical transform state on X of `dtype` (MEMBER_F32 rows x cols, or MEMBER_C64 rows x cols
    complex elements: 2 cols float32 words each), as the C library hands X."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_method_find(e, String("__call__"))
    require(which >= 0, e.name + " has no __call__ in the core schema")
    var op = e.methods[which].op
    var query = e.methods[which].query
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(Int(words.unsafe_ptr()), rows, cols, dtype)
    call.y = MemberMatrix()
    call.weights = MemberMatrix()
    call.flags = 0
    if query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = query
    var kept = List[ResultArray]()
    var keys = List[String]()
    var values = List[SchemaValue]()
    member_host_call_result(entry[].plan, entry[].record, op, call, keys, values, kept)
    _ = len(words)  # read through call.x above (AGENTS.md part 6)
    return kept^


def _transform_refusal(handle: Int, words: List[Float32], rows: Int, cols: Int, dtype: Int) raises -> String:
    try:
        _ = _transform(handle, words, rows, cols, dtype)
    except error:
        return String(error)
    return String("")


def _sht(name: String, nlat: Int, nlon: Int, grid: String) raises -> Int:
    var kw = Kw()
    kw.put_int(String("nlat"), nlat)
    kw.put_int(String("nlon"), nlon)
    kw.put_text(String("grid"), grid)
    return pb_new(name, kw)


def _one(handle: Int, attr: String) raises -> Int:
    var v = pb_attr(handle, attr)
    require(len(v) == 1, attr + " holds " + String(len(v)) + " values")
    return Int(v[0])


def _refused_with(name: String, kw: Kw, words: String) raises:
    var got = pb_new_refusal(name, kw)
    require(has_words(got, words), name + ": want a refusal naming '" + words + "', got '" + got + "'")


def check_sht_defaults_and_shapes() raises:
    # (nlat 8, nlon 16): mmax nlon // 2 + 1 = 9; lmax nlat = 8, nlat - 1 = 7 on the Lobatto grid
    var grids: List[String] = [String("equiangular"), String("legendre-gauss"), String("lobatto")]
    for g in range(3):  # small-loop(the three grids)
        var h = _sht(String("RealSHT"), 8, 16, grids[g])
        try:
            require(_one(h, String("nlat")) == 8 and _one(h, String("nlon")) == 16, grids[g] + ": nlat / nlon kept")
            require(_one(h, String("lmax")) == (7 if g == 2 else 8), grids[g] + ": lmax default")
            require(_one(h, String("mmax")) == 9, grids[g] + ": mmax default")
        finally:
            pb_free(h)
    # lmax=0 / mmax=0 read as None (the schema's none word 0), as torch-harmonics' `lmax or nlat`
    var kw = Kw()
    kw.put_int(String("nlat"), 8)
    kw.put_int(String("nlon"), 16)
    kw.put_int(String("lmax"), 0)
    kw.put_int(String("mmax"), 0)
    var z = pb_new(String("RealSHT"), kw)
    try:
        require(_one(z, String("lmax")) == 8 and _one(z, String("mmax")) == 9, "lmax=0 / mmax=0 take the defaults")
    finally:
        pb_free(z)
    # one forward field (one row of nlat * nlon float32 words) answers one row of complex coefficients
    var f = _sht(String("RealSHT"), 8, 16, String("legendre-gauss"))
    try:
        var field = List[Float32](length=8 * 16, fill=Float32(1.0))
        var got = _transform(f, field, 1, 8 * 16, MEMBER_F32)
        require(len(got) >= 1 and got[0].rows == 1, "one field in, one row of coefficients out")
    finally:
        pb_free(f)
    var v = _sht(String("RealVectorSHT"), 6, 12, String("equiangular"))
    try:
        require(_one(v, String("lmax")) == 6 and _one(v, String("mmax")) == 7, "RealVectorSHT defaults")
    finally:
        pb_free(v)
    var iv = _sht(String("InverseRealVectorSHT"), 6, 12, String("equiangular"))
    try:
        require(_one(iv, String("lmax")) == 6 and _one(iv, String("mmax")) == 7, "InverseRealVectorSHT defaults")
    finally:
        pb_free(iv)


def check_sht_refusals() raises:
    var names: List[String] = [String("RealSHT"), String("RealVectorSHT")]
    for i in range(2):  # small-loop(the scalar and the vector transform)
        var grid = Kw()
        grid.put_int(String("nlat"), 8)
        grid.put_int(String("nlon"), 16)
        grid.put_text(String("grid"), String("healpix"))
        _refused_with(names[i], grid, String("Unknown quadrature mode"))
    var norm = Kw()
    norm.put_int(String("nlat"), 8)
    norm.put_int(String("nlon"), 16)
    norm.put_text(String("norm"), String("unit"))
    _refused_with(String("RealSHT"), norm, String("Unknown normalization mode"))
    var mmax = Kw()
    mmax.put_int(String("nlat"), 8)
    mmax.put_int(String("nlon"), 16)
    mmax.put_int(String("mmax"), 10)
    _refused_with(String("RealSHT"), mmax, String("mmax must be between 1 and nlon // 2 + 1 = 9, got 10"))
    var device = Kw()
    device.put_int(String("nlat"), 8)
    device.put_int(String("nlon"), 16)
    device.put_text(String("device"), String("tpu"))
    _refused_with(String("RealSHT"), device, String("device must be 'gpu', 'cpu' or None"))
    # a field of 8 x 15 words where the transform reads 8 x 16
    var h = _sht(String("RealSHT"), 8, 16, String("equiangular"))
    try:
        var short = List[Float32](length=8 * 15, fill=Float32(0.0))
        var got = _transform_refusal(h, short, 1, 8 * 15, MEMBER_F32)
        require(has_words(got, "each row of X is one field of"), "a short field refused: '" + got + "'")
    finally:
        pb_free(h)
    # the inverse takes complex coefficients: a real input is refused
    var ih = _sht(String("InverseRealSHT"), 8, 16, String("equiangular"))
    try:
        var real = List[Float32](length=8 * 9, fill=Float32(0.0))
        var got = _transform_refusal(ih, real, 1, 8 * 9, MEMBER_F32)
        require(has_words(got, "this transform takes complex"), "a real inverse input refused: '" + got + "'")
    finally:
        pb_free(ih)
    # the vector transform reads two components a field: one scalar field is refused
    var vh = _sht(String("RealVectorSHT"), 8, 16, String("equiangular"))
    try:
        var scalar = List[Float32](length=8 * 16, fill=Float32(0.0))
        var got = _transform_refusal(vh, scalar, 1, 8 * 16, MEMBER_F32)
        require(has_words(got, "each row of X is one field of"), "a scalar field to the vector transform: '" + got
                + "'")
    finally:
        pb_free(vh)
    var ivh = _sht(String("InverseRealVectorSHT"), 8, 16, String("equiangular"))
    try:
        var real = List[Float32](length=2 * 8 * 9, fill=Float32(0.0))
        var got = _transform_refusal(ivh, real, 1, 2 * 8 * 9, MEMBER_F32)
        require(has_words(got, "this transform takes complex"), "a real vector inverse input refused: '" + got + "'")
    finally:
        pb_free(ivh)


def _pelt_signal() -> List[Float32]:
    var x = List[Float32](capacity=60)
    for i in range(60):  # small-loop(the old test's 60 samples)
        x.append(Float32(0.0) if i < 20 else (Float32(5.0) if i < 40 else Float32(-2.0)))
    return x^


def check_pelt() raises:
    var x = _pelt_signal()
    var none = List[Float32]()
    var kw = Kw()
    kw.put_text(String("model"), String("l2"))
    kw.put_int(String("jump"), 5)
    var h = pb_new(String("Pelt"), kw)
    try:
        var pen = Kw()
        pen.put_float(String("pen"), 1.0)
        var early = String("")
        try:
            _ = pb_call_kw(h, String("predict"), none, 0, 0, pen)
        except error:
            early = String(error)
        require(has_words(early, "call fit"), "Pelt.predict before fit: '" + early + "'")
        pb_fit(h, x, 60, 1, none)
        var got = pb_field(pb_call_kw(h, String("predict"), none, 0, 0, pen), String("breakpoints"))
        require(len(got) == 3 and got[0] == 20.0 and got[1] == 40.0 and got[2] == 60.0,
                "Pelt(model='l2', jump=5).fit(x).predict(pen=1.0): " + shown(got) + ", want [20, 40, 60]")
        var negative = Kw()
        negative.put_float(String("pen"), -1.0)
        var refused = String("")
        try:
            _ = pb_call_kw(h, String("predict"), none, 0, 0, negative)
        except error:
            refused = String(error)
        require(has_words(refused, "ValueError: mojolearn.signal.Pelt.predict: pen must be a non-negative number"),
                "pen=-1 refused: '" + refused + "'")
    finally:
        pb_free(h)
    # model='rbf' is refused, at construction or at the fit (the old test raised it from fit)
    var rbf = Kw()
    rbf.put_text(String("model"), String("rbf"))
    var words = pb_new_refusal(String("Pelt"), rbf)
    if words.byte_length() == 0:
        var r = pb_new(String("Pelt"), rbf)
        try:
            pb_fit(r, x, 60, 1, none)
        except error:
            words = String(error)
        pb_free(r)
    require(has_words(words, "model='rbf' is not available"), "model='rbf' refused: '" + words + "'")
    _ = len(x)


def check_wavelet_packet() raises:
    var kw = Kw()
    kw.put_text(String("wavelet"), String("haar"))
    kw.put_int(String("maxlevel"), 2)
    var h = pb_new(String("WaveletPacket"), kw)
    var none = List[Float32]()
    try:
        # the data as one row of 32 samples (the default axis -1 transforms along the row)
        var data = List[Float32](capacity=32)
        for i in range(32):  # small-loop(the old test's 32 samples)
            data.append(Float32((i * 7) % 5) - Float32(2.0))
        pb_fit(h, data, 1, 32, none)
        var level = Kw()
        level.put_int(String("level"), 2)
        var natural = _texts(pb_call_kw(h, String("get_level"), none, 0, 0, level), String("path"))
        var want_natural: List[String] = [String("aa"), String("ad"), String("da"), String("dd")]
        require(same_texts(natural, want_natural), "get_level(2) paths " + shown_texts(natural))
        var freq_kw = Kw()
        freq_kw.put_int(String("level"), 2)
        freq_kw.put_text(String("order"), String("freq"))
        var freq = _texts(pb_call_kw(h, String("get_level"), none, 0, 0, freq_kw), String("path"))
        var want_freq: List[String] = [String("aa"), String("ad"), String("dd"), String("da")]
        require(same_texts(freq, want_freq), "get_level(2, 'freq') paths " + shown_texts(freq))
        var node_kw = Kw()
        node_kw.put_text(String("path"), String("ad"))
        var node = _texts(pb_call_kw(h, String("__getitem__"), none, 0, 0, node_kw), String("path"))
        require(len(node) == 1 and node[0] == "ad", "tree['ad'] is node 'ad' (level 2, node_name 'd')")
        var root_kw = Kw()
        root_kw.put_text(String("path"), String(""))
        var root = pb_call_kw(h, String("__getitem__"), none, 0, 0, root_kw)
        var root_path = _texts(root, String("path"))
        require(len(root_path) == 1 and root_path[0] == "", "tree[''] is the root (level 0)")
        var bogus = Kw()
        bogus.put_int(String("level"), 2)
        bogus.put_text(String("order"), String("bogus"))
        var words = String("")
        try:
            _ = pb_call_kw(h, String("get_level"), none, 0, 0, bogus)
        except error:
            words = String(error)
        require(has_words(words, "Invalid order"), "order 'bogus' refused: '" + words + "'")
        var deep = Kw()
        deep.put_int(String("level"), 3)
        words = String("")
        try:
            _ = pb_call_kw(h, String("get_level"), none, 0, 0, deep)
        except error:
            words = String(error)
        require(words == "ValueError: The level must be between 1 and maxlevel=2, got 3", "level 3: '" + words + "'")
        var missing = Kw()
        missing.put_text(String("path"), String("aaa"))
        words = String("")
        try:
            _ = pb_call_kw(h, String("__getitem__"), none, 0, 0, missing)
        except error:
            words = String(error)
        require(words == "IndexError: Path 'aaa' is not a node of this tree (maxlevel 2)", "path 'aaa': '" + words
                + "'")
        var rec = pb_field(pb_call_kw(h, String("reconstruct"), none, 0, 0, Kw()), String("data"))
        require(len(rec) == 32, "reconstruct() answers 32 samples, got " + String(len(rec)))
        for i in range(32):  # small-loop(the 32 samples)
            require(abs(rec[i] - Float64(data[i])) <= 1e-5, "haar reconstruct sample " + String(i))
        # update=True (the default): the reconstruction became the data, which tree[''] answers
        var after = pb_field(pb_call_kw(h, String("__getitem__"), none, 0, 0, root_kw), String("data"))
        require(len(after) == 32, "tree[''] after reconstruct holds 32 samples")
        for i in range(32):  # small-loop(the 32 samples)
            require(after[i] == rec[i], "tree[''] is the reconstruction, sample " + String(i))
        _ = len(data)
    finally:
        pb_free(h)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 4
    try:
        check_sht_defaults_and_shapes()
    except error:
        failures.note(String("sht_defaults_and_shapes"), error)
    try:
        check_sht_refusals()
    except error:
        failures.note(String("sht_refusals"), error)
    try:
        check_pelt()
    except error:
        failures.note(String("pelt"), error)
    try:
        check_wavelet_packet()
    except error:
        failures.note(String("wavelet_packet"), error)
    failures.raise_if_any(String("fn_gaps members"))

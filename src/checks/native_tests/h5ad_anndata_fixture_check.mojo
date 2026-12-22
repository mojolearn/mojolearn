# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A .h5ad FILE WRITTEN BY ANNDATA, READ INTO THE NATIVE CONTAINER (lane w630, task L7 of
docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md). The pinned fixtures tests/native/fixtures/h5ad/
anndata_small.h5ad and anndata_small_gzip.h5ad were written ONCE, offline, by the real anndata package
(tests/native/fixtures/h5ad/generate.py; producer versions in cases.json): an outside source. Each is read through
read_h5ad's body (formats/h5ad_read.mojo h5ad_read, then formats/single_cell_data.mojo scd_from_h5ad: what
formats/h5ad_entry.mojo runs) and every element is compared with the values generate.py's AnnData holds, worked by
hand (cases.json lists them): X and layers['counts'] CSR, the obs / var frames (text index, a categorical with its
codes and categories, int64 and bool columns, a text column), obsm / varm / obsp / varp, uns's nested dicts, a string,
a scalar and a string array, raw's X and var; n_obs 4, n_vars 3; the planner's description. A fixture that is absent
fails the check (red, never skipped: the orchestrator generates it once, generate.py's docstring). Light: 4 cells x 3
genes. The fault arm formats/sabotage/scd_borrowed_offset.patch does not reach this check (every part here is owned);
hdf5_gheap_offset.patch (core/sabotage) breaks its text elements."""
from std.testing import TestSuite
from std.os.path import isfile
from checks.native_tests.testsuite_cases import require as _require
from checks.native_tests.testsuite_base import read_fixture_bytes
from core.native_json_value import JsonDoc, json_parse, json_member, json_string
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FN_I64, FN_TEXT
from core.member_dtypes import MEMBER_BOOL, MEMBER_I8, MEMBER_I16
from formats.h5ad_read import h5ad_read
from formats.single_cell_data import (
    ScdState, ScdBuf, scd_from_h5ad, scd_kind_word, scd_keys, scd_describe, SCD_SLOT_X, SCD_SLOT_OBS,
    SCD_SLOT_VAR, SCD_SLOT_OBSM, SCD_SLOT_VARM, SCD_SLOT_OBSP, SCD_SLOT_VARP, SCD_SLOT_LAYERS, SCD_SLOT_UNS,
    SCD_SLOT_RAW_X, SCD_SLOT_RAW_VAR,
)

comptime H5AD_FIXTURES = "tests/native/fixtures/h5ad/"


def _read(name: String) raises -> ScdState:
    var path = String(H5AD_FIXTURES) + name
    _require(isfile(path), path + " is absent: run tests/native/fixtures/h5ad/generate.py once (it needs anndata)")
    return scd_from_h5ad(h5ad_read(path, List[String](), True))


def _at(s: ScdState, slot: Int, key: String, kind: String) raises -> Int:
    """Element (slot, key)'s position by one scan (a borrow of the container only, so it may index its own list in the
    same expression; the light fixture holds a few dozen elements)."""
    var at = -1
    for i in range(len(s.elements)):  # small-loop(the fixture's elements)
        if s.elements[i].live and s.elements[i].slot == slot and s.elements[i].key == key:
            at = i
    _require(at >= 0, "no element " + key + " in slot " + String(slot))
    _require(scd_kind_word(s.elements[at].kind) == kind, key + " is " + scd_kind_word(s.elements[at].kind) + ", not "
        + kind)
    return at


def _f64(b: ScdBuf, i: Int) -> Float64:
    var at = Int(b.field.data.unsafe_ptr())
    if b.field.dtype == FN_F32:
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[i])
    if b.field.dtype == FN_F64:
        return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[i]
    if b.field.dtype == FN_I64:
        return Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[i])
    # lane w675: the file's own widths (formats/h5ad_read.mojo THE WIDTHS): scipy's int32 indices and indptr, pandas'
    # int8 codes
    if b.field.dtype == FN_I32:
        return Float64(Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[i]))
    if b.field.dtype == MEMBER_I8:
        return Float64(Int(MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=at)[i]))
    if b.field.dtype == MEMBER_I16:
        return Float64(Int(MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=at)[i]))
    return Float64(Int(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at)[i]))


def _values(b: ScdBuf, want: List[Float64], what: String) raises:
    _require(b.present and b.field.count() == len(want), what + ": " + String(b.field.count()) + " values, not "
        + String(len(want)))
    for i in range(len(want)):  # small-loop(a light fixture's values)
        _require(_f64(b, i) == want[i], what + "[" + String(i) + "] = " + String(_f64(b, i)) + ", not "
            + String(want[i]))


def _texts(b: ScdBuf, want: List[String], what: String) raises:
    _require(b.present and b.field.dtype == FN_TEXT and b.field.rows == len(want), what + ": not " + String(len(want))
        + " texts")
    var joined = List[UInt8]()
    for i in range(len(want)):  # small-loop(a light fixture's texts)
        var v = want[i].as_bytes()
        for k in range(len(v)):  # small-loop(one text's bytes)
            joined.append(v[k])
        joined.append(UInt8(0))
    _require(len(b.field.data) == len(joined), what + ": its bytes differ in length")
    for k in range(len(joined)):  # small-loop(the texts' bytes)
        _require(b.field.data[k] == joined[k], what + ": byte " + String(k) + " differs")


def _stored_dtypes(mut doc: JsonDoc) raises -> Int:
    """cases.json's `stored_dtypes` object (lane w675a): the numpy dtype each index, pointer and codes dataset has in
    the file, recorded by generate.py from the file it wrote (its source note: anndata's write_cs, scipy, pandas)."""
    var path = String(H5AD_FIXTURES) + "cases.json"
    _require(isfile(path), path + " is absent")
    var root = json_parse(doc, read_fixture_bytes(path))
    var stored = json_member(doc, root, String("stored_dtypes"))
    _require(stored >= 0, path + " records no stored_dtypes")
    return stored


def _stored(doc: JsonDoc, stored: Int, name: String) raises -> String:
    var word = json_string(doc, json_member(doc, stored, name))
    _require(word.byte_length() > 0, "cases.json's stored_dtypes names no " + name)
    return word^


def _served_index(word: String) raises -> Int:
    """The dtype word read_h5ad serves for a sparse index or pointer stored as numpy dtype `word` (formats/h5ad_read.mojo
    THE WIDTHS, written out here by hand: int32 / int64 as stored; the narrower integers int32; uint32 / uint64
    int64)."""
    if word == "int32" or word == "int8" or word == "uint8" or word == "int16" or word == "uint16":
        return FN_I32
    if word == "int64" or word == "uint32" or word == "uint64":
        return FN_I64
    raise Error("cases.json: an index stored as " + word + " has no served width")


def _served_codes(word: String) raises -> Int:
    """The dtype word read_h5ad serves for categorical codes stored as numpy dtype `word` (THE WIDTHS, by hand: the
    signed widths as stored; uint8 int16, uint16 int32, uint32 / uint64 int64)."""
    if word == "int8":
        return MEMBER_I8
    if word == "int16" or word == "uint8":
        return MEMBER_I16
    if word == "int32" or word == "uint16":
        return FN_I32
    if word == "int64" or word == "uint32" or word == "uint64":
        return FN_I64
    raise Error("cases.json: codes stored as " + word + " have no served width")


def _csr(s: ScdState, slot: Int, key: String, data: List[Float64], indices: List[Float64],
         indptr: List[Float64], rows: Int, cols: Int, doc: JsonDoc, stored: Int, path: String) raises:
    var at = _at(s, slot, key, "csr_matrix")
    _values(s.elements[at].data, data, key + ".data")
    _values(s.elements[at].indices, indices, key + ".indices")
    _values(s.elements[at].indptr, indptr, key + ".indptr")
    _require(s.elements[at].shape[0] == rows and s.elements[at].shape[1] == cols, key + "'s shape")
    # lane w675 / w675a: the file's own width kept (anndata's write_cs stores the arrays' own dtypes and read_sparse
    # returns them), as cases.json records the stored dtype
    var want_indices = _served_index(_stored(doc, stored, path + ".indices"))
    var want_indptr = _served_index(_stored(doc, stored, path + ".indptr"))
    _require(s.elements[at].indices.field.dtype == want_indices, key + ".indices: dtype " + String(
        s.elements[at].indices.field.dtype) + ", not " + String(want_indices) + " (stored " + _stored(doc, stored,
        path + ".indices") + ")")
    _require(s.elements[at].indptr.field.dtype == want_indptr, key + ".indptr: dtype " + String(
        s.elements[at].indptr.field.dtype) + ", not " + String(want_indptr) + " (stored " + _stored(doc, stored,
        path + ".indptr") + ")")


def _check(name: String) raises:
    var s = _read(name)
    var doc = JsonDoc()
    var stored = _stored_dtypes(doc)
    _require(s.n_obs == 4 and s.n_vars == 3, name + ": n_obs 4 and n_vars 3")
    var xd: List[Float64] = [1, 2, 3, 4, 5, 6]
    var xi: List[Float64] = [0, 2, 2, 0, 1, 1]
    var xp: List[Float64] = [0, 2, 3, 5, 6]
    _csr(s, SCD_SLOT_X, String(""), xd, xi, xp, 4, 3, doc, stored, String("X"))
    _csr(s, SCD_SLOT_LAYERS, String("counts"), xd, xi, xp, 4, 3, doc, stored, String("layers/counts"))
    var oi: List[String] = [String("c0"), String("c1"), String("c2"), String("c3")]
    _texts(s.elements[_at(s, SCD_SLOT_OBS, String(""), "string-array")].data, oi, "obs's index")
    var ct = _at(s, SCD_SLOT_OBS, String("cell_type"), "categorical")
    var codes: List[Float64] = [0, 2, 0, 1]
    _values(s.elements[ct].data, codes, "cell_type's codes")
    var codes_word = _stored(doc, stored, String("obs/cell_type.codes"))
    var want_codes = _served_codes(codes_word)
    _require(s.elements[ct].data.field.dtype == want_codes, "cell_type's codes: dtype " + String(
        s.elements[ct].data.field.dtype) + ", not " + String(want_codes) + " (stored " + codes_word + ")")
    var cats: List[String] = [String("B"), String("NK"), String("T")]
    _texts(s.elements[ct].categories, cats, "cell_type's categories")
    _require(not s.elements[ct].ordered, "cell_type unordered")
    var nc: List[Float64] = [3, 3, 9, 6]
    _values(s.elements[_at(s, SCD_SLOT_OBS, String("n_counts"), "array")].data, nc, "n_counts")
    var dbl = _at(s, SCD_SLOT_OBS, String("is_doublet"), "array")
    _require(s.elements[dbl].data.field.dtype == MEMBER_BOOL, "is_doublet kept bool (MEMBER_BOOL)")
    var dv: List[Float64] = [0, 1, 0, 0]
    _values(s.elements[dbl].data, dv, "is_doublet")
    var ok = scd_keys(s, SCD_SLOT_OBS)
    _require(len(ok) == 4 and ok[1] == "cell_type" and ok[2] == "n_counts" and ok[3] == "is_doublet",
             "obs's columns in the file's column order")
    var vi: List[String] = [String("g0"), String("g1"), String("g2")]
    _texts(s.elements[_at(s, SCD_SLOT_VAR, String(""), "string-array")].data, vi, "var's index")
    var gi: List[String] = [String("ENSG1"), String("ENSG2"), String("ENSG3")]
    _texts(s.elements[_at(s, SCD_SLOT_VAR, String("gene_ids"), "string-array")].data, gi, "gene_ids")
    var hv: List[Float64] = [1, 0, 1]
    _values(s.elements[_at(s, SCD_SLOT_VAR, String("highly_variable"), "array")].data, hv, "highly_variable")
    var pca = _at(s, SCD_SLOT_OBSM, String("X_pca"), "array")
    var pv: List[Float64] = [0.5, -1.0, 1.5, 2.0, -0.5, 0.0, 2.5, 1.0]
    _values(s.elements[pca].data, pv, "X_pca")
    _require(s.elements[pca].data.field.dtype == FN_F32 and s.elements[pca].shape[1] == 2, "X_pca float32 (4, 2)")
    var pcs: List[Float64] = [1, 0, 0, 1, 1, 1]
    _values(s.elements[_at(s, SCD_SLOT_VARM, String("PCs"), "array")].data, pcs, "PCs")
    var cd: List[Float64] = [1, 1, 1, 1]
    var ci: List[Float64] = [1, 0, 3, 2]
    var cp: List[Float64] = [0, 1, 2, 3, 4]
    _csr(s, SCD_SLOT_OBSP, String("connectivities"), cd, ci, cp, 4, 4, doc, stored, String("obsp/connectivities"))
    var eye: List[Float64] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    _values(s.elements[_at(s, SCD_SLOT_VARP, String("corr"), "array")].data, eye, "corr")
    var colors: List[String] = [String("#1f77b4"), String("#ff7f0e"), String("#2ca02c")]
    _texts(s.elements[_at(s, SCD_SLOT_UNS, String("cell_type_colors"), "string-array")].data, colors,
           "cell_type_colors")
    _ = _at(s, SCD_SLOT_UNS, String("neighbors"), "dict")
    _ = _at(s, SCD_SLOT_UNS, String("neighbors/params"), "dict")
    var key: List[String] = [String("connectivities")]
    _texts(s.elements[_at(s, SCD_SLOT_UNS, String("neighbors/connectivities_key"), "string")].data, key,
           "connectivities_key")
    var method: List[String] = [String("umap")]
    _texts(s.elements[_at(s, SCD_SLOT_UNS, String("neighbors/params/method"), "string")].data, method, "method")
    var nn: List[Float64] = [15]
    _values(s.elements[_at(s, SCD_SLOT_UNS, String("neighbors/params/n_neighbors"), "numeric-scalar")].data, nn,
            "n_neighbors")
    _ = _at(s, SCD_SLOT_RAW_X, String(""), "csr_matrix")
    _texts(s.elements[_at(s, SCD_SLOT_RAW_VAR, String(""), "string-array")].data, vi, "raw.var's index")
    var d = scd_describe(s, String("anndata"), List[String]())
    var text = String(StringSlice(unsafe_from_utf8=Span(d)))
    var wants: List[String] = [
        String("\"X_pca\""), String("\"connectivities\": true"), String("\"cell_type\": true"),
        String("\"n_counts\": false"), String("\"is_doublet\": false"), String("\"gene_ids\""), String("\"counts\""),
        String("\"cell_type_colors\": true"), String("\"connectivities_key\": \"connectivities\""),
        String("\"n_neighbors\": 15"), String("\"method\": \"umap\"")]
    for w in range(len(wants)):  # small-loop(the description's expected pieces)
        _require(text.find(wants[w]) >= 0, name + ": the description holds no " + wants[w])


def test_anndata_written_fixture() raises:
    """anndata_small.h5ad: contiguous datasets, as anndata writes them uncompressed."""
    _check(String("anndata_small.h5ad"))


def test_anndata_written_fixture_gzip() raises:
    """anndata_small_gzip.h5ad: the same elements chunked and deflated (the reader's chunked path)."""
    _check(String("anndata_small_gzip.h5ad"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

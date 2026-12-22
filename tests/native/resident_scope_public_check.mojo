# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""resident_open, resident_stats AND resident_close CALLED BY THEIR PUBLIC NAMES (2026-12-16), through
mojolearn_function_call, as a user calls them: before, resident_open / resident_close had refusal cases only
(the replay cannot hold a scope open across its later cases) and the scope was reached from inside the core only.

  - resident_open() answers a JSON integer handle; a second open on the thread nests: the same handle; resident_stats()
    (scope -1: the thread's open scope) and resident_stats(handle) answer a JSON object (one [uploads, hits] pair per
    cache; on the CPU library none is kept, so no upload is counted)
  - a Ridge fitted inside the scope has the fitted digest of the same fit outside it (the documented "same bits with
    and without the scope")
  - two closes end the two levels (each answers true); then resident_stats() is null and a third close is refused
  - min_words=-1 is refused naming min_words; min_words=0 opens (every input kept)

What min_words changes (which inputs are uploaded once, the uploads and hits counted) shows on a GPU library only and
is left for the release's GPU gate (the identity.resident-scope verify tests hold the same-bits part on every column);
on this CPU library the scope keeps nothing, so resident_stats is the empty object. Light: six rows; serial (a scope
is per thread).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw
from native.parity_a_public import has
from native.model_file_kit import ridge_fitted, model_digest
from mojo_api.functions import function_id, function_call, FunctionArray


def _json(path: String, kw: Kw) raises -> String:
    var no_arrays = List[FunctionArray]()  # (function_call borrows its arrays `mut`: a named list)
    var out = function_call(function_id(path), kw.keys, kw.values, List[String](), no_arrays)
    var k = out.index(String("value"))
    require(k >= 0 and out.present[k], path + " answered no value")
    if len(out.texts[k]) > 0:
        return out.texts[k][0].copy()
    var bytes = List[UInt8](capacity=len(out.values[k]))
    for i in range(len(out.values[k])):  # small-loop(a short JSON text)
        var b = Int(out.values[k][i])
        if b == 0:
            break
        bytes.append(UInt8(b))
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _refusal(path: String, kw: Kw) -> String:
    try:
        _ = _json(path, kw)
    except error:
        return String(error)
    return String("")


def _scope_kw(key: String, value: Int) -> Kw:
    var kw = Kw()
    kw.put_int(key, value)
    return kw^


def _fit_digest() raises -> String:
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    var y: List[Float32] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    return model_digest(ridge_fitted(x, y))


def test_resident_scope_by_name() raises:
    var outside = _fit_digest()
    var opened = _json(String("resident_open"), _scope_kw(String("min_words"), 0))
    var handle = Int(atol(opened))
    var open = True
    try:
        var nested = _json(String("resident_open"), Kw())
        require(Int(atol(nested)) == handle, "a second open on the thread did not nest in the first: " + nested)
        require(_fit_digest() == outside, "a fit inside the scope differs from the same fit outside it")
        var stats = _json(String("resident_stats"), Kw())
        require(stats.startswith("{"), "resident_stats() of an open scope is not an object: " + stats)
        var named = _json(String("resident_stats"), _scope_kw(String("scope"), handle))
        require(named == stats, "resident_stats(handle) is not resident_stats() of the thread's scope")
        require(stats == "{}", "the CPU library's scope kept something: " + stats)
        require(_json(String("resident_close"), _scope_kw(String("scope"), handle)) == "true", "the inner close")
        require(_json(String("resident_close"), _scope_kw(String("scope"), handle)) == "true", "the outer close")
        open = False
        require(_json(String("resident_stats"), Kw()) == "null", "resident_stats() after the last close is not null")
        require(_refusal(String("resident_close"), _scope_kw(String("scope"), handle)).byte_length() > 0,
                "a third close of a closed scope was accepted")
    finally:
        if open:
            try:
                _ = _json(String("resident_close"), _scope_kw(String("scope"), handle))
                _ = _json(String("resident_close"), _scope_kw(String("scope"), handle))
            except:
                pass
    require(has(_refusal(String("resident_open"), _scope_kw(String("min_words"), -1)), "min_words"),
            "min_words=-1 was not refused naming min_words")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

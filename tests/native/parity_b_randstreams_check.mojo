# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_randstreams_suite.mojo and its wrapper
# parity_b_randstreams_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""RANDOM STREAMS, SOBOL AND HALTON AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): the old test_randstreams_api.py
rows with no successor check (ids 430-439 of checks-b-work/missing.tsv), driven by name: RandomStream / Sobol / Halton
(core/schema/randstream.json), each draw a method with no input array and its keywords. The draws themselves are
checked exactly by randstreams/checks/randstreams_suite.mojo; these are the boundary's shapes, ranges, state and
refusals:

  check_shapes_and_types      [436] uniform(size=7) 7 values; normal(size=(4, 3)) 12; integers(0, 10, size=(2, 5)) 10;
                              random() one value; integers(3) one value; exponential(size=0) none
  check_same_seed_and_advance [435] two RandomStream(42, 3): the same normal(100); a second call differs; stream 4
                              differs
  check_state_round_trip      [439] RandomStream(2^53 - 1, 9) after one call: state_dict {seed, stream 9, counter 1};
                              another stream's load_state_dict of it then draws the same gamma(0.5, 20) (the old seed
                              2^64 - 1 is not exact in the C dict's double: the exact form is the integers value)
  check_load_partial_state    [432] load_state_dict({seed: 1}) refused
  check_ranges                [433] uniform(5, 2) in [2, 5] (high < low accepted); integers(1, 6, endpoint) reaches 6;
                              exponential(2) >= 0; gamma(0) all 0
  check_refusals              [434] seeds -1, 1.5, True; stream 2^32; device 'tpu'; normal scale -1; exponential -1;
                              gamma -0.5; uniform high inf; size -1; integers(0, 2^32 + 1); integers dtype float32;
                              Sobol d 21202 and 0, bits 65, optimization 'random'; Halton d 0, optimization 'loyd'
                              (seed 2^64 has no Int form; permutation of an array: member case
                              w680_permutation_array_is_the_int_form_applied. Lane w680, T11: Sobol / Halton's seed
                              keyword is `rng`, SciPy's, below; SciPy's legacy `seed` is the member cases' w680_*)
  check_sobol_positions       [437] Sobol(4, rng 11): 16 points, num_generated 16; reset -> 0; fast_forward(5) then
                              11 points == points 5..15; random_base2(3) 8 x 4; a further random_base2(2) refused
                              "balance properties"
  check_sobol_scramble_seed   [438] Sobol(2, rng 1) twice the same 8 points, rng 2 others; each dimension holds one
                              point per eighth
  check_halton_fast_forward   [431] Halton(3, rng 5).fast_forward(2) then 3 points == points 2..4 of a fresh one
  check_device_cpu            [430] RandomStream(3, device='cpu').normal(64): 64 finite values

Light: at most 5000 draws; serial.
"""
from std.math import isfinite, floor, inf
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new_refusal, pb_free, pb_call_kw, pb_attr, pb_param, pb_field, f64s, fl, same_values,
    has_words, shown, count_of,
)
from native.parity_b_common import ResultArray


def _rs(seed: Int, stream: Int) raises -> Int:
    var kw = Kw()
    kw.put_int(String("seed"), seed)
    kw.put_int(String("stream"), stream)
    return pb_new(String("RandomStream"), kw)


def _draw(h: Int, method: String, kw: Kw) raises -> List[Float64]:
    return f64s(pb_call_kw(h, method, List[Float32](), 0, 0, kw)[0])


def _size(n: Int) -> Kw:
    var kw = Kw()
    kw.put_int(String("size"), n)
    return kw^


def check_shapes_and_types() raises:
    var h = _rs(1, 0)
    try:
        require(len(_draw(h, String("uniform"), _size(7))) == 7, "uniform(size=7)")
        var shape = Kw()
        shape.put_numbers(String("size"), fl(4.0, 3.0))
        require(len(_draw(h, String("normal"), shape)) == 12, "normal(size=(4, 3))")
        var ints = Kw()
        ints.put_int(String("low"), 0)
        ints.put_int(String("high"), 10)
        ints.put_numbers(String("size"), fl(2.0, 5.0))
        require(len(_draw(h, String("integers"), ints)) == 10, "integers(0, 10, size=(2, 5))")
        require(len(_draw(h, String("random"), Kw())) == 1, "random() is not one value")
        var three = Kw()
        three.put_int(String("low"), 3)
        require(len(_draw(h, String("integers"), three)) == 1, "integers(3) is not one value")
        var empty = pb_call_kw(h, String("exponential"), List[Float32](), 0, 0, _size(0))
        require(count_of(empty[0]) == 0, "exponential(size=0) is not empty")
    finally:
        pb_free(h)


def check_same_seed_and_advance() raises:
    var a = _rs(42, 3)
    var b = _rs(42, 3)
    var c = _rs(42, 4)
    try:
        var x1 = _draw(a, String("normal"), _size(100))
        require(same_values(x1, _draw(b, String("normal"), _size(100))), "one seed and stream gave two draws")
        require(not same_values(x1, _draw(a, String("normal"), _size(100))), "a second call repeated the first")
        require(not same_values(x1, _draw(c, String("normal"), _size(100))), "stream 4 repeated stream 3")
    finally:
        pb_free(a)
        pb_free(b)
        pb_free(c)


def check_state_round_trip() raises:
    var seed = 9007199254740991  # 2^53 - 1: exact in the C dict's double
    var h = _rs(seed, 9)
    var other = _rs(0, 0)
    try:
        _ = _draw(h, String("uniform"), _size(3))
        var state = pb_call_kw(h, String("state_dict"), List[Float32](), 0, 0, Kw())
        var s = pb_field(state, String("seed"))[0]
        var st = pb_field(state, String("stream"))[0]
        var ct = pb_field(state, String("counter"))[0]
        require(s == Float64(seed) and st == 9.0 and ct == 1.0, "state_dict " + shown(fl(s, st, ct)))
        var load = Kw()
        var names: List[String] = ["seed", "stream", "counter"]
        load.put_dict(String("state"), names, fl(s, st, ct))
        _ = pb_call_kw(other, String("load_state_dict"), List[Float32](), 0, 0, load)
        var g = Kw()
        g.put_float(String("shape"), 0.5)
        g.put_int(String("size"), 20)
        require(same_values(_draw(other, String("gamma"), g), _draw(h, String("gamma"), g)),
                "the loaded state draws other values")
    finally:
        pb_free(h)
        pb_free(other)


def check_load_partial_state() raises:
    var h = _rs(0, 0)
    try:
        var load = Kw()
        var names: List[String] = ["seed"]
        load.put_dict(String("state"), names, fl(1.0))
        var said = String("")
        try:
            _ = pb_call_kw(h, String("load_state_dict"), List[Float32](), 0, 0, load)
        except error:
            said = String(error)
        require(said.byte_length() > 0, "a partial state loaded")
    finally:
        pb_free(h)


def check_ranges() raises:
    var h = _rs(7, 0)
    try:
        var flipped = Kw()
        flipped.put_float(String("low"), 5.0)
        flipped.put_float(String("high"), 2.0)
        flipped.put_int(String("size"), 500)
        var u = _draw(h, String("uniform"), flipped)
        for i in range(500):  # small-loop(500 draws)
            require(u[i] >= 2.0 and u[i] <= 5.0, "uniform(5, 2) drew " + String(u[i]))
        var e = Kw()
        e.put_int(String("low"), 1)
        e.put_int(String("high"), 6)
        e.put_int(String("size"), 5000)
        e.put_bool(String("endpoint"), True)
        var k = _draw(h, String("integers"), e)
        var top = 0.0
        for i in range(5000):  # small-loop(5000 draws)
            require(k[i] >= 1.0 and k[i] <= 6.0, "integers(1, 6, endpoint) drew " + String(k[i]))
            top = max(top, k[i])
        require(top == 6.0, "endpoint=True never reached 6")
        var ex = Kw()
        ex.put_float(String("scale"), 2.0)
        ex.put_int(String("size"), 1000)
        var x = _draw(h, String("exponential"), ex)
        for i in range(1000):  # small-loop(1000 draws)
            require(x[i] >= 0.0, "exponential drew " + String(x[i]))
        var g = Kw()
        g.put_float(String("shape"), 0.0)
        g.put_int(String("size"), 10)
        require(same_values(_draw(h, String("gamma"), g), List[Float64](length=10, fill=0.0)), "gamma(0) is not 0")
    finally:
        pb_free(h)


def _call_refusal(h: Int, method: String, kw: Kw) raises -> String:
    try:
        _ = pb_call_kw(h, method, List[Float32](), 0, 0, kw)
    except error:
        return String(error)
    return String("")


def check_refusals() raises:
    var failures = Failures()
    failures.ran = 19
    for which in range(19):  # small-loop(nineteen refusals)
        var said = String("")
        var what = String("")
        try:
            if which < 5:
                var kw = Kw()
                if which == 0:
                    kw.put_int(String("seed"), -1)
                    what = "seed -1"
                elif which == 1:
                    kw.put_float(String("seed"), 1.5)
                    what = "seed 1.5"
                elif which == 2:
                    kw.put_bool(String("seed"), True)
                    what = "seed True"
                elif which == 3:
                    kw.put_int(String("seed"), 0)
                    kw.put_int(String("stream"), 4294967296)
                    what = "stream 2^32"
                else:
                    kw.put_int(String("seed"), 0)
                    kw.put_text(String("device"), String("tpu"))
                    what = "device 'tpu'"
                said = pb_new_refusal(String("RandomStream"), kw)
            elif which < 13:
                var h = _rs(0, 0)
                try:
                    var kw = Kw()
                    var method = String("normal")
                    if which == 5:
                        kw.put_float(String("loc"), 0.0)
                        kw.put_float(String("scale"), -1.0)
                        kw.put_int(String("size"), 3)
                        what = "normal scale -1"
                    elif which == 6:
                        method = "exponential"
                        kw.put_float(String("scale"), -1.0)
                        kw.put_int(String("size"), 3)
                        what = "exponential -1"
                    elif which == 7:
                        method = "gamma"
                        kw.put_float(String("shape"), -0.5)
                        kw.put_int(String("size"), 3)
                        what = "gamma -0.5"
                    elif which == 8:
                        method = "uniform"
                        kw.put_float(String("low"), 0.0)
                        kw.put_float(String("high"), inf[DType.float64]())
                        kw.put_int(String("size"), 3)
                        what = "uniform inf"
                    elif which == 9:
                        kw.put_int(String("size"), -1)
                        what = "size -1"
                    elif which == 10:
                        method = "integers"
                        kw.put_int(String("low"), 0)
                        kw.put_int(String("high"), 4294967297)
                        what = "integers(0, 2^32 + 1)"
                    elif which == 11:
                        method = "integers"
                        kw.put_int(String("low"), 0)
                        kw.put_int(String("high"), 10)
                        kw.put_text(String("dtype"), String("float32"))
                        what = "integers dtype float32"
                    else:
                        method = "integers"
                        kw.put_int(String("low"), 5)
                        kw.put_int(String("high"), 5)
                        what = "integers(5, 5)"
                    said = _call_refusal(h, method, kw)
                finally:
                    pb_free(h)
            else:
                var kw = Kw()
                var name = String("Sobol") if which < 17 else String("Halton")
                if which == 13:
                    kw.put_int(String("d"), 21202)
                    what = "Sobol(21202)"
                elif which == 14:
                    kw.put_int(String("d"), 0)
                    what = "Sobol(0)"
                elif which == 15:
                    # (lane w788: bits 1 .. 64 are served, None 30 as SciPy)
                    kw.put_int(String("d"), 2)
                    kw.put_int(String("bits"), 65)
                    what = "Sobol bits 65"
                elif which == 16:
                    kw.put_int(String("d"), 2)
                    kw.put_text(String("optimization"), String("random"))  # ('random-cd' is served: audit w769)
                    what = "Sobol optimization"
                elif which == 17:
                    kw.put_int(String("d"), 0)
                    what = "Halton(0)"
                else:
                    kw.put_int(String("d"), 2)
                    kw.put_text(String("optimization"), String("loyd"))
                    what = "Halton optimization"
                said = pb_new_refusal(name, kw)
            require(said.byte_length() > 0, "answered")
        except error:
            failures.note(what, error)
    failures.raise_if_any(String("random stream refusals"))


def _points(h: Int, method: String, key: String, n: Int) raises -> List[Float64]:
    var kw = Kw()
    kw.put_int(key, n)
    return _draw(h, method, kw)


def check_sobol_positions() raises:
    var kw = Kw()
    kw.put_int(String("d"), 4)
    kw.put_int(String("rng"), 11)
    var s = pb_new(String("Sobol"), kw)
    try:
        var whole = _points(s, String("random"), String("n"), 16)
        require(len(whole) == 64, "16 points of 4 hold " + String(len(whole)))
        require(pb_attr(s, String("num_generated"))[0] == 16.0, "num_generated is not 16")
        require(pb_param(s, String("d")).number == 4.0, "d is not 4")
        _ = pb_call_kw(s, String("reset"), List[Float32](), 0, 0, Kw())
        require(pb_attr(s, String("num_generated"))[0] == 0.0, "reset did not return to 0")
        _ = _points(s, String("fast_forward"), String("n"), 5)
        var rest = _points(s, String("random"), String("n"), 11)
        var want = List[Float64](capacity=44)
        for i in range(20, 64):  # small-loop(points 5..15)
            want.append(whole[i])
        require(same_values(rest, want), "fast_forward(5) then 11 points is not points 5..15")
        _ = pb_call_kw(s, String("reset"), List[Float32](), 0, 0, Kw())
        require(len(_points(s, String("random_base2"), String("m"), 3)) == 32, "random_base2(3) is not 8 x 4")
        var said = String("")
        try:
            _ = _points(s, String("random_base2"), String("m"), 2)
        except error:
            said = String(error)
        require(has_words(said, "balance properties"), "8 + 4 points: '" + said + "'")
    finally:
        pb_free(s)


def _sobol(seed: Int) raises -> List[Float64]:
    var kw = Kw()
    kw.put_int(String("d"), 2)
    kw.put_int(String("rng"), seed)
    var s = pb_new(String("Sobol"), kw)
    var got = List[Float64]()
    try:
        got = _points(s, String("random"), String("n"), 8)
    finally:
        pb_free(s)
    return got^


def check_sobol_scramble_seed() raises:
    var a = _sobol(1)
    require(same_values(a, _sobol(1)), "seed 1 twice differs")
    require(not same_values(a, _sobol(2)), "seed 2 repeats seed 1")
    for j in range(2):  # small-loop(two dimensions)
        var seen = List[Bool](length=8, fill=False)
        for i in range(8):  # small-loop(eight points)
            var cell = Int(floor(a[i * 2 + j] * 8.0))
            require(cell >= 0 and cell < 8 and not seen[cell], "dimension " + String(j) + " has two points in an eighth")
            seen[cell] = True


def check_halton_fast_forward() raises:
    var kw = Kw()
    kw.put_int(String("d"), 3)
    kw.put_int(String("rng"), 5)
    var h = pb_new(String("Halton"), kw)
    var fresh = pb_new(String("Halton"), kw)
    try:
        _ = _points(h, String("fast_forward"), String("n"), 2)
        var three = _points(h, String("random"), String("n"), 3)
        var five = _points(fresh, String("random"), String("n"), 5)
        var want = List[Float64](capacity=9)
        for i in range(6, 15):  # small-loop(points 2..4)
            want.append(five[i])
        require(same_values(three, want), "fast_forward(2) then 3 points is not points 2..4")
    finally:
        pb_free(h)
        pb_free(fresh)


def check_device_cpu() raises:
    var kw = Kw()
    kw.put_int(String("seed"), 3)
    kw.put_text(String("device"), String("cpu"))
    var h = pb_new(String("RandomStream"), kw)
    try:
        var x = _draw(h, String("normal"), _size(64))
        require(len(x) == 64, "normal(64) holds " + String(len(x)))
        for i in range(64):  # small-loop(64 draws)
            require(isfinite(x[i]), "a non-finite draw")
    finally:
        pb_free(h)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 10
    try:
        check_shapes_and_types()
    except error:
        failures.note(String("shapes_and_types"), error)
    try:
        check_same_seed_and_advance()
    except error:
        failures.note(String("same_seed_and_advance"), error)
    try:
        check_state_round_trip()
    except error:
        failures.note(String("state_round_trip"), error)
    try:
        check_load_partial_state()
    except error:
        failures.note(String("load_partial_state"), error)
    try:
        check_ranges()
    except error:
        failures.note(String("ranges"), error)
    try:
        check_refusals()
    except error:
        failures.note(String("refusals"), error)
    try:
        check_sobol_positions()
    except error:
        failures.note(String("sobol_positions"), error)
    try:
        check_sobol_scramble_seed()
    except error:
        failures.note(String("sobol_scramble_seed"), error)
    try:
        check_halton_fast_forward()
    except error:
        failures.note(String("halton_fast_forward"), error)
    try:
        check_device_cpu()
    except error:
        failures.note(String("device_cpu"), error)
    failures.raise_if_any(String("parity_b randstreams"))


def test_shapes_and_types() raises:
    check_shapes_and_types()


def test_same_seed_and_advance() raises:
    check_same_seed_and_advance()


def test_state_round_trip() raises:
    check_state_round_trip()


def test_load_partial_state() raises:
    check_load_partial_state()


def test_ranges() raises:
    check_ranges()


def test_refusals() raises:
    check_refusals()


def test_sobol_positions() raises:
    check_sobol_positions()


def test_sobol_scramble_seed() raises:
    check_sobol_scramble_seed()


def test_halton_fast_forward() raises:
    check_halton_fast_forward()


def test_device_cpu() raises:
    check_device_cpu()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

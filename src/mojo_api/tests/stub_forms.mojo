# SPDX-License-Identifier: Apache-2.0
"""The light forms test of the Mojo adapter over the stub core library.

THE LIGHT FORMS TEST of the Mojo adapter (lane w18-stub, 2026-12-12): src/mojo_api linked against the STUB core library
(src/capi/tests/stub/mojolearn_stub.c, built by tools/ops/adapter_forms.sh into a directory of its own; linked as
src/mojo_api/LINKING.md links the real library). No estimator math, no fixture: what the adapter SENDS is checked in the
stub's record of the call (stub.echo's TEXT output), what it READS in the canned answers of the stub's functions. Needs
the Mojo toolchain (the one adapter test of the light tier that does; tools/ops/adapter_forms.sh skips it, saying so,
where `mojo` is absent):

    mojo build -j 1 -I src -o stub_forms -Xlinker -L<stub> -Xlinker -lmojolearn_core -Xlinker -rpath -Xlinker <stub> \\
        src/mojo_api/tests/stub_forms.mojo && ./stub_forms

What it cannot catch: anything the core computes or decides (that stays with the conformance cases)."""
from std.sys import exit
from mojo_api.functions import FunctionArray, FunctionOutputs, function_id, function_call
from mojo_api.member import Member, named_float, named_int, named_text, named_bool, named_none, named_numbers
from mojo_api.capi_extern import mojolearn_member_free
from mojo_api.values import SchemaValue
from mojo_api.verify_generated import verify


def record_line(record: String, head: String) -> String:
    var want = head + " "
    for l in record.split("\n"):
        var line = String(l)
        if line.startswith(want):
            return line
    return String("")


def has(line: String, part: String) -> Bool:
    return part in line


def call(path: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
         arrays: List[FunctionArray]) raises -> FunctionOutputs:
    return function_call(function_id(path), keys, values, array_keys, arrays)


def echo(keys: List[String], values: List[SchemaValue], array_keys: List[String],
         arrays: List[FunctionArray]) raises -> String:
    var out = call("stub.echo", keys, values, array_keys, arrays)
    var texts = out.text("call")
    if len(texts) == 0:
        return String("")
    return texts[0].copy()


def check(mut failures: Int, ok: Bool, name: String):
    if ok:
        print("PASS", name)
    else:
        failures += 1
        print("FAIL", name)


def main() raises:
    var failures = 0
    var no_keys = List[String]()
    var no_values = List[SchemaValue]()
    var no_arrays = List[FunctionArray]()
    # SENT: a matrix and the named values
    var akeys: List[String] = ["a"]
    var arrays = List[FunctionArray]()
    var m: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    arrays.append(FunctionArray.f64(m^, 2, 3))
    var l = record_line(echo(no_keys, no_values, akeys, arrays), "array a")
    check(failures, has(l, "dtype=F64") and has(l, "rank=2 shape=2x3") and has(l, "sum=21") and has(l, "row0=1,2,3"),
          "matrix sent")
    var keys: List[String] = ["alpha", "n", "name", "flag", "nothing"]
    var values = List[SchemaValue]()
    values.append(named_float(0.5))
    values.append(named_int(3))
    values.append(named_text("hi"))
    values.append(named_bool(True))
    values.append(named_none())
    var rec = echo(keys, values, List[String](), List[FunctionArray]())
    check(failures, has(record_line(rec, "value alpha"), "number=0.5"), "float value")
    check(failures, has(record_line(rec, "value n"), "integer=3"), "int value")
    check(failures, has(record_line(rec, "value name"), "text=hi"), "text value")
    check(failures, has(record_line(rec, "value flag"), "kind=BOOL"), "bool value")
    check(failures, has(record_line(rec, "value nothing"), "kind=NONE"), "none value")
    # READ: the dtypes (every one as float64, the adapter's form), scalar / dst / absent / rank 3, text
    var d = call("stub.dtypes", no_keys, no_values, List[String](), no_arrays)
    var f32 = d.get("f32")
    check(failures, len(f32) == 2 and f32[0] == 1.5 and f32[1] == -2.0, "f32 read")
    var u8 = d.get("u8")
    check(failures, len(u8) == 2 and u8[1] == 255.0, "u8 read")
    var text = d.text("text")
    check(failures, len(text) == 3 and text[0] == "a" and text[1] == "bc" and text[2] == "", "text read")
    var r = call("stub.ranks", no_keys, no_values, List[String](), no_arrays)
    check(failures, r.get("r0")[0] == 1.5, "scalar read")
    var r2 = r.get("r2")
    check(failures, len(r2) == 6 and r2[3] == 4.0, "dst read")
    check(failures, len(r.get("r3")) == 8, "rank 3 read")
    check(failures, not r.present[r.index("absent")], "absent read")
    # READ: warnings and an error's class word
    var w = call("stub.warn", no_keys, no_values, List[String](), no_arrays)
    check(failures, len(w.notices) == 2 and w.notices[0] == "stub warning one" and w.notice_categories[1] == 2,
          "warnings read")
    var rkeys: List[String] = ["kind"]
    var rvalues = List[SchemaValue]()
    rvalues.append(named_text("TypeError"))
    var refused = String("")
    try:
        _ = call("stub.refuse", rkeys, rvalues, List[String](), no_arrays)
    except e:
        refused = String(e)
    check(failures, has(refused, "TypeError: stub refusal of kind TypeError"), "refusal read")
    # KEYWORDS: an empty array against an absent one, 2 against 2.0, NaN and -0.0 bits, an empty list against None
    var ekeys: List[String] = ["a"]
    var earrays = List[FunctionArray]()
    var empty = List[Float64]()
    earrays.append(FunctionArray.f64(empty^, 0, 0))
    var er = echo(no_keys, no_values, ekeys, earrays)
    check(failures, has(record_line(er, "array a"), "shape=0") and not has(er, "array b"), "empty against absent")
    var kkeys: List[String] = ["i", "f", "nan", "zero", "items", "nothing"]
    var kvalues = List[SchemaValue]()
    kvalues.append(named_int(2))
    kvalues.append(named_float(2.0))
    kvalues.append(named_float(Float64(0.0) / Float64(0.0)))
    kvalues.append(named_float(-0.0))
    kvalues.append(named_numbers(List[Float64]()))
    kvalues.append(named_none())
    var kr = echo(kkeys, kvalues, List[String](), List[FunctionArray]())
    check(failures, has(record_line(kr, "value i"), "kind=INT") and has(record_line(kr, "value i"), "integer=2"),
          "2 as an int")
    check(failures, has(record_line(kr, "value f"), "kind=FLOAT") and has(record_line(kr, "value f"), "number=2 "),
          "2.0 as a float")
    check(failures, has(record_line(kr, "value nan"), "bits=7ff8") or has(record_line(kr, "value nan"), "bits=fff8"),
          "NaN keeps its bits")
    check(failures, has(record_line(kr, "value zero"), "bits=8000000000000000"), "-0.0 keeps its bits")
    check(failures, not has(record_line(kr, "value items"), "kind=NONE") and
          has(record_line(kr, "value nothing"), "kind=NONE"), "an empty list against None")
    # HANDLES: a function's new state above 2^53 is read as the exact int64 word of its RESULT field, freed once
    var counts0 = call("stub.counts", no_keys, no_values, List[String](), no_arrays)
    var live0 = counts0.get("live")[0]
    var doubles0 = counts0.get("double_frees")[0]
    var big = call("stub.big_state", no_keys, no_values, List[String](), no_arrays)
    var words = big.exact[big.index("model")].copy()
    var exact_ok = len(words) == 1 and words[0] > (Int64(1) << 53)
    check(failures, exact_ok, "a handle above 2^53 read exactly")
    if len(words) == 1:
        _ = mojolearn_member_free(0, Int(words[0]))
    var counts1 = call("stub.counts", no_keys, no_values, List[String](), no_arrays)
    check(failures, counts1.get("live")[0] == live0 and counts1.get("double_frees")[0] == doubles0,
          "the state freed exactly once by its exact word")
    # an unknown handle (one this library never made) is refused in words by the first call that sends it
    var unknown_refused = False
    try:
        var stranger = Member(family=0, minted=12345)
        _ = stranger.get_param("n_clusters")
    except e:
        unknown_refused = True
    check(failures, unknown_refused, "an unknown handle refused")
    # THE VERIFY'S FORMS: the verify entry sends every lane and the tamper flag as given and reads every row (the
    # stub's canned two-lane report, its second lane DIFFERS under the tamper flag)
    for t in range(2):
        var tamper = t == 1
        var rows = verify(tamper)
        var last = call("stub.last", no_keys, no_values, List[String](), no_arrays).text("call")
        var rec = String("")
        if len(last) > 0:
            rec = last[0].copy()
        var want = String("differs") if tamper else String("matched")
        check(failures, rec.startswith("verify_run lane=-1 flags=" + String(t)) and len(rows) == 2 and
              rows[0].lane == "StubEstimator" and rows[1].outcome == want, "the verify call and its rows")
    print("mojo stub forms:", failures, "failure(s)")
    if failures > 0:
        exit(1)

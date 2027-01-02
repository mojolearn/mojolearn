#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE GENERATED PARAMETER TESTS: for the parameters that many functions share and whose effect one identity states, a verify test that passes
them at a value of their own (tools/ops/parameter_coverage.py counts them) and states the answer that identity gives.

    python3 tools/ops/gen_parameter_tests.py                 write the tests, a file a domain, and the arms' rows
    python3 tools/ops/gen_parameter_tests.py --check         rc 1 with a line "PCOVER GENERATED <file> ..." a file that is not what this writes
    python3 tools/ops/gen_parameter_tests.py --why FILE      write FILE, a line per parameter of these names without a test (path, parameter, why),
                                                             then a line per test that no fault arm names

WHAT IS WRITTEN
  src/core/schema/verify_lanes.d/parameters_gen_<domain>.json   the tests; no other file of that name is kept
  tools/identity_lanes/coverage_sabotage.tsv                    between the two marks (MARKS), the fault arms, each of an existing patch

THE IDENTITIES
  identity.parameters.<path>.same   the parameters of SAME say how the work is done (which memory may be written over, how many workers,
                                    whether the input is looked over for a NaN first, what is printed): the call with each at another value
                                    than its default answers the numbers that the call without them has
  identity.parameters.<path>.out    the caller's own array (`out`, `output`) is given full of a number no answer holds there: the answer is
                                    written into it. With NumPy's `where`, a mask that is True at the first element and then at every second
                                    one: a masked element keeps what the array held. (A single number is broadcast against two.)
  identity.parameters.<path>.line   a Fourier, cosine or sine transform of a case's lines laid out otherwise: one more column of numbers that
                                    the length (`n`, `s`, `shape`) crops away, and one more axis, of length 1, that `axis` or `axes` leaves
                                    alone; with norm='forward', whose factor is the definition's
  identity.parameters.<path>.pairs  the same transform on and into (re, im) pairs

WHERE THE NUMBERS COME FROM: the function's first plain conformance case whose stated answer is not this library's own, else its first
hand-written verify test of that kind. The test quotes what that one says of its numbers. No number is computed here.

ONLY WHAT NO OTHER TEST PASSES: the parameters are those that parameter_coverage.py finds uncovered when this file's own tests are left out,
so a hand-written test of one takes the generated one away.

DETERMINISTIC: the order is the paths' byte order, and nothing of a run is written. PARALLEL: the coverage of the tests is read over the cores
(fork_map.py), then the functions are.
RUN IT AFTER gen_function_schema.py and gen_member_schema.py (they write the cases), and run them and gen_verify_table.py again where it
changed a file, as for gen_residency_tests.py."""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fork_map  # noqa: E402
import parameter_coverage as PC  # noqa: E402
import verify_method_coverage as MC  # noqa: E402

LANES = "src/core/schema/verify_lanes.d"
FILES = "parameters_gen_"
PREFIX = "identity.parameters."
ARMS = "tools/identity_lanes/coverage_sabotage.tsv"
MARKS = ("# BEGIN parameter arms, WRITTEN BY tools/ops/gen_parameter_tests.py; do not edit", "# END parameter arms")
#: the patches that a caller's array fails whatever its numbers are: a mask not read, ndimage's output not written
MASK_PATCH = ("where-dropped", "core/sabotage/w844_where_dropped.patch",
              "src/core/ufunc_where.mojo lands every element: a masked element loses the 9 that the array held")
LAND_PATCH = ("output-unwritten", "image/sabotage/w844_output_unwritten.patch",
              "src/image/ndi_output.mojo leaves the caller's array as it was")

#: the parameters whose value changes no answer
SAME = {"overwrite_x", "overwrite_a", "overwrite_b", "overwrite_c", "overwrite_ab", "overwrite_a_band", "overwrite_qr", "overwrite_qru",
        "overwrite_qruv", "overwrite_input", "overwrite_data", "overwrite", "check_finite", "check_input", "copy", "copy_X", "copy_x",
        "copy_cov", "n_jobs", "workers", "verbose", "disp", "chunksize", "block_size", "panel_size"}
#: those that change none where the schema's type is "ignored" (another function may read a parameter of the same name)
HINTS = {"lwork", "max_ev", "overwrite_A", "use_umfpack", "traceA", "copy_Gram", "copy_Xy", "quiet", "show_progress_bar", "backend",
         "pre_dispatch", "cache_size", "vectorized", "dense_output"}
#: the other value of those that are neither a boolean nor a whole number
OTHER = {"backend": {"kind": "str", "text": "threading"}, "traceA": {"kind": "float", "number": 2.0}}
OUT = ("out", "output")
WHERE = "where"
#: a case's words that a verify test takes over, and an expectation's
CASE_WORDS = {"source", "values", "arrays", "expect", "refusal", "column"}
EXPECT_WORDS = {"name", "values", "tolerance", "dtype", "shape", "text", "contains"}
HELD = 9
REAL = ("F32", "F64")
PAIRS = {"C64": "F32", "C128": "F64"}
#: the transforms of lines: their modules, the names of their lengths and of their axes, and by the beginning of their names those that take
#: half a spectrum and those that take a real array
LINES, CROPS, AXES, HALF_INPUT, REAL_INPUT = ("fft.", "fftpack."), ("n", "s", "shape"), ("axis", "axes"), ("irfft", "hfft"), ("rfft", "ihfft")
#: the number past the length that a transform is given
BEYOND = 7.0
#: the most names of each kind that a run prints (--why FILE has all of them)
SAID_MOST = 8


class Untested(Exception):
    """Why a parameter has no test here."""


def own(name):
    return str(name).startswith(PREFIX)


# ---- what no other test passes

def others(member, function):
    """The units of the conformance documents without this file's tests, and without the cases the case writer took from them."""
    taken = "the core verify lane " + PREFIX
    out = []
    for what, record in PC.units_of(member, function):
        if what == "V" and own(record.get("name")):
            continue
        if what == "X" and any(str(c.get("source") or "").startswith(taken) for c in record.get("cases") or []):
            record = dict(record, cases=[c for c in record["cases"] if not str(c.get("source") or "").startswith(taken)])
        out.append((what, record))
    return out


def uncovered(G, manifest, units, repo):
    """{a function's path: {a parameter: its spec}} that no unit passes at a value of its own."""
    PC.start(manifest)
    cores = MC.cores()
    found = PC.merged(fork_map.fork_map(PC.read_tests, MC._parts(units, cores * 4), workers=cores))
    refused = set()
    for _, held, alike, _ in fork_map.fork_map(
            PC.schema_file, [str(p) for p in sorted((repo / "src/core/schema/functions").glob("*.json"))]):
        refused |= held | alike  # (a parameter whose every value gives the same answer has no value to judge)
    specs, out = PC.specs_of(manifest), {}
    for f in manifest.get("functions") or []:
        path = f["path"]
        for name, spec in (specs.get((path, "")) or {}).items():
            at = found.get((path, "", name))
            if spec["kind"] in PC.COUNTED and (path, "", name) not in refused and (at is None or at[0] != 0):
                out.setdefault(path, {})[name] = spec
    return out


# ---- the cases whose numbers a test states

def stated(G, source, expect):
    """Whether an answer is stated whole, in words this file takes over, and by another than this library."""
    return bool(source) and G.expectation_origin(source) != "recorded" and bool(expect) and all(
        isinstance(x, dict) and not set(x) - EXPECT_WORDS and ("values" in x or "text" in x or "contains" in x) for x in expect)


def bases(G, function, units):
    """{a path: [(the verify test's name, source, values, arrays, expect)]} a path, the conformance cases first."""
    out, tests = {}, {}
    for what, record in units:
        if what == "X":
            for c in record.get("cases") or []:
                if not set(c) - CASE_WORDS and not c.get("refusal") and c.get("column", "any") == "any" and stated(
                        G, c.get("source"), c.get("expect")):
                    out.setdefault(record["function"], []).append((record["function"], c["source"], c.get("values") or [],
                                                                   c.get("arrays") or [], c["expect"]))
        elif what == "V" and "function" in record:
            if any(record.get(word) for word in ("verify", "expect_refusal", "written", "resident", "fit_of")):
                continue
            if stated(G, record.get("expect_source"), record.get("expect")):
                tests.setdefault(record["function"], []).append((record["name"], record["expect_source"], record.get("values") or [],
                                                                 record.get("arrays") or [], record["expect"]))
    for path, listed in tests.items():
        out.setdefault(path, []).extend(listed)
    return out


def given(base):
    return {x.get("key") for x in list(base[2]) + list(base[3])}


# ---- the tests

def other_value(spec, words):
    """The case value of a SAME parameter that is not its default (`words`: the types the manifest says it takes)."""
    default = spec["default"]
    if "bool" in words:
        return {"kind": "bool", "integer": 0 if default is True or default == 1 else 1}
    if "int" in words:
        return {"kind": "int", "integer": 1 if default == 2 else 2}
    raise Untested("no boolean and no whole number: %s" % "|".join(words))


def lane(path, form, note, values, arrays, expect, source, written=None):
    out = {"lane": "%s%s.%s" % (PREFIX, path, form), "profile": "identity", "note": note, "function": path, "values": values, "arrays": arrays}
    if written:
        out["written"] = [written]
    return dict(out, expect=expect, expect_source=source)


def quoted(base):
    return "the numbers are those of %s, which says of them: %s" % (base[0], base[1])


def same_lane(path, names, specs, words, listed):
    """The test of the SAME parameters `names` of a function."""
    base = next((b for b in listed if not given(b) & set(names)), None)
    if base is None:
        raise Untested("no case with a stated answer leaves it out")
    values = list(base[2]) + [dict({"key": n}, **(OTHER.get(n) or other_value(specs[n], words[n]))) for n in names]
    note = "%s with %s at another value than the default: how the work is done, and no answer changes." % (path, ", ".join(names))
    return lane(path, "same", note, values, list(base[3]), list(base[4]),
                "By the definition of %s, which changes no answer; %s" % (", ".join(names), quoted(base))), base


def shape_of(a):
    return [int(e) for e in a["shape"]] if "shape" in a else [int(a["rows"])] + ([int(a["cols"])] if a.get("cols") else [])


def product(shape):
    n = 1
    for e in shape:
        n *= e
    return n


def broadcast(shapes):
    """NumPy's broadcast shape, or None."""
    rank, out = max(map(len, shapes), default=0), []
    for k in range(rank):
        sizes = {s[len(s) - rank + k] for s in shapes if len(s) - rank + k >= 0} - {1}
        if len(sizes) > 1:
            return None
        out.append(sizes.pop() if sizes else 1)
    return out


def answer_form(x, arrays):
    """(dtype, shape) of a stated answer: what it says, else what the inputs give, a complex one by its count of numbers."""
    count, shapes = len(x["values"]), [shape_of(a) for a in arrays if a.get("dtype") != "TEXT"]
    dtypes = {a["dtype"] for a in arrays}
    shape = x.get("shape")
    if shape is None:
        both = broadcast(shapes)
        held = ([both] if both is not None else []) + shapes
        parts = [2] if x.get("dtype") in PAIRS else [1] if "dtype" in x else [1, 2]
        shape = next((s for p in parts for s in held if product(s) * p == count), None)
        if shape is None:
            raise Untested("the case does not say the answer's shape")
    elements = product(shape)
    if not elements or count not in (elements, 2 * elements):
        raise Untested("the case does not state the answer whole")
    dtype = x.get("dtype")
    if dtype is None:
        narrow = dtypes <= {"F32", "C64"}
        dtype = ("F32" if narrow else "F64") if count == elements else ("C64" if narrow else "C128")
    if (count == 2 * elements) != (dtype in PAIRS):
        raise Untested("the case does not state the answer whole")
    return dtype, [int(e) for e in shape]


def held_values(dtype, values):
    """What the caller's array holds before: a number that no answer has there."""
    if dtype == "BOOL":
        return [0 if v else 1 for v in values]
    return [HELD if v != HELD else HELD + 1 for v in values]


def out_lane(path, row, listed):
    """The test of a function's `out` (or `output`), with its `where` if it has one."""
    arrays = {a["name"]: a for a in row.get("arrays") or [] if isinstance(a, dict)}
    spec = next((arrays[n] for n in OUT if n in arrays and arrays[n].get("inplace")), None)
    if spec is None:
        raise Untested("no array that is written in place")
    name, masked = spec["name"], WHERE in arrays
    answers = [o["name"] for o in row.get("outputs") or [] if o.get("kind") == "data"]
    why = Untested("no case with a stated answer leaves it out")
    for base in listed:
        if given(base) & {name, WHERE}:
            continue
        by_name = {x["name"]: x for x in base[4]}
        if not answers or any("values" not in by_name.get(n, {}) for n in (answers if spec.get("list") else answers[:1])):
            why = Untested("the case does not state every answer's numbers")
            continue
        try:
            return out_of(path, spec, masked, [by_name[n] for n in (answers if spec.get("list") else answers[:1])], base), base, masked
        except Untested as said:
            why = said
    raise why


def out_of(path, spec, masked, answers, base):
    name, given_arrays, wanted, tolerance = spec["name"], [], None, 0
    mask = None
    for x in answers:
        dtype, shape = answer_form(x, base[3])
        if dtype not in spec["dtypes"]:
            raise Untested("%s takes no %s" % (name, dtype))
        values, parts = list(x["values"]), 2 if dtype in PAIRS else 1
        if masked:
            if product(shape) == 1:  # (one number against a mask of two)
                shape, values = shape[:-1] + [2], values * 2
            keep = [k % 2 == 0 for k in range(product(shape))]
            mask = {"key": WHERE, "dtype": "BOOL", "shape": shape, "data": [int(k) for k in keep]}
        else:
            keep = [True] * product(shape)
        before = held_values(dtype, values)
        given_arrays.append({"key": name, "dtype": dtype, "shape": shape, "data": before})
        if wanted is None:  # (of a tuple of arrays the verify reads the first back)
            wanted = [v if keep[k // parts] else h for k, (v, h) in enumerate(zip(values, before))]
            tolerance = x.get("tolerance", 0) or 0
    arrays = list(base[3]) + given_arrays + ([mask] if mask else [])
    said = "its first array is read back" if len(answers) > 1 else "it is read back"
    note = "%s into the caller's own %s%s: %s." % (path, name, ", where a mask holds" if masked else "", said)
    source = "By the definition of %s: the answer stands in it%s; %s" % (
        name, ", and where the mask is False what it held before" if masked else "", quoted(base))
    return lane(path, "out", note, list(base[2]), arrays, [{"name": name, "values": wanted, "tolerance": tolerance}], source, name)


# ---- the transforms of a line

def transform_of(path, row):
    """{"crop", "axis"}: the names of a transform's parameters for its lengths and its axes; None for any other function."""
    arrays = {a.get("name") for a in row.get("arrays") or [] if isinstance(a, dict)}
    params = {p.get("name") for p in row.get("params") or [] if isinstance(p, dict)}
    crop, axis = next((n for n in CROPS if n in params), None), next((n for n in AXES if n in params), None)
    return {"crop": crop, "axis": axis} if path.startswith(LINES) and "x" in arrays <= {"x", "out"} and crop and axis else None


def word_of(path):
    return path.rsplit(".", 1)[-1]


def answer_lengths(path, row, x, answer):
    """(the answer's numbers an element, its lengths, the lengths of the transform) of a transform of every axis of `x`."""
    dtype, shape = row["outputs"][0]["dtype"], shape_of(x)
    parts = 2 if dtype == "C64" or (dtype == "entry" and x["dtype"] in PAIRS) else 1
    last, rest = divmod(len(answer["values"]), parts * max(product(shape[:-1]), 1))
    if rest or not last:
        raise Untested("the case does not state the answer whole")
    lengths = list(shape)
    if word_of(path).startswith(HALF_INPUT):  # (half a spectrum's last length is the answer's)
        lengths[-1] = last
    return parts, shape[:-1] + [last], lengths


def scale_of(path, lengths, kind):
    """What norm='forward' multiplies a transform's answer by: a forward one is then divided by D and an inverse one no longer is; D the
    product of the lengths, of a cosine or sine transform twice each (of type 1 twice the length less one, or plus one)."""
    inverse, name = word_of(path).startswith("i"), word_of(path).removeprefix("i")
    d = 1
    for n in lengths:
        d *= n if not name.startswith(("dct", "dst")) else 2 * (n + (0 if kind != 1 else -1 if name.startswith("dct") else 1))
    return float(d) if inverse else 1.0 / d


def transform_case(listed, left_out):
    """The first case of one array x that leaves these parameters out, and its one answer's numbers."""
    for base in listed:
        if not given(base) & set(left_out) and len(base[3]) == 1 and base[3][0]["key"] == "x" and len(base[4]) == 1 and all(
                isinstance(v, (int, float)) for v in base[4][0].get("values") or ["none"]) and base[3][0]["dtype"] in REAL + tuple(PAIRS):
            return base
    raise Untested("no case with a stated answer leaves it out")


def line_lane(path, row, names, listed):
    """The test of a transform's lengths, axes and scale: one more column, which the lengths crop, and one more axis, which the axes leave
    alone."""
    crop, axis = names["crop"], names["axis"]
    base = transform_case(listed, (axis, "norm", "pairs", "orthogonalize"))
    x, answer = base[3][0], base[4][0]
    parts, shape, lengths = answer_lengths(path, row, x, answer)
    rank = len(lengths)
    if axis == "axis" and rank != 1:
        raise Untested("the case has more axes than one")
    values, data, own_shape = list(base[2]), list(x["data"]), shape_of(x)
    if crop not in given(base):
        wide = own_shape[-1] * (2 if x["dtype"] in PAIRS else 1)
        data = [v for k in range(0, len(data), wide) for v in data[k:k + wide] + [BEYOND] * (wide // own_shape[-1])]
        own_shape[-1] += 1
        values.append({"key": "n", "kind": "int", "integer": lengths[0]} if crop == "n" else {"key": crop, "kind": "numbers", "tuple": lengths})
    values.append({"key": "axis", "kind": "int", "integer": 0} if axis == "axis" else
                  {"key": axis, "kind": "numbers", "tuple": list(range(rank))})
    scale = 1.0
    if path.startswith("fft."):
        scale = scale_of(path, lengths, next((v.get("integer") for v in base[2] if v["key"] == "type"), 2))
        values.append({"key": "norm", "kind": "str", "text": "forward"})
    numbers = [v * scale for v in answer["values"]]
    expect = {"name": answer["name"], "values": numbers, "shape": shape + [1],
              "tolerance": max(answer.get("tolerance", 0) or 0, 1e-6) * max(scale, 1.0) + 1e-6 * max(map(abs, numbers))}
    note = ("%s of the case's x with one more column of %g, which %s leaves out, and one more axis of length 1, which %s leaves alone%s." % (
        path, BEYOND, crop if crop not in given(base) else "nothing", axis, "; norm='forward'" if path.startswith("fft.") else ""))
    source = "By the definition of %s and %s the lines transformed are the case's%s; %s" % (
        crop, axis, "" if scale == 1.0 else ", and norm='forward' multiplies what 'backward' gives by %r" % scale, quoted(base))
    return lane(path, "line", note, values, [{"key": "x", "dtype": x["dtype"], "shape": own_shape + [1], "data": data}], [expect], source), base


def pairs_lane(path, row, listed):
    """The test of `pairs`: complex arrays as real ones with a last axis of (re, im)."""
    base = transform_case(listed, ("pairs",))
    x, answer = base[3][0], base[4][0]
    parts, shape, _ = answer_lengths(path, row, x, answer)
    if not word_of(path).startswith(REAL_INPUT):
        data = list(x["data"]) if x["dtype"] in PAIRS else [v for r in x["data"] for v in (r, 0.0)]
        x = {"key": "x", "dtype": "F32", "shape": shape_of(x) + [2], "data": data}
    expect = {"name": answer["name"], "values": list(answer["values"]), "dtype": "F32", "shape": shape + [2] * (parts == 2),
              "tolerance": answer.get("tolerance", 0) or 0}
    return lane(path, "pairs", "%s with pairs=True: a complex array is a float32 one with a last axis of (re, im)." % path,
                list(base[2]) + [{"key": "pairs", "kind": "bool", "integer": 1}], [x], [expect],
                "By the definition of pairs, which changes no number; %s" % quoted(base)), base


def tests_of(path, wanted, row, words, listed):
    """([(a test, its base, whether it has a mask)], [(a parameter, why it has none)]) of a function."""
    made, left = [], []
    unread = {p.get("name") for p in row.get("params") or [] if isinstance(p, dict) and p.get("type") == "ignored"}
    same = [n for n in wanted if n in SAME or (n in HINTS and n in unread)]
    if same:
        try:
            made.append((*same_lane(path, same, wanted, words, listed), None))
        except Untested as why:
            left += [(n, str(why)) for n in same]
    places = [n for n in wanted if n in OUT + (WHERE,) and wanted[n]["kind"] == "array"]
    if places:
        try:
            made.append(out_lane(path, row, listed))
        except Untested as why:
            left += [(n, str(why)) for n in places]
    names = transform_of(path, row)
    for asked, make in (({names["crop"], names["axis"], "norm"}, lambda: line_lane(path, row, names, listed)),
                        ({"pairs"}, lambda: pairs_lane(path, row, listed))) if names else ():
        asked = [n for n in wanted if n in asked]
        if asked:
            try:
                made.append((*make(), None))
            except Untested as why:
                left += [(n, str(why)) for n in asked]
    return made, left


def made(repo=REPO):
    """({a domain: its tests}, {a test: (its base, whether it has a mask)}, [(path, parameter, why)])."""
    G = MC._generator()
    manifest = json.loads(G.MANIFEST.read_text())
    member, function = G.load_conformance()
    units = others(member, function)
    wanted, listed, schema = uncovered(G, manifest, units, repo), bases(G, function, units), G.schema_functions()
    words = {f["path"]: {p["name"]: [w for w in str(p.get("value") or "").split("|") if w] for p in f.get("params") or []}
             for f in manifest.get("functions") or []}
    paths = sorted((p for p in wanted if p in schema), key=str.encode)
    out, about, left = {}, {}, []
    for path, (tests, untested) in zip(paths, fork_map.fork_map(
            lambda p: tests_of(p, wanted[p], schema[p], words[p], listed.get(p, [])), paths)):
        left += [(path, name, why) for name, why in untested]
        for test, base, masked in tests:
            out.setdefault(path.split(".")[0] if "." in path else "top", []).append(test)
            about[test["lane"]] = (base[0], masked)
    return out, about, left


# ---- the files

def file_text(domain, tests):
    """A file of verify tests, a line a member of a test."""
    def text(value):
        return json.dumps(value, ensure_ascii=False)
    out = ["{\"source\": %s," % text("GENERATED by tools/ops/gen_parameter_tests.py from the stated conformance cases of `%s`; do not edit. What "
                                     "the tests state and where the numbers come from: its module note." % domain), " \"lanes\": ["]
    for k, x in enumerate(tests):
        members = ["\"lane\": %s, \"profile\": %s, \"function\": %s" % tuple(text(x[w]) for w in ("lane", "profile", "function"))]
        members += ["%s: %s" % (text(w), text(x[w])) for w in ("note", "values", "arrays", "written", "expect", "expect_source") if w in x]
        out.append("  {" + ",\n   ".join(members) + "}" + ("," if k + 1 < len(tests) else ""))
    return "\n".join(out) + "\n ]}\n"


def arms_by_test(text):
    """{a verify test: the first arm (name, patch, build, column) that names it} of the table without this file's rows."""
    out, mine = {}, False
    for line in text.split("\n"):
        mine = (mine or line == MARKS[0]) and line != MARKS[1]
        columns = line.split("\t")
        if not mine and not line.startswith("#") and len(columns) == 6:
            for name in columns[4].split(","):
                out.setdefault(name.removeprefix("core:"), tuple(columns[:4]))
    return out


def arm_rows(about, text):
    """The rows: a patch with the tests it fails. A caller's array fails the patch of its mask or of its landing; any other test the first
    arm of the test its numbers come from."""
    known, held = arms_by_test(text), {}
    for name in sorted(about, key=str.encode):
        base, masked = about[name]
        if masked:
            arm, said = (MASK_PATCH[0], MASK_PATCH[1], "capi", "cpu+gpu"), MASK_PATCH[2]
        elif masked is False and ".ndimage." in name:
            arm, said = (LAND_PATCH[0], LAND_PATCH[1], "capi", "cpu+gpu"), LAND_PATCH[2]
        elif base in known:
            arm, said = known[base], "the fault of %s, whose numbers these are" % known[base][0]
        else:
            continue
        held.setdefault(arm, (said, []))[1].append(name)
    return ["\t".join(("parameters-" + arm[0], *arm[1:], ",".join("core:" + n for n in names), said + ": WRONG."))
            for arm, (said, names) in sorted(held.items())]


def without_arm(about, text):
    """The tests that no row of `arm_rows` names: nobody has written a fault of the test their numbers come from."""
    named = {name.removeprefix("core:") for row in arm_rows(about, text) for name in row.split("\t")[4].split(",")}
    return sorted(set(about) - named, key=str.encode)


def files_of(repo, tests, about):
    text = (repo / ARMS).read_text(encoding="utf-8")
    block = "\n".join([MARKS[0], *arm_rows(about, text), MARKS[1]]) + "\n"
    start, end = text.find(MARKS[0]), text.find(MARKS[1])
    if start < 0 or end < 0:
        text += ("" if text.endswith("\n") else "\n") + block
    else:
        text = text[:start] + block + text[end + len(MARKS[1]) + 1:]
    return dict({"%s/%s%s.json" % (LANES, FILES, domain): file_text(domain, listed) for domain, listed in tests.items()}, **{ARMS: text})


def main(argv=None, repo=REPO):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--check", action="store_true", help="compare the files with what would be written; writes nothing")
    what.add_argument("--why", type=Path, metavar="FILE", help="write the parameters without a test, and why, into FILE")
    args = ap.parse_args(argv)
    tests, about, left = made(repo)
    bare = without_arm(about, (repo / ARMS).read_text(encoding="utf-8"))
    print("gen_parameter_tests: %d tests in %d domains; %d parameters of these names without one; %d tests without a fault arm" % (
        len(about), len(tests), len(left), len(bare)))
    for path, name, why in left[:SAID_MOST]:  # (a count names nobody: lane w1448)
        print("gen_parameter_tests: no test of %s %s: %s" % (path, name, why))
    for name in bare[:SAID_MOST]:
        print("gen_parameter_tests: no fault arm names %s, whose numbers %s states" % (about[name][0], name))
    if args.why:
        left = left + [(name, "-", "no fault arm names %s, whose numbers it states" % about[name][0]) for name in bare]
        args.why.write_text("".join("\t".join(row) + "\n" for row in [("path", "parameter", "why")] + left))
        return 0
    files = files_of(repo, tests, about)
    stale = [p for p in sorted((repo / LANES).glob(FILES + "*.json")) if p.relative_to(repo).as_posix() not in files]
    if args.check:
        wrong = ["%s differs" % name for name, text in sorted(files.items())
                 if not (repo / name).is_file() or (repo / name).read_text(encoding="utf-8") != text]
        wrong += ["%s is no longer written" % p.relative_to(repo).as_posix() for p in stale]
        for line in wrong:
            print("PCOVER GENERATED %s: run tools/ops/gen_parameter_tests.py" % line)
        return 1 if wrong else 0
    for name, text in files.items():
        (repo / name).write_text(text, encoding="utf-8")
    for p in stale:
        p.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())

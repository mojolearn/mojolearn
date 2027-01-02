# SPDX-License-Identifier: Apache-2.0
"""What the schema's rows DECLARE to the planner, held to what a declaration means (lane w1260; tools/ops/gen_function_schema.py
`check_declared`, src/autograd/program_calls.mojo). A wrong "elementwise" lets a solver batch points that interact, a wrong
"repeatable" makes two calls one that differ: both are wrong answers, so each has a test a wrong declaration fails.

  elementwise   src/capi/tests/function_conformance_w1260.json states f([a]), f([b]) and f([a, b]) of functions of every domain that
                declares any, and the third answer is the first two, one after the other: the integration build's function check
                (capi/tests/function_smoke.c) calls all three. This file holds the cases to that form and to the declarations
  repeatable    no declared function has a seed or a generator among its names, an object, process state or an array that every
                call writes (`check_declared`, over the repository's own rows)

    python3 -m pytest -q tools/tests/test_declared_functions.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import function_schema_file as schema_file  # noqa: E402
import gen_function_schema as fn  # noqa: E402
import gen_member_schema as gen  # noqa: E402

FUNCTIONS = ROOT / "src" / "core" / "schema" / "functions"
CASES = ROOT / "src" / "capi" / "tests" / "function_conformance_w1260.json"


def rows():
    """{a function's path: its row, written out}."""
    found = {}
    for path in sorted(FUNCTIONS.glob("*.json")):
        doc = schema_file.expand(json.loads(path.read_text(encoding="utf-8")))
        for f in doc["functions"]:
            found[(doc["module"] + "." if doc["module"] else "") + f["name"]] = f
    return found


ROWS = rows()
DECLARED = {word: {path for path, f in ROWS.items() if f.get(word)} for word in ("repeatable", "elementwise")}
CALLS = json.loads(CASES.read_text(encoding="utf-8"))["calls"]


def groups():
    return [CALLS[k:k + 3] for k in range(0, len(CALLS), 3)]


def code_groups():
    """lane w1344: the same three rows of a function of CODES, which a "calls" row, always float64, cannot give: its cases of the
    fixture "elementwise (lane w1344)", in the rows' form."""
    found = []
    for name in ("function_conformance_w950.json", "function_conformance_w1320.json"):
        for c in json.loads((CASES.parent / name).read_text(encoding="utf-8"))["cases"]:
            if c["fixture"].startswith("elementwise (lane w1344)"):
                found.append([c["function"], c["fixture"], {a["key"]: a["data"] for a in c["arrays"]}, c["values"],
                              {x["name"]: x["values"] for x in c["expect"]}, max(x["tolerance"] for x in c["expect"])])
    return [found[k:k + 3] for k in range(0, len(found), 3)]


def test_the_cases_cover_twenty_functions_and_every_domain_that_declares_one():
    paths = [g[0][0] for g in groups()]
    assert len(CALLS) % 3 == 0 and len(set(paths)) == len(paths) >= 20
    coded = [g[0][0] for g in code_groups()]
    assert coded == ["linalg.from_fp8", "linalg.from_fp16"]
    assert {p.split(".")[0] for p in paths + coded} == {p.split(".")[0] for p in DECLARED["elementwise"]}


def held_to_the_form(group):
    one, other, both = group
    assert len({row[0] for row in group}) == 1
    # (the same options and the same tolerance: the elements alone differ)
    assert one[3] == other[3] == both[3] and one[5] == other[5] == both[5] and one[5] <= 1e-6
    for part in (2, 4):  # its arrays, its answers
        assert set(one[part]) == set(other[part]) == set(both[part]) and one[part]
        for name in both[part]:
            assert len(one[part][name]) == len(other[part][name]) == 1
            assert both[part][name] == one[part][name] + other[part][name]
    # the two points and the two answers differ, or the case would pass whatever element each answer were of
    assert one[2] != other[2] and one[4] != other[4]


@pytest.mark.parametrize("group", groups() + code_groups(), ids=lambda g: g[0][0])
def test_the_answer_at_two_elements_is_the_answers_at_each(group):
    assert group[0][0] in DECLARED["elementwise"]
    held_to_the_form(group)


# lane w1340: the true answers of functions that are not elementwise, at [a], at [b] and at [a, b], by hand: had one of them been
# declared so, its three rows could not be written. (A line of one number is the whole simplex; the transform of one number is it)
@pytest.mark.parametrize("name,array,answer,a,b,at_a,at_b,at_both", [
    ("cvxlayers.sparsemax", "input", "x", 1.0, 0.5, [1.0], [1.0], [0.75, 0.25]),
    ("fftpack.rfft", "x", "result", 1.0, 2.0, [1.0], [2.0], [3.0, -1.0]),
    ("linalg.to_fp16", "x", "codes", 1.0, 2.0, [32768.0], [32768.0], [16384.0, 32768.0])])
def test_a_function_whose_elements_meet_fails_the_form(name, array, answer, a, b, at_a, at_b, at_both):
    planted = [[name, "planted", {array: x}, {}, {answer: y}, 1e-6] for x, y in (([a], at_a), ([b], at_b), ([a, b], at_both))]
    assert name in ROWS and name not in DECLARED["elementwise"]
    with pytest.raises(AssertionError):
        held_to_the_form(planted)


def test_what_is_elementwise_is_repeatable():
    assert DECLARED["elementwise"] and DECLARED["elementwise"] < DECLARED["repeatable"]


def test_no_row_speaks_against_its_own_declaration():
    del gen._PROBLEMS[:]
    for path in sorted(DECLARED["repeatable"]):
        fn.check_declared(gen, ROWS[path], path)
    found = list(gen._PROBLEMS)
    del gen._PROBLEMS[:]
    assert found == []


@pytest.mark.parametrize("path", [
    "stats.norm.rvs", "stats.levy_stable.rvs", "datasets.make_blobs", "utils.shuffle", "sparse.random",  # draws
    "stats.multivariate_normal.cdf", "stats.permutation_test",  # an integral and a test by draws
    "optimize.brentq", "integrate.quad", "sparse.linalg.operator_apply", "sparse.linalg.cg",  # a program, perhaps a saved file's
    "set_numeric_profile", "io.mmread", "pharmacometrics.read_nmtran", "ops.BatchSource.seal",  # the process, a file
    # lane w1340: a model's array may name its program by the file (vi/packed.mojo `ViProgram`), which may be written again between two calls;
    # get_params runs that program too, for the curvature of a Laplace approximation
    "infer.log_density", "infer.log_density_and_grad", "infer.svi_evaluate", "infer.svi_evaluate_and_grad", "infer.svi_update",
    "infer.svi_get_params", "manifoldopt.riemannian_gradient", "cde.cdeint", "control.ilqr", "sindy.model_program", "pde.method_of_lines", "io.readsav",
    "coupling.coupled_program",
    "pde.reaction_diffusion", "pde.navier_stokes_2d",
    "dmd.reduced_program",  # a file, as sindy.model_program
    "nn.init.zeros_", "clip_grad_norm_"])  # an array that every call writes
def test_what_draws_reads_or_writes_declares_nothing(path):
    assert path in ROWS and path not in DECLARED["repeatable"]


@pytest.mark.parametrize("path", [
    "special.softmax", "special.logsumexp", "special.sph_harm_y",  # a reduction, a sum over an axis, an axis added
    "special.poly1d_value", "stats.poisson_binom.pmf", "interpolate.interp",  # an array of coefficients, trials, samples
    "stats.gamma.interval", "stats.gamma.moment", "special.multigammaln",  # a value that decides for the whole call
    # audit w1260a: their arrays do not broadcast (astro/astro_run.mojo `astro_plan`): those of as many items pair item by
    # item whatever their shapes, so three points of shape (3, 1) beside three constants give 3 answers, not 9
    "astro.haversine_distance", "astro.geodetic2ecef", "astro.vincenty_inverse", "astro.earth_rotation_angle",
    "stats.mstats.msign",  # its mask is matched by its number of values, not broadcast (x_prep/stats_masked_run.mojo `masks_agree`)
    "mcrisk.black_scholes", "stats.zscore", "cumsum",  # an option for each element in a list, a mean, a running sum
    # lane w1340: a sum over the simplex, a transform, a distance of whole points, one scale for the array, a guide of a model's sites
    "cvxlayers.sparsemax", "fftpack.hilbert", "manifoldopt.dist", "linalg.to_fp16", "infer.auto_normal",
    # lane w1344: a column's law is its own row of the problem; a number a mode, but the modes are a line and nothing else is taken
    # (dmd/dmd_fn_entry.mojo `_numbers`); two codes a byte; a whole plan, a sum over the terms of a library or an expansion
    "sensitivity.scale_samples", "dmd.dmd_frequency", "dmd.bopdmd_growth_rate", "linalg.from_fp4", "ot.dist", "sindy.predict_model",
    "pce.polynomial_value"])
def test_what_reads_more_than_its_element_is_repeatable_alone(path):
    assert path in DECLARED["repeatable"] and path not in DECLARED["elementwise"]


# ---- lane w1344: the five families whose bodies were read to the kernel (~/mojolearn-evidence/w1344/facts.tsv)

READ = {path: f for path, f in ROWS.items() if path.split(".")[0] in ("ot", "sindy", "dmd", "sensitivity", "pce")}


def refused(path, word):
    """What the generator's check says against a row that declared "repeatable"."""
    del gen._PROBLEMS[:]
    fn.check_declared(gen, dict(ROWS[path], repeatable=True), path)
    found = list(gen._PROBLEMS)
    del gen._PROBLEMS[:]
    return any(word in str(x) for x in found)


@pytest.mark.parametrize("path", [
    "sensitivity.analyze.ff", "sensitivity.analyze.pawn", "sensitivity.sample.ff",  # SALib's seed, taken and not read: declared once
    "ot.sliced_wasserstein_distance", "dmd.cdmd_fit", "sindy.ensemble_optimizer", "pce.joint_sample", "pce.Perc"])
def test_a_seed_is_no_repeatable_function_s(path):
    assert path not in DECLARED["repeatable"] and refused(path, "which a draw is seeded by")


def test_what_the_read_families_leave_undeclared_has_its_reason():
    # (a row the check would accept and that declares nothing: analyze.hdmr_emulate was one, though its answer is of its arguments alone.
    # model_program writes a file, which the row's words do not say)
    del gen._PROBLEMS[:]
    silent = set()
    for path, f in READ.items():
        if path not in DECLARED["repeatable"]:
            fn.check_declared(gen, dict(f, repeatable=True), path)
            if not gen._PROBLEMS:
                silent.add(path)
            del gen._PROBLEMS[:]
    assert silent == {"sindy.model_program"}
    assert "sensitivity.analyze.hdmr_emulate" in DECLARED["repeatable"]


# ---- lane w1340: "batched", over the repository's own rows

BATCHED = {path for path, f in ROWS.items() if "batched" in f}


def test_no_row_speaks_against_its_own_batched_form():
    del gen._PROBLEMS[:]
    for path in sorted(BATCHED):
        fn.check_batched(gen, ROWS[path], path)
    found = list(gen._PROBLEMS)
    del gen._PROBLEMS[:]
    assert BATCHED and found == []


def axis_left_open(f):
    """Why a batched row's own axis could be the problems' ("" where it cannot): an axis counted from the front names another one once
    the problems' stands before it, and `axes`, a list that no "unless" can hold, may name every axis."""
    says = f["batched"] if isinstance(f["batched"], dict) else {}
    for p in f["params"]:
        if p["name"] == "axes":
            return "axes"
        if p["name"] in ("axis", "dim"):
            if p.get("default") not in range(-8, 0) or list(range(8)) != (says.get("unless") or {}).get(p["name"]):
                return p["name"]
    return ""


def test_no_batched_row_takes_the_axis_of_its_problems():
    assert {path: axis_left_open(ROWS[path]) for path in BATCHED if axis_left_open(ROWS[path])} == {}


def shared_batch(f):
    """lane w1344: the arrays of a batched row whose own words offer them a batch, "(m,) or (B, m)", and that the row neither lists nor
    excludes: shared as they are, a batch of data that all units read would be paired with the units, problem k with unit k."""
    says = f["batched"] if isinstance(f["batched"], dict) else {}
    if not says:
        return []
    held = set(says.get("arrays") or []) | set(says.get("without") or [])
    return [a["name"] for a in f["arrays"] if isinstance(a, dict) and a["name"] not in held
            and ("(B, " in a.get("doc", "") or "(batch, " in a.get("doc", ""))]


def test_no_batched_row_shares_an_array_that_has_a_batch_of_its_own():
    # optimize.minimize alone: args_0 and args_1 are a batch of data for the three built-in objectives that take data, which the row
    # excludes by name; a program's args are numbers that every start shares
    assert {path: shared_batch(ROWS[path]) for path in BATCHED if shared_batch(ROWS[path])} == {"optimize.minimize": ["args_0", "args_1"]}
    assert ROWS["optimize.minimize"]["batched"]["unless"]["fun"] == ["quadratic", "least_squares", "logistic"]


def test_an_array_with_a_batch_of_its_own_is_found():
    row = {"batched": {"arrays": ["x0"], "outputs": ["x"]},
           "arrays": [{"name": "x0", "doc": "(n,), or (B, n)"}, {"name": "b", "doc": "(m,) or (B, m)"}, {"name": "c", "doc": "(m,)"}]}
    assert shared_batch(row) == ["b"]
    row["batched"]["without"] = ["b"]
    assert shared_batch(row) == []


@pytest.mark.parametrize("params,said,want", [
    ([{"name": "axis", "default": -1}], {}, "axis"),
    ([{"name": "dim", "default": -1}], {"unless": {"dim": [0, 1]}}, "dim"),
    ([{"name": "axis", "default": 0}], {"unless": {"axis": list(range(8))}}, "axis"),
    ([{"name": "axes", "default": [-2, -1]}], {}, "axes"),
    ([{"name": "axis", "default": -1}], {"unless": {"axis": list(range(8))}}, "")])
def test_an_axis_left_open_is_found(params, said, want):
    assert axis_left_open({"params": params, "batched": dict({"arrays": ["x"], "outputs": ["y"]}, **said)}) == want

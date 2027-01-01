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


def test_the_cases_cover_twenty_functions_and_every_domain_that_declares_one():
    paths = [g[0][0] for g in groups()]
    assert len(CALLS) % 3 == 0 and len(set(paths)) == len(paths) >= 20
    assert {p.split(".")[0] for p in paths} == {p.split(".")[0] for p in DECLARED["elementwise"]}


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


@pytest.mark.parametrize("group", groups(), ids=lambda g: g[0][0])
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
    "infer.svi_get_params", "manifoldopt.riemannian_gradient", "cde.cdeint", "control.ilqr", "sindy.model_program", "io.readsav",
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
    "cvxlayers.sparsemax", "fftpack.hilbert", "manifoldopt.dist", "linalg.to_fp16", "infer.auto_normal"])
def test_what_reads_more_than_its_element_is_repeatable_alone(path):
    assert path in DECLARED["repeatable"] and path not in DECLARED["elementwise"]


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


@pytest.mark.parametrize("params,said,want", [
    ([{"name": "axis", "default": -1}], {}, "axis"),
    ([{"name": "dim", "default": -1}], {"unless": {"dim": [0, 1]}}, "dim"),
    ([{"name": "axis", "default": 0}], {"unless": {"axis": list(range(8))}}, "axis"),
    ([{"name": "axes", "default": [-2, -1]}], {}, "axes"),
    ([{"name": "axis", "default": -1}], {"unless": {"axis": list(range(8))}}, "")])
def test_an_axis_left_open_is_found(params, said, want):
    assert axis_left_open({"params": params, "batched": dict({"arrays": ["x"], "outputs": ["y"]}, **said)}) == want

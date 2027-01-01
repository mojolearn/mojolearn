#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE DECLARED COST OF EVERY CORE VERIFY TEST, FROM ITS COMMITTED FIXTURE (lane fixtures-fast, 2026-12-08; Andrew: "make
sure the next fixtures for verify are small and fast so it is a quicker process"). Lane w1352 (2026-12-31) moved this
scorer here out of tools/ops/verify_fixture_cost.py and corrected it (THE CORRECTIONS below).

WHY A FILE OF ITS OWN. tools/ops/verify_fixture_cost.py is run by every column (tools/ops/core_verify_column.sh, its
slow step), so it is in every column's carry key (tools/release_tool/base.py COLUMN_RUNNER, hashed whole). While the
scorer lived there, a correction of an ESTIMATE, which decides no verdict, ran every verify test of every column again.
That file now holds what a column reads (the budget, a report's times, the tests over the budget) and imports this one
only when it is asked for something else; this file is in no key (tools/tests/test_verify_fixture_cost.py holds both
to it). The column's slow.log names the tests and their times; their declared rows are printed after the run:
    python3 tools/ops/verify_fixture_cost.py --times core-verify.json --slow --declared

The release records every verify test once on four columns (CPU, Metal, CUDA, ROCm), so the time a test takes is paid
four times. This tool reads only committed files (no build, no core, no box) and writes one row per test of the core
verify's table (tools/ops/gen_verify_table.py: the estimator tests of capi/tests/conformance.d' "estimators" and
"verify_lanes" (E, V records), the function tests of its "functions" (X records)):

    test id, family, rows x cols of each array, total elements, the iteration parameters it declares (n_estimators,
    max_iter, epochs, n_iter, n_init, steps, population, ...), the folds, the size parameters, the calls count and a
    SCORE = elements x iterations x folds x grid candidates (the product of everything declared: an upper bound; an
    iteration parameter the test leaves at its default counts its schema default)

and flags a test:

    elements    its arrays hold more than --elements values (default 4096)
    iterations  the iteration product of its fit, or of one of its calls, is above --iterations (default 64)
    literal     one literal array (or array construct value) is over --literal-bytes of JSON (default 2048): write the
                generated form ({"fill": "ramp", "shape"} in a call, or a smaller fixture)
    default     an iteration parameter left at a schema default above --iterations (cap it in the construct)

THE CORRECTIONS (lane w1352; each was wrong by construction, not by a number):
  a rider refits nothing   A rider (the index's "owners": core/verify_run.mojo THE RIDERS) runs one more call on its
                           owner's fit. It was scored as a whole fit. Its row now says `rider_of`, `fits` 0, and its
                           WORK is its call's alone.
  the fit is not the calls The score multiplied every array of the test by every iteration count of the test: a
                           predict's rows by the fit's max_iter, a fit's rows by a later call's steps. WORK keeps them
                           apart: the fit's arrays x the fit's iterations x folds x grid, then each call's own arrays x
                           that call's own iterations.
  what a call runs         A call of a public function or a make inside a test's calls ran at its schema defaults
                           unseen: only the test's own class had its defaults read, and for a test whose own state is
                           a class it never fits (the new families' tests: bayesopt, cde, control, dae, dde, dmd, fem,
                           ot, pce, sde, sindy, vi ...) that class says nothing of the cost. Each call's function or
                           class now brings its own defaults to that call.
  how many fits            `fits`: the fits the test runs itself (its fixture fit, each fit call, each fitted make, the
                           CPU route's rerun). `fit_key`: a digest of everything its fit depends on (FIT KEY below).
                           Two tests with one key fit the same thing twice.
  one quantity, one name   (lane w1372) A name a test gives is read as the parameter it stands for, by the schema's
                           "aliases" (`ALIASES`): GradientBoosting(n_estimators=8) is 8 rounds, where it was 8 x the 1000
                           its `iterations` has by default (386 of 456 flags). A count a search's grid or a set_params
                           gives is given too. The "iterations" flag is asked of the fit and of each call, not of their
                           product: they run one after the other.
  where the time is        LAUNCHES: the C calls a test makes (constructions, fits, calls), the fixed cost a test pays
                           whatever its sizes. What a device launches inside one C call is not in the committed files
                           and is not guessed: with a column's times (--times) the two rates are MEASURED from that
                           column (CALIBRATION below) and the tests the declared fixture does not explain are listed.

FIT KEY. For a test that fits: its class, fixture, fit method and form, construction, makes, grid, fit keywords, and
its calls up to and including its last fit call, each as written (a call's digest mark, expectation and tamper mark
left out: they change nothing the fit does). Everything after the last fit call, the test's name, its digested call and
its expectations are not in it. A test of the generic form and a test file's test are kept apart (they hand y over by
two rules, core/verify_run.mojo THE Y OF A GENERIC CASE). A key is a count's word: what may really share a fit is
decided by tools/ops/gen_verify_table.py (`check_riders`, `derive_riders`), never from here.

    python3 tools/ops/verify_cost_model.py                       every test; summary line; rc 1 on a flag
    python3 tools/ops/verify_cost_model.py --units               per unit: tests, fitting tests, riders, distinct fits,
                                                                 repeated fits, launches, work (and estimated seconds
                                                                 with --times), then the twenty costliest tests
    python3 tools/ops/verify_cost_model.py --since c85d1d7162    only tests added or changed since that commit
    python3 tools/ops/verify_cost_model.py --top 10 --json out.json
    python3 tools/ops/verify_cost_model.py --times report.json [--slow [MS]] [--units]
                                                                 rank by measured time, each with its declared row; the
                                                                 rates measured from the report; UNEXPLAINED lines
(`python3 tools/ops/verify_fixture_cost.py <the same words>` runs this file for everything but a column's own
`--times REPORT [--slow [MS]] [--top K]`.)

CALIBRATION (--times). ms per launch: the median of ms / launches over the timed tests in the lower half by work (a
test that does little work is mostly its calls). ms per unit of work: the median, over the other half, of what is left
of a test's time after its launches, divided by its work. Medians, so that one slow test moves neither. Riders are left
out of both (their time is one call's). A test's estimate is launches x the first + work x the second. UNEXPLAINED: a
timed test over --unexplained-ms (default 250) that took more than --unexplained-ratio (default 8) times its estimate:
its fixture does not say why it is slow, so the cost is in the product's path (a default no schema row declares, a
launch per element, a compile at first use), which shrinking the fixture will not fix. These are the genuine expenses
to look at first; a test whose estimate itself is large is fixed in its fixture.

A test that must keep a count above the budget says why in its schema entry: "cost_allow": "<reason>" on the
estimator or function entry, its conformance_verify / conformance.verify form, or its core/schema/verify_lanes.json
lane; the tool lists it with its reason ("allowed ...") and does not flag it. A sampler's warmup and kept draws add
(DRAW_PARAMS); a solver's ceiling beside a stopping rule (STOP_PARAMS) is bounded by the rule, stated or default.

Parallel: the schema files (core/schema/*.json, core/schema/functions/*.json, the parameter defaults) are read and
the tests scored across every core (worker count from os.cpu_count(); a test's scoring holds a few kilobytes).
"""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import function_schema_file  # noqa: E402
import verify_fixture_cost as READER  # noqa: E402  (the column's reader: a report's times, the one budget)

REPO = Path(__file__).resolve().parents[2]
# lane cases-one (2026-12-10): the one case file (tools/ops/conformance_cases.py `read_cases` / `documents`); was
# capi/tests/conformance.json and function_conformance.json
CASES = "capi/tests/conformance.d/case_index.cases"  # (the index; the reader reads its parts)
SCHEMA = REPO / "src" / "core" / "schema"  # under the import root src/ (2026-12-09)

#: parameters that repeat work (the score multiplies them)
ITERATION_PARAMS = frozenset((
    "n_estimators", "max_iter", "max_iters", "max_iterations", "epochs", "max_epochs", "n_epochs", "n_iter",
    "n_iter_no_change_max", "n_init", "steps", "n_steps", "num_steps", "max_steps", "population", "population_size",
    "popsize", "n_population", "iterations", "num_iterations", "n_iterations", "num_boost_round", "n_rounds",
    "boosting_rounds", "n_restarts_optimizer", "n_restarts", "n_draws", "draws", "tune", "n_tune", "chains",
    "n_chains", "n_particles", "n_bootstrap", "n_bootstraps", "n_resamples", "n_permutations", "n_repeats_sampling",
    "max_new_tokens", "n_generations", "generations", "maxiter", "max_evals", "n_trials", "n_sweeps", "sweeps",
    "burn_in", "n_burnin", "n_samples_mcmc", "num_samples", "num_warmup", "warmup"))
#: a sampler's draws: warmup and kept draws run one after the other, so they ADD into one factor (num_warmup 20 and
#: num_samples 20 are 40 iterations, not 400); every other iteration parameter multiplies
DRAW_PARAMS = frozenset(("num_samples", "num_warmup", "warmup", "tune", "n_tune", "draws", "n_draws", "burn_in",
                         "n_burnin", "n_samples_mcmc"))
#: parameters that repeat a fit over splits (the score multiplies them)
FOLD_PARAMS = frozenset(("cv", "n_splits", "folds", "n_folds", "n_repeats"))
#: parameters that size a model (reported, not multiplied: the arrays already carry the data's size)
SIZE_PARAMS = frozenset((
    "n_components", "n_neighbors", "hidden_layer_sizes", "hidden_size", "hidden_sizes", "hidden_dim", "hidden_dims",
    "hidden_channels", "d_model", "n_layers", "num_layers", "n_heads", "num_heads", "n_clusters", "n_bins",
    "max_depth", "num_leaves", "n_latent", "n_hidden", "vocab_size", "block_size", "context_length", "units"))
#: a solver's iteration CEILING (max_iter and its spellings): when its estimator or function also declares a stopping
#: rule (STOP_PARAMS), the default is a bound the 12-row fixtures stop far below, and capping it under convergence would
#: let a stop-rule fault arm escape; such a default is counted in the score (an upper bound) and listed in
#: "defaults_tol", but not flagged. The same holds for a ceiling a lane states explicitly (the portfolio CVaR cases'
#: max_iter 200000 beside eps_abs / eps_rel 1e-6: the ADMM stops on eps, which portfolio/sabotage/cvar_eps_gpu.patch
#: relies on)
CEILING_PARAMS = frozenset(("max_iter", "max_iters", "max_iterations", "maxiter", "max_steps"))
STOP_PARAMS = frozenset(("tol", "rtol", "ftol", "gtol", "xtol", "min_grad_norm", "n_iter_no_change",
                         "max_no_improvement", "convergence_iter", "early_stopping", "eps_abs", "eps_rel"))
#: the marker `schema_defaults` sets in a defaults dict whose entry declares a stopping rule
STOPPED = "__stopped__"
#: lane w1372: the marker under which `schema_defaults` holds a class's alias names, {alias: the parameter it stands for}
#: (the params' "aliases", tools/ops/gen_member_schema.py `check_aliases`). Every name a test gives is read as the
#: parameter it stands for (`aliases_of`, `Cost.value`'s callers), so one quantity given under one name is never
#: multiplied by its own default under another (GradientBoosting(n_estimators=8) was scored 8 x iterations' 1000)
ALIASES = "__aliases__"
#: the conformance skip kinds that leave an estimator with no lane (tools/ops/gen_verify_table.py SKIP_WHY)
WHOLE_SKIPS = frozenset(("c_pending", "unrouted", "spec", "nested", "own_smoke"))
#: function case columns a lane never takes its case from (tools/ops/gen_verify_table.py `function_lanes`)
FAST_ONLY = frozenset(("gpu_fast", "gpu_fast_cuda_hip"))
ON_GPU = frozenset(("gpu", "gpu_identical"))
#: lane w1352: a call that fits the state it runs on (module note "the fit is not the calls", FIT KEY)
FIT_METHOD = re.compile(r"^(?:fit|fit_\w+|partial_fit)$")
#: lane w1352: the words of a verify form that the FIT KEY leaves out: what names, describes or judges the test, its
#: digested call, its rider and twin words, and its calls (of which the key takes the part up to the last fit call)
FIT_KEY_DROPPED = frozenset(("lane", "name", "note", "old_case", "profile", "call", "expect", "expect_source", "batch",
                             "fit_of", "digest", "same_as", "cpu_rerun", "calls", "quick", "cost_allow"))
#: the words of one call the FIT KEY leaves out (module note FIT KEY)
FIT_KEY_CALL_DROPPED = frozenset(("digest", "expect", "tamper"))
#: the digits of a fit key that are kept (it is compared with the other tests' of one table)
FIT_KEY_DIGITS = 20


# ---- reading committed files

def _cases_module():
    """tools/ops/conformance_cases.py, loaded once by path (as tools/ops/gen_function_schema.py loads it)."""
    found = sys.modules.get("conformance_cases")
    if found is None:
        spec = importlib.util.spec_from_file_location("conformance_cases",
                                                      Path(__file__).resolve().parent / "conformance_cases.py")
        found = importlib.util.module_from_spec(spec)
        sys.modules["conformance_cases"] = found
        spec.loader.exec_module(found)
    return found


def read_documents(commit=None):
    """(member conformance document, function conformance document) of the case file at `commit` (git show), or of
    the working tree's committed copy when `commit` is None: conformance_cases.documents, the records the JSON files
    held (lane cases-one, 2026-12-10). A commit without a readable case file is read from the two JSON documents it
    still held (OLD_JSON; audit cases-one: --since an older commit keeps its exact lane comparison); a commit with
    neither gives two empty documents (every lane then counts as changed under --since)."""
    cc = _cases_module()
    if commit is None:
        return cc.documents(cc.read_cases_file(REPO / "src" / CASES))
    try:
        # (the parts, or the one file of a commit before the split: conformance_cases.cases_text_at)
        text = cc.cases_text_at(lambda rel: _show(commit, rel[len("src/"):]))
        if text is not None:
            return cc.documents(cc.read_cases(text))
    except (ValueError, UnicodeDecodeError):
        pass
    docs = []
    for rel in OLD_JSON:
        out = _show(commit, rel)
        try:
            docs.append(json.loads(out) if out is not None else {})
        except ValueError:
            docs.append({})
    return docs[0], docs[1]


#: the two JSON documents the case file replaced (removed by lane cases-one, 2026-12-10), read only from a commit that
#: predates the case file (`read_documents`)
OLD_JSON = ("capi/tests/conformance.json", "capi/tests/function_conformance.json")


def _show(commit, rel):
    """The bytes of `rel` at `commit` (git show), under src/ or, for a commit before the move under src/ (2026-12-09),
    at the repository root; None when neither exists."""
    for path in ("src/%s" % rel, rel):
        out = subprocess.run(["git", "-C", str(REPO), "show", "%s:%s" % (commit, path)], capture_output=True)
        if out.returncode == 0:
            return out.stdout
    return None


def _allow(entry, nested):
    """An entry's "cost_allow" reason (the entry's own key, else its verify form's), or ""."""
    reason = entry.get("cost_allow") if isinstance(entry, dict) else None
    if not reason and isinstance(nested, dict):
        reason = nested.get("cost_allow")
    return reason if isinstance(reason, str) and reason.strip() else ""


def schema_defaults(path):
    """One schema file's (family, {estimator name: {param: default}}, {function path: {param: default}},
    {lane id: cost_allow reason}). One unit of the parallel read. A lane's ALLOWANCE (lane fixtures-fast round 2) is
    "cost_allow": "<reason>" on the estimator or function entry, in its conformance_verify / conformance.verify form, or
    on a core/schema/verify_lanes.json lane: the reason a lane keeps an iteration count above the budget."""
    try:
        # (lane w705b: a function schema file's "shared" words written out)
        doc = function_schema_file.expand(json.loads(Path(path).read_text()))
    except (OSError, ValueError):
        return Path(path).stem, {}, {}, {}
    if not isinstance(doc, dict):
        return Path(path).stem, {}, {}, {}
    family = Path(path).stem
    allow = {}

    def params(entry):
        found, aliases = {}, {}
        for p in entry.get("params") or []:
            if not isinstance(p, dict) or not isinstance(p.get("name"), str):
                continue
            others = [a for a in p.get("aliases") or [] if isinstance(a, str)]
            aliases.update((a, p["name"]) for a in others)
            if "default" in p:
                found[p["name"]] = p["default"]
            if STOP_PARAMS & {p["name"], *others}:
                found[STOPPED] = True
        if aliases:
            found[ALIASES] = aliases
        return found

    estimators = {}
    for e in doc.get("estimators") or []:
        if isinstance(e, dict) and isinstance(e.get("name"), str):
            estimators[e["name"]] = params(e)
            reason = _allow(e, e.get("conformance_verify"))
            if reason:
                allow["estimator:" + e["name"]] = reason
    for x in doc.get("lanes") or []:
        if isinstance(x, dict) and isinstance(x.get("lane"), str) and _allow(x, None):
            # lane verify-in-core: a function lane of verify_lanes.json / verify_lanes.d is "function:<lane>"
            prefix = "function:" if "function" in x else "estimator:"
            allow[prefix + x["lane"]] = _allow(x, None)
            # audit w520-v1a: an owner's riders ("digests", tools/ops/gen_member_schema.py `_rider_lanes`) are lanes
            # of its fit, so its reason is theirs (a rider selected alone runs that fit whole)
            for item in x.get("digests") or []:
                if isinstance(item, dict) and isinstance(item.get("lane"), str):
                    allow[prefix + item["lane"]] = _allow(x, None)
    functions = {}
    module = doc.get("module") or ""
    if not isinstance(module, str):
        module = ""
    for f in doc.get("functions") or []:
        if isinstance(f, dict) and isinstance(f.get("name"), str):
            path = (module + "." if module else "") + f["name"]
            functions[path] = params(f)
            reason = _allow(f, (f.get("conformance") or {}).get("verify") if isinstance(f.get("conformance"), dict)
                            else None)
            if reason:
                allow["function:" + path] = reason
    return family, estimators, functions, allow


def aliases_of(defaults, name):
    """{alias: the parameter it stands for} of the class `name` ({name: (family, `schema_defaults`' params)}); {} for a
    class with none, or not known."""
    return (defaults.get(name) or ("", {}))[1].get(ALIASES) or {}


def load_defaults(workers):
    """({name: (family, {param: default})} of the estimators, the same of the functions, {lane id: cost_allow
    reason}) over every schema file, read in parallel."""
    paths = sorted(str(p) for p in list(SCHEMA.glob("*.json")) + list((SCHEMA / "functions").glob("*.json"))
                   + list((SCHEMA / "verify_lanes.d").glob("*.json")))  # lane verify-in-core: the lane fragments
    estimators, functions, allow = {}, {}, {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, min(workers, len(paths) or 1))) as pool:
        for family, est, fns, allowed in pool.map(schema_defaults, paths, chunksize=4):
            for name, d in est.items():
                estimators.setdefault(name, (family, d))
            for name, d in fns.items():
                functions.setdefault(name, ("functions/" + family, d))
            for lane, reason in allowed.items():
                allow.setdefault(lane, reason)
    return estimators, functions, allow


def table_facts(models=None):
    """{test id: (its unit, its owner's test id or "", how many of its leading calls the owner's run makes for it or -1)} from
    the verify index as the table holds it (tools/ops/
    verify_data.py: each test's table and its rider owner, the owners tools/ops/gen_verify_table.py derived among
    them); {} when the index does not read (a test's rider word is then its source's "fit_of", and it has no unit).
    Lane w1352: the index, because it is what the run reads (core/core_verify.mojo `verify_lane_owner`)."""
    import verify_data as VD  # tools/ops (stdlib only)
    try:
        ix = VD.index(VD.MODELS if models is None else Path(models))
    except VD.DataError:
        return {}

    def test_id(k):
        return ("estimator:" if k < ix["estimators"] else "function:") + ix["names"][k]
    out = {}
    for k, (t, _at) in enumerate(ix["places"]):
        owner = ix["owners"][k]
        unit = ix["tables"][t] if 0 <= t < len(ix["tables"]) else ""
        out[test_id(k)] = (unit, test_id(owner) if 0 <= owner < len(ix["names"]) else "",
                           ix["shared_calls"][k] if ix.get("shared_calls") is not None else -1)
    return out


# ---- the lanes the table writes (the selection rules of tools/ops/gen_verify_table.py)

def estimator_lane_specs(conformance):
    """[(lane id, kind "estimator", spec)] in table order."""
    out = []
    for entry in conformance.get("estimators") or []:
        v = entry.get("verify")
        if v is not None:
            out.append(("estimator:" + entry["name"], "estimator", {"name": entry["name"], "verify": v}))
            continue
        if entry.get("skip") in WHOLE_SKIPS or not entry.get("digest"):
            continue
        out.append(("estimator:" + entry["name"], "estimator", {"name": entry["name"], "generic": entry}))
    for entry in conformance.get("verify_lanes") or []:
        if "function" in entry:
            # lane verify-in-core: a function lane of verify_lanes.json / verify_lanes.d (the function's own case form)
            if entry.get("verify"):
                out.append(("function:" + entry["name"], "function", {
                    "name": entry["function"], "form": "verify", "case": entry["verify"],
                    "fit_of": entry.get("fit_of") or ""}))
            else:
                out.append(("function:" + entry["name"], "function", {
                    "name": entry["function"], "form": "case",
                    "case": {"values": entry.get("values") or [], "arrays": entry.get("arrays") or []},
                    "fit_of": entry.get("fit_of") or ""}))
            continue
        out.append(("estimator:" + entry["name"], "estimator", {"name": entry["name"], "verify": entry["verify"],
                                                               "lane_file": True}))
    return out


def function_lane_specs(function_conformance):
    """[(lane id, kind "function", spec)]: the case the table takes (a plain succeeding case, then the function's
    verify, then an estimator case; CPU columns first, then a GPU column's)."""
    out = []
    for fc in function_conformance.get("functions") or []:
        if fc.get("skip"):
            continue
        chosen = None
        for gpu in (False, True):
            for c in fc.get("cases") or []:
                col = c.get("column", "any")
                if c.get("refusal") or col in FAST_ONLY or (col in ON_GPU) != gpu:
                    continue
                if any(v.get("key") == "device" for v in c.get("values") or []):
                    continue
                chosen = ("case", c)
                break
            if chosen is None and fc.get("verify") and (fc["verify"].get("column", "any") in ON_GPU) == gpu:
                chosen = ("verify", fc["verify"])
            if chosen is None:
                for c in fc.get("estimator_cases") or []:
                    col = c.get("column", "any")
                    if col not in FAST_ONLY and (col in ON_GPU) == gpu:
                        chosen = ("estimator", c)
                        break
            if chosen is not None:
                break
        if chosen is not None:
            out.append(("function:" + fc["function"], "function", {"name": fc["function"], "form": chosen[0],
                                                                  "case": chosen[1]}))
    return out


# ---- one lane's cost

def _product(shape):
    n = 1
    for e in shape:
        n *= int(e)
    return n


def session_function(call):
    """The path a call of a Session runs as a node (tools/ops/gen_verify_table.py `session_node`): its value "function";
    "" for any other call."""
    if call.get("method") != "function":
        return ""
    for v in call.get("values") or []:
        if isinstance(v, dict) and v.get("key") == "function" and isinstance(v.get("text"), str):
            return v["text"]
    return ""


class Cost:
    """What one lane declares, gathered while walking it."""

    def __init__(self, literal_bytes):
        self.arrays = []        # (where, "rows x cols" text, elements)
        self.iterations = {}    # param -> value (the largest seen)
        self.folds = {}
        self.sizes = {}
        self.calls = 0
        self.grid = 1
        self.literals = []      # (where, bytes)
        self.literal_limit = literal_bytes
        self.given = set()      # iteration params given explicitly
        self.tol_bounded = []   # (param, default): a stopped solver's ceiling left at its default (not flagged)
        # lane w1352 (module note THE CORRECTIONS): the fit apart from the calls
        self.fit_elements = 0   # the elements of the arrays a fit reads (the fixture, a fitted make's, a fit call's)
        self.fit_calls = 0      # the calls that fit (FIT_METHOD)
        self.parts = []         # one per other call: {"elements", "iterations", "folds", "given", "kind", "name"}
        self.direct = {}        # iteration param -> value stated for the test or its fit (`value` on this object)
        self.from_calls = {}    # iteration param -> value stated by a call that does not fit (`take`)

    def array(self, where, a, fixtures=None, fixture=None):
        if not isinstance(a, dict) or a.get("absent") is True:
            return
        if a.get("fill") in ("ramp", "nn3_ramp") or "shape" in a and "data" not in a and "values" not in a \
                and "from" not in a:
            shape = [int(e) for e in a.get("shape") or []]
            self.arrays.append((where, "x".join(str(e) for e in shape) + " (filled)", _product(shape)))
            return
        if "from" in a:
            fx = (fixtures or {}).get(fixture) or {}
            which = a["from"]
            n = (int(fx.get("rows", 0)) * int(fx.get("cols", 0)) if which == "x"
                 else len(fx.get("y") or []) if which == "y" else len(fx.get("y_codes") or []))
            if "shape" in a:
                n = _product(a["shape"])
            self.arrays.append((where, "fixture %s" % which, n))
            return
        data = a.get("data", a.get("values"))
        if "shape" in a:
            shape = [int(e) for e in a["shape"]]
            n = _product(shape)
            text = "x".join(str(e) for e in shape)
        elif a.get("rows") is not None:
            n = int(a["rows"]) * (int(a["cols"]) if a.get("cols") else 1)
            text = "%dx%d" % (int(a["rows"]), int(a.get("cols") or 1))
        else:
            n = len(data) if isinstance(data, list) else 0
            text = str(n)
        self.arrays.append((where, text, n))
        self.literal(where, data)

    def literal(self, where, data):
        if isinstance(data, list) and data:
            size = len(json.dumps(data))
            if size > self.literal_limit:
                self.literals.append((where, size))

    def value(self, where, name, value, explicit=True):
        """One named value (a construct value, a keyword, a case value)."""
        if isinstance(value, bool) or name is None:
            return
        if isinstance(value, dict) and "array" in value and set(value) <= {"array", "dtype"}:
            value = value["array"]  # (lane w560-array-params: a shaped value, any rank, its own dtype)
        # (audit w560a: a plain nested list of rank 3 or more too, the one verify form of a float64 array)
        while isinstance(value, list) and value and isinstance(value[0], list) and value[0] \
                and isinstance(value[0][0], list):
            value = [row for block in value for row in block]  # rank 3 or more: its rows, for the count
        if isinstance(value, dict) and set(value) == {"zeros"} and isinstance(value["zeros"], int):
            # lane fault-arms (2026-12-09): a zero vector built at run time: its size counts, no literal is held
            self.arrays.append((where + " " + name, str(value["zeros"]), value["zeros"]))
            return
        if isinstance(value, list) and value and all(isinstance(r, list) for r in value):
            n = sum(len(r) for r in value)
            self.arrays.append((where + " " + name, "%dx%d" % (len(value), len(value[0])), n))
            self.literal(where + " " + name, value)
            return
        if isinstance(value, list) and len(value) > 64:
            self.arrays.append((where + " " + name, str(len(value)), len(value)))
            self.literal(where + " " + name, value)
            return
        if name in SIZE_PARAMS:
            self.sizes[name] = value
        number = value if isinstance(value, (int, float)) else None
        if number is None or number <= 0:
            # a STATED 0 (or less) is stated: nothing iterates, and the schema default is not what runs (bootstrap's
            # n_resamples=0 re-interval read as the default 9999 until 2026-12-24)
            if number is not None and explicit and name in ITERATION_PARAMS:
                self.given.add(name)
            return
        if name in ITERATION_PARAMS:
            self.iterations[name] = max(int(number), self.iterations.get(name, 0))
            self.direct[name] = max(int(number), self.direct.get(name, 0))
            if explicit:
                self.given.add(name)
        elif name in FOLD_PARAMS and float(number) == int(number) and number >= 2:
            self.folds[name] = max(int(number), self.folds.get(name, 0))

    def fit_iterations(self):
        """Lane w1352: the iteration counts of the test's FIT: what its construction, fit keywords, makes and fit calls
        state, and the schema defaults `defaults_for` added; a count only a call that does not fit states is that
        call's (its part's), not the fit's."""
        out = dict(self.direct)
        for p, n in self.iterations.items():
            if p not in self.direct and p not in self.from_calls:
                out[p] = n
        return out

    def construct_list(self, where, items, aliases=None):
        """The resolved construct form [{"param", "kind", "value"}] (or a {name: value} keywords dict). `aliases`: the
        constructed class's (`aliases_of`), each name read as the parameter it stands for."""
        aliases = aliases or {}
        if isinstance(items, dict):
            for name, value in items.items():
                self.value(where, aliases.get(name, name), value)
            return
        for c in items or []:
            if isinstance(c, dict):
                name = c.get("param", c.get("key"))
                self.value(where, aliases.get(name, name), c.get("value"))

    def grid_list(self, grid, classes, defaults):
        """Lane w1372: a search's candidates [{"key", "values"}]. An iteration count searched over is GIVEN (the
        largest candidate), so the class's default is not what runs; "<step>__<name>" is the step's parameter, and an
        alias is read by each of the test's `classes` that has it."""
        for g in grid or []:
            self.grid *= max(1, len(g.get("values") or []))
            name = str(g.get("key") or "").rsplit("__", 1)[-1]
            numbers = [v.get("value") if isinstance(v, dict) else v for v in g.get("values") or []]
            numbers = [v for v in numbers if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if numbers:
                known = {aliases_of(defaults, c)[name] for c in classes if name in aliases_of(defaults, c)}
                if not known or any(name in (defaults.get(c) or ("", {}))[1] for c in classes):
                    known.add(name)
                for param in sorted(known & ITERATION_PARAMS):
                    self.value("grid", param, max(numbers))

    def case_values(self, where, values, aliases=None):
        """Function case values [{"key", "kind", "integer" | "number" | "tuple" | ...}]; `aliases` as
        `construct_list`'s."""
        aliases = aliases or {}
        for v in values or []:
            if not isinstance(v, dict) or "ref" in v:
                continue
            kind = v.get("kind")
            value = (v.get("integer") if kind == "int" else v.get("number") if kind == "float"
                     else v.get("tuple") if kind == "numbers" else v.get("integers") if kind == "integers" else None)
            if value is not None:
                self.value(where, aliases.get(v.get("key"), v.get("key")), value)

    def fit_arrays(self, start):
        """The arrays appended since `start` are read by a fit (lane w1352)."""
        self.fit_elements += sum(n for _w, _t, n in self.arrays[start:])

    def take(self, own, fit):
        """Another Cost's words into this one, as if they had been walked here (a call's own values: `calls_list`).
        `fit`: the call fits, so its iteration counts are the fit's (`fit_iterations`); else they are that call's."""
        for p, v in own.iterations.items():
            self.iterations[p] = max(v, self.iterations.get(p, 0))
            held = self.direct if fit else self.from_calls
            held[p] = max(v, held.get(p, 0))
        for p, v in own.folds.items():
            self.folds[p] = max(v, self.folds.get(p, 0))
        self.sizes.update(own.sizes)
        self.given |= own.given
        self.arrays += own.arrays
        self.literals += own.literals

    def calls_list(self, where, calls, fixtures, fixture, defaults=None, own_class="", made=()):
        """A test's calls. Lane w1372: a call that makes a state, or sets a state's parameters, reads its names as that
        class's (`aliases_of` over `defaults`; the state is the test's own, of `own_class`, or make k, of `made[k]`),
        and a count set by set_params is the next fit's, not the call's. Each call's own values and keywords are walked
        apart (lane w1352: a call's iteration count is that call's, and a fit call's is the fit's), then joined to the
        test's, so the test's own row says what it said; a call that fits (FIT_METHOD) adds its arrays to the fit's,
        any other call is one part of the test's work, with the function or class it runs (whose schema defaults
        `score_lane` reads for it)."""
        for k, call in enumerate(calls or []):
            if not isinstance(call, dict):
                continue
            self.calls += 1
            w = "%s call %d %s" % (where, k, call.get("method", ""))
            start = len(self.arrays)
            own = Cost(self.literal_limit)
            sets = call.get("method") == "set_params"
            cls = call.get("make") or ""
            if sets:
                on = call.get("on", -1)
                cls = own_class if on == -1 else made[on] if isinstance(on, int) and 0 <= on < len(made) else ""
            aliases = aliases_of(defaults or {}, cls)
            own.case_values(w, call.get("values"), aliases)
            own.construct_list(w, call.get("keywords") or {}, aliases)
            fits = bool(FIT_METHOD.match(str(call.get("method") or "")))
            self.take(own, fits or sets)
            for a in call.get("arrays") or []:
                self.array(w, a, fixtures, fixture)
            if fits:
                self.fit_calls += 1
                self.fit_arrays(start)
                continue
            kind, name = "", ""
            if isinstance(call.get("function"), str) and call["function"]:
                kind, name = "function", call["function"]
            elif isinstance(call.get("make"), str) and call["make"]:
                kind, name = "class", call["make"]
            elif session_function(call):
                kind, name = "function", session_function(call)
            self.parts.append({"elements": sum(n for _w, _t, n in self.arrays[start:]),
                               "iterations": {} if sets else dict(own.iterations),
                               "folds": {} if sets else dict(own.folds), "given": set(own.given),
                               "kind": kind, "name": name})


def defaults_for(cost, name, defaults, budget):
    """The iteration parameters `name` leaves at its schema defaults: counted in the product; [(param, default)] of
    those above the budget (the "default" flag), a stopped solver's ceiling (CEILING_PARAMS with a STOP_PARAMS rule)
    in `cost.tol_bounded` instead."""
    large = []
    if not defaults:
        return large
    for param, default in defaults.items():
        if param in cost.given or isinstance(default, bool) or not isinstance(default, (int, float)):
            continue
        if param in ITERATION_PARAMS and default > 0:
            cost.iterations[param] = max(int(default), cost.iterations.get(param, 0))
            if default > budget and param in CEILING_PARAMS and defaults.get(STOPPED):
                cost.tol_bounded.append((param, default))
            elif default > budget:
                large.append((param, default))
        elif param in FOLD_PARAMS and default >= 2 and param not in cost.folds and float(default) == int(default):
            cost.folds[param] = int(default)
    if defaults.get(STOPPED):
        # a ceiling the lane states itself, beside a stopping rule: bounded by the rule as a default one is
        known = {p for p, _x in cost.tol_bounded}
        for param in sorted(CEILING_PARAMS & cost.given):
            if cost.iterations.get(param, 0) > budget and param not in known:
                cost.tol_bounded.append((param, cost.iterations[param]))
    return large


def iteration_product(iterations, skip=()):
    """The iteration factor of `iterations` ({param: count}) without the params in `skip`: a sampler's DRAW_PARAMS
    add into one factor, every other parameter multiplies."""
    draws = sum(v for p, v in iterations.items() if p in DRAW_PARAMS and p not in skip)
    rest = _product(v for p, v in iterations.items() if p not in DRAW_PARAMS and p not in skip)
    return rest * (draws if draws else 1)


def part_schema(part, est_defaults, fn_defaults):
    """The schema defaults of the function or class one call's part runs; {} for a method of a state."""
    found = (fn_defaults if part["kind"] == "function" else est_defaults if part["kind"] == "class" else {}).get(
        part["name"])
    return found[1] if found else {}


def part_defaults(part, est_defaults, fn_defaults):
    """Lane w1352: the iterations and folds of one call's part with the schema defaults of the function or class the
    call runs, for the parameters the call does not give (module note "what a call runs"). ({param: count}, folds)."""
    iterations, folds = dict(part["iterations"]), dict(part["folds"])
    for param, default in part_schema(part, est_defaults, fn_defaults).items():
        if param in part["given"] or isinstance(default, bool) or not isinstance(default, (int, float)):
            continue
        if param in ITERATION_PARAMS and default > 0 and param not in iterations:
            iterations[param] = int(default)
        elif param in FOLD_PARAMS and default >= 2 and param not in folds and float(default) == int(default):
            folds[param] = int(default)
    return iterations, _product(folds.values()) if folds else 1


def fit_key(kind, spec):
    """Lane w1352, module note FIT KEY: the digest of everything a test's fit depends on, "" for a test that fits
    nothing itself (a function's call, a state made and called but never fitted)."""
    if kind == "estimator" and "generic" in spec:
        e = spec["generic"]
        part = {"form": "generic", "name": spec["name"], "fixture": e.get("fixture", "shared"),
                "construct": e.get("construct"), "fit_keywords": e.get("fit_keywords"), "fit_form": e.get("fit_form"),
                "before_fit": e.get("before_fit")}
    elif kind == "estimator":
        v = spec["verify"]
        calls = [c for c in v.get("calls") or []]
        last = max((k for k, c in enumerate(calls)
                    if isinstance(c, dict) and FIT_METHOD.match(str(c.get("method") or ""))), default=-1)
        fitted = (bool(v.get("fit_method", "fit")) or last >= 0
                  or any(isinstance(m, dict) and m.get("fit_arrays") for m in v.get("makes") or []))
        if not fitted:
            return ""
        part = {k: x for k, x in v.items() if k not in FIT_KEY_DROPPED}
        part["calls"] = [{k: x for k, x in c.items() if k not in FIT_KEY_CALL_DROPPED} if isinstance(c, dict) else c
                         for c in calls[:last + 1]]
        # a test file's test and a conformance entry's own form hand y over by two rules: never one key
        part["form"] = "file" if spec.get("lane_file") else "own:" + str(spec["name"])
    else:
        c = spec.get("case") or {}
        if spec.get("form") == "verify":
            makes = [m for m in c.get("makes") or [] if isinstance(m, dict) and m.get("fit_arrays")]
            if not makes:
                return ""
            part = {"form": "function", "makes": c.get("makes")}
        elif spec.get("form") == "estimator" and c.get("prefit"):
            part = {"form": "function-estimator", "make": c.get("make"), "prefit": c.get("prefit")}
        else:
            return ""
    text = json.dumps(part, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:FIT_KEY_DIGITS]


def _own_call(cost, ctx, case, name):
    """Lane w1352: a function test's own call of its function `name` (the case's values and arrays) as one part of the
    test's work, its words joined to the test's as before."""
    start = len(cost.arrays)
    own = Cost(ctx["literal_bytes"])
    own.case_values("", case.get("values"))
    cost.take(own, False)
    for a in case.get("arrays") or []:
        cost.array("arrays", a)
    cost.parts.append({"elements": sum(n for _w, _t, n in cost.arrays[start:]), "iterations": dict(own.iterations),
                       "folds": dict(own.folds), "given": set(own.given), "kind": "function", "name": name})


def score_lane(unit):
    """One lane's row (a dict). `unit` is (lane id, kind, spec, context): the parallel scoring's unit."""
    lane_id, kind, spec, ctx = unit
    cost = Cost(ctx["literal_bytes"])
    fixtures = ctx["fixtures"]
    est_defaults, fn_defaults = ctx["est_defaults"], ctx["fn_defaults"]
    family = ""
    default_large = []
    made = []
    fits = 0          # lane w1352: the fits this test runs itself (module note "how many fits")
    constructions = 1 if kind == "estimator" else 0
    rider_word = ""
    if kind == "estimator":
        if "generic" in spec:
            e = spec["generic"]
            fixture = e.get("fixture", "shared")
            fx = fixtures.get(fixture) or {}
            cost.arrays.append(("fixture " + fixture, "%dx%d" % (fx.get("rows", 0), fx.get("cols", 0)),
                                int(fx.get("rows", 0)) * int(fx.get("cols", 0)) + len(fx.get("y") or [])))
            cost.fit_arrays(0)
            fits = 1
            estimator = spec["name"]
            cost.construct_list("construct", e.get("construct"), aliases_of(est_defaults, estimator))
            cost.construct_list("fit", e.get("fit_keywords"))
            cost.calls = 1
        else:
            v = spec["verify"]
            rider_word = v.get("fit_of") or ""
            fixture = v.get("fixture", "shared")
            fx = fixtures.get(fixture) or {}
            if v.get("fit_method", "fit") or v.get("calls"):
                cost.arrays.append(("fixture " + fixture, "%dx%d" % (fx.get("rows", 0), fx.get("cols", 0)),
                                    int(fx.get("rows", 0)) * int(fx.get("cols", 0)) + len(fx.get("y") or [])))
                if v.get("fit_method", "fit"):
                    cost.fit_arrays(0)  # (the fixture is read by the test's own fit, not only by its calls)
                    fits += 1
            estimator = v.get("estimator") or spec["name"]
            made_classes = [mk.get("estimator") or mk.get("state") or "" for mk in v.get("makes") or []]
            for k, mk in enumerate(v.get("makes") or []):
                constructions += 1
                cost.construct_list("make %d" % k, mk.get("construct"), aliases_of(est_defaults, made_classes[k]))
                start = len(cost.arrays)
                for a in mk.get("fit_arrays") or []:
                    cost.array("make %d fit" % k, a)
                if mk.get("fit_arrays"):
                    cost.fit_arrays(start)
                    fits += 1
                if mk.get("estimator"):
                    made.append(mk["estimator"])
            cost.construct_list("construct", v.get("construct"), aliases_of(est_defaults, estimator))
            cost.construct_list("fit", v.get("fit_keywords"))
            for grid in [v.get("grid")] + [mk.get("grid") for mk in v.get("makes") or []]:
                cost.grid_list(grid, [estimator] + made_classes, est_defaults)
            call = v.get("call")
            if call:
                cost.calls += 1
                own = Cost(ctx["literal_bytes"])
                own.construct_list("call", call.get("keywords"))
                cost.take(own, False)
                cost.parts.append({"elements": int(fx.get("rows", 0)) * int(fx.get("cols", 0)),
                                   "iterations": dict(own.iterations), "folds": dict(own.folds),
                                   "given": set(own.given), "kind": "", "name": ""})
            cost.calls_list("", v.get("calls"), fixtures, fixture, est_defaults, estimator, made_classes)
            fits += cost.fit_calls
            fo = v.get("fit_output") or {}
            start = len(cost.arrays)
            for a in fo.get("arrays") or []:
                cost.array("fit_output", a)
            if fo.get("arrays"):
                # the fit on the test's OWN arrays (core/verify_run.mojo `_own_fit_digest`): it is the test's one fit,
                # in the place of the fixture fit counted above, not a second one
                if v.get("fit_method", "fit"):
                    cost.fit_elements -= cost.arrays[0][2]
                else:
                    fits += 1
                cost.fit_arrays(start)
            peer = v.get("peer") or {}
            cost.construct_list("peer", peer.get("construct"), aliases_of(est_defaults, peer.get("estimator")))
            if v.get("cpu_rerun") and fits:
                fits += 1  # THE CPU ROUTE RERUN (core VerifyLane.cpu_rerun_*): the test's fit once more, on the CPU
            if not cost.calls:
                cost.calls = 1
        family, d = est_defaults.get(estimator, ("", {}))
        default_large += defaults_for(cost, estimator, d, ctx["iterations"])
        for m in made:
            default_large += [(m + "." + p, x) for p, x in defaults_for(cost, m, est_defaults.get(m, ("", {}))[1],
                                                                       ctx["iterations"])]
    else:
        form, c = spec["form"], spec["case"]
        name = spec["name"]
        rider_word = spec.get("fit_of") or ""
        if form == "case":
            cost.case_values("", c.get("values"))
            for a in c.get("arrays") or []:
                cost.array("arrays", a)
            cost.calls = 1
        elif form == "verify":
            made_classes = [mk.get("estimator") or "" for mk in c.get("makes") or []]
            for k, mk in enumerate(c.get("makes") or []):
                constructions += 1
                cost.construct_list("make %d" % k, mk.get("construct"), aliases_of(est_defaults, made_classes[k]))
                start = len(cost.arrays)
                for a in mk.get("fit_arrays") or []:
                    cost.array("make %d fit" % k, a)
                if mk.get("fit_arrays"):
                    cost.fit_arrays(start)
                    fits += 1
                if mk.get("estimator"):
                    made.append(mk["estimator"])
            cost.calls_list("", c.get("calls"), fixtures, None, est_defaults, "", made_classes)
            cost.calls_list("after", c.get("after"), fixtures, None, est_defaults)
            fits += cost.fit_calls
            _own_call(cost, ctx, c, name)
            cost.calls += 1
        else:
            mk = c.get("make") or {}
            constructions += 1
            cost.construct_list("make", mk.get("construct"), aliases_of(est_defaults, mk.get("estimator")))
            start = len(cost.arrays)
            for a in c.get("prefit") or []:
                cost.array("prefit", a)
            if c.get("prefit"):
                cost.fit_arrays(start)
                fits += 1
            _own_call(cost, ctx, c, name)
            cost.calls = 1
            if mk.get("estimator"):
                made.append(mk["estimator"])
        family, d = fn_defaults.get(name, ("functions/" + name.split(".", 1)[0], {}))
        before = set(cost.iterations)
        default_large += defaults_for(cost, name, d, ctx["iterations"])
        for p in set(cost.iterations) - before:
            # lane w1352: the function's own defaults are its call's (its part reads them: `part_defaults`), never
            # the count of a fit one of its makes runs
            cost.from_calls[p] = cost.iterations[p]
        for m in made:
            default_large += [(m + "." + p, x) for p, x in defaults_for(cost, m, est_defaults.get(m, ("", {}))[1],
                                                                       ctx["iterations"])]
    elements = sum(n for _w, _t, n in cost.arrays)
    iterations = iteration_product(cost.iterations)
    folds = _product(cost.folds.values()) if cost.folds else 1
    score = max(elements, 1) * iterations * folds * cost.grid
    # lane w1352 (module note THE CORRECTIONS): the work a run is expected to pay. THE FIT: what a fit reads x the
    # iterations the test's construction and fit state (a call's own counts are that call's: taken out here) x folds
    # x grid, once per fit the test runs itself, none for a rider. EACH OTHER CALL: its own arrays x its own counts,
    # with the schema defaults of the function or class it runs. A function test's one call is the whole of it.
    table = (ctx.get("table") or {}).get(lane_id)
    rider_of = table[1] if table is not None else ("%s:%s" % (lane_id.split(":", 1)[0], rider_word) if rider_word
                                                   else "")
    part_work = []
    for part in cost.parts:
        part_iterations, part_folds = part_defaults(part, est_defaults, fn_defaults)
        part_work.append(max(part["elements"], 1) * iteration_product(part_iterations) * part_folds)
    call_work = sum(part_work)
    shared = table[2] if table is not None and len(table) > 2 else -1
    launches = constructions + fits + cost.calls
    if kind == "function" and spec.get("form") == "case":
        # the function's one call: everything it declares, its own schema defaults among them (`defaults_for` above)
        fit_work, call_work = 0, max(elements, 1) * iterations * folds
    elif rider_of and shared >= 0:
        # lane w1429: a rider of a shared prefix runs its calls after the `shared` ones, none of which fits (so each is one
        # part), on its owner's state
        launches = len(spec["verify"].get("calls") or []) - shared
        fit_work, fits = 0, 0
        call_work = sum(part_work[len(part_work) - launches:]) if launches else 0
    elif rider_of:
        # a rider of a plain owner runs its one call on the owner's fit; a rider of a multi-call owner, and a function's
        # rider, read what the owner's run already made (core/verify_run.mojo `_calls_digest`, `_function_riders`)
        plain = kind == "estimator" and "verify" in spec and bool(spec["verify"].get("call")) \
            and not spec["verify"].get("calls")
        fit_work, fits = 0, 0
        launches = 1 if plain else 0
        if not plain:
            call_work = 0
    else:
        fit_work = fits * max(cost.fit_elements, 1) * iteration_product(cost.fit_iterations()) * folds * cost.grid
    work = fit_work + call_work
    flags = []
    if elements > ctx["elements"]:
        flags.append("elements")
    # lane w1372: the budget is asked of each place that iterates, not of the product over the test: a fit's rounds and a
    # later call's draws run one after the other. A call's stated ceiling beside that function's or class's stopping
    # rule is bounded by the rule, as the test's own is (`defaults_for`)
    bounded = {p for p, _x in cost.tol_bounded}
    if kind == "function" and spec.get("form") == "case":
        places = [iteration_product(cost.iterations, bounded)]
    else:
        places = [iteration_product(cost.fit_iterations(), bounded)]
        for part in cost.parts:
            counts = part["iterations"]
            if kind == "function" and part is cost.parts[-1]:
                counts = part_defaults(part, est_defaults, fn_defaults)[0]  # the test's own function, its defaults too
            stopped = part_schema(part, est_defaults, fn_defaults).get(STOPPED)
            places.append(iteration_product(counts, bounded | CEILING_PARAMS if stopped else bounded))
    if max(places) > ctx["iterations"]:
        flags.append("iterations")
    if cost.literals:
        flags.append("literal")
    if default_large:
        flags.append("default")
    # lane fixtures-fast round 2: a lane whose schema entry says why it keeps its count ("cost_allow") is listed with
    # its reason, not flagged
    allowed = (ctx.get("allow") or {}).get(lane_id, "")
    allowed_flags = []
    if flags and allowed:
        allowed_flags, flags = flags, []
    return {"lane": lane_id, "family": family, "arrays": [[w, t, n] for w, t, n in cost.arrays],
            "allowed": allowed if allowed_flags else "", "allowed_flags": allowed_flags,
            "elements": elements, "iterations": dict(sorted(cost.iterations.items())), "iteration_product": iterations,
            "folds": folds, "grid": cost.grid, "sizes": {k: cost.sizes[k] for k in sorted(cost.sizes)},
            "calls": cost.calls, "score": score, "literals": [[w, n] for w, n in cost.literals],
            "defaults_large": [[p, x] for p, x in default_large],
            "defaults_tol": [[p, x] for p, x in cost.tol_bounded], "flags": flags,
            # lane w1352
            "unit": table[0] if table is not None else "", "rider_of": rider_of, "fits": fits,
            "fit_key": "" if rider_of else fit_key(kind, spec), "fit_elements": cost.fit_elements,
            "launches": launches, "work": work}


# ---- --since

def changed_lanes(specs_now, commit):
    """The lane ids whose spec differs from (or is missing at) `commit`."""
    member, function = read_documents(commit)
    then = estimator_lane_specs(member) + function_lane_specs(function)
    old = {lane: json.dumps(spec, sort_keys=True) for lane, _k, spec in then}
    return {lane for lane, _k, spec in specs_now if old.get(lane) != json.dumps(spec, sort_keys=True)}


def rows_for(conformance, function_conformance, est_defaults, fn_defaults, args, workers, only=None, allow=None,
             table=None):
    """Every selected lane's row, scored across `workers` processes, in table order. `table`: `table_facts` (each
    test's unit and rider owner as the index holds them; None: a test's source says its rider word)."""
    specs = estimator_lane_specs(conformance) + function_lane_specs(function_conformance)
    if only is not None:
        specs = [s for s in specs if s[0] in only]
    ctx = {"fixtures": conformance.get("fixtures") or {}, "est_defaults": est_defaults, "fn_defaults": fn_defaults,
           "elements": args.elements, "iterations": args.iterations, "literal_bytes": args.literal_bytes,
           "allow": allow or {}, "table": table or {}}
    units = [(lane, kind, spec, ctx) for lane, kind, spec in specs]
    if workers <= 1 or len(units) < 2:
        return [score_lane(u) for u in units]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(score_lane, units, chunksize=max(1, len(units) // (workers * 4))))


def summary(rows):
    flagged = [r for r in rows if r["flags"]]
    counts = {f: sum(1 for r in rows if f in r["flags"]) for f in ("elements", "iterations", "literal", "default")}
    top = max(rows, key=lambda r: r["score"]) if rows else None
    tol = sum(1 for r in rows if r.get("defaults_tol"))
    allowed = sum(1 for r in rows if r.get("allowed"))
    return ("verify_fixture_cost: %d lanes, %d flagged (elements %d, iterations %d, literal %d, default %d), "
            "%d allowed by cost_allow, %d with a stopped solver's ceiling%s") % (
        len(rows), len(flagged), counts["elements"], counts["iterations"], counts["literal"], counts["default"],
        allowed, tol,
        ", costliest %s score %d" % (top["lane"], top["score"]) if top else "")


def row_line(r):
    arrays = "; ".join("%s %s" % (w.strip() or "-", t) for w, t, _n in r["arrays"][:4])
    return "%-60s %-22s elements %6d iter %-28s folds %d grid %d calls %2d score %d %s [%s]" % (
        r["lane"], r["family"], r["elements"], ",".join("%s=%d" % kv for kv in r["iterations"].items()) or "-",
        r["folds"], r["grid"], r["calls"], r["score"], ",".join(r["flags"]) or "ok", arrays)


# ---- lane w1352: the fits, per unit, and what a column's times say of the estimate

def fit_counts(rows):
    """{"tests", "fitting" (tests that run a fit themselves), "riders", "distinct" (distinct fit keys among the
    fitting tests), "repeated" (fitting - distinct: fits of something another test of the same rows already fits),
    "fits" (fit runs in all), "launches", "work"} of `rows`."""
    fitting = [r for r in rows if r.get("fit_key")]
    distinct = len({r["fit_key"] for r in fitting})
    return {"tests": len(rows), "fitting": len(fitting), "riders": sum(1 for r in rows if r.get("rider_of")),
            "distinct": distinct, "repeated": len(fitting) - distinct, "fits": sum(r.get("fits", 0) for r in rows),
            "launches": sum(r.get("launches", 0) for r in rows), "work": sum(r.get("work", 0) for r in rows)}


def calibrate(rows, times):
    """(ms per launch, ms per unit of work, the tests used) measured from a column's `times` ({test id: ms}); None
    with fewer than four timed tests that run on their own (module note CALIBRATION)."""
    timed = sorted(((r["work"], r["launches"], times[r["lane"]]) for r in rows
                    if r["lane"] in times and not r.get("rider_of") and r.get("launches", 0) > 0),
                   key=lambda x: x[0])
    if len(timed) < 4:
        return None
    half = len(timed) // 2
    per_launch = statistics.median(ms / launches for _work, launches, ms in timed[:half])
    rest = [max(ms - per_launch * launches, 0.0) / work for work, launches, ms in timed[half:] if work > 0]
    per_work = statistics.median(rest) if rest else 0.0
    return per_launch, per_work, len(timed)


def estimate_ms(r, rates):
    """A test's estimated milliseconds from its launches and work at the measured rates."""
    return r.get("launches", 0) * rates[0] + r.get("work", 0) * rates[1]


def unit_lines(rows, rates=None, top=20):
    """The report per unit (module note --units): one line a unit, the whole table's, then the `top` costliest tests,
    by estimated seconds when a column's rates are given, else by work."""
    by_unit = {}
    for r in rows:
        by_unit.setdefault(r.get("unit") or r.get("family") or "-", []).append(r)
    out = ["%-16s %6s %7s %6s %8s %8s %6s %9s %14s %9s" % ("unit", "tests", "fitting", "riders", "distinct",
                                                           "repeated", "fits", "launches", "work", "est_s")]

    def line(name, some):
        c = fit_counts(some)
        seconds = "%9.1f" % (sum(estimate_ms(r, rates) for r in some) / 1000.0) if rates else "%9s" % "-"
        return "%-16s %6d %7d %6d %8d %8d %6d %9d %14d %s" % (
            name, c["tests"], c["fitting"], c["riders"], c["distinct"], c["repeated"], c["fits"], c["launches"],
            c["work"], seconds)
    out += [line(name, by_unit[name]) for name in sorted(by_unit)]
    out.append(line("ALL", rows))
    out.append("(distinct and repeated are counted inside each unit; ALL counts them over the whole table)")

    def cost_of(r):
        return estimate_ms(r, rates) if rates else r.get("work", 0)
    out.append("the %d costliest tests by %s:" % (min(top, len(rows)), "estimated ms" if rates else "work"))
    for r in sorted(rows, key=lambda r: -cost_of(r))[:top]:
        out.append("%14.1f  %-14s fits %d launches %3d work %12d %s%s" % (
            cost_of(r), r.get("unit") or "-", r.get("fits", 0), r.get("launches", 0), r.get("work", 0), r["lane"],
            " (rider of %s)" % r["rider_of"] if r.get("rider_of") else ""))
    return out


def unexplained_lines(rows, times, rates, floor_ms, ratio):
    """One UNEXPLAINED line per timed test over `floor_ms` that took more than `ratio` times its estimate, slowest
    first (module note CALIBRATION: its fixture does not say why it is slow)."""
    out = []
    for r in sorted((r for r in rows if r["lane"] in times), key=lambda r: -times[r["lane"]]):
        ms, estimated = times[r["lane"]], estimate_ms(r, rates)
        if ms > floor_ms and ms > ratio * max(estimated, 1e-9):
            out.append("UNEXPLAINED %10.3f ms, estimated %10.3f ms  %s" % (ms, estimated, row_line(r)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--elements", type=int, default=4096, help="flag a lane whose arrays hold more values")
    ap.add_argument("--iterations", type=int, default=64, help="flag a lane whose iteration product is larger")
    ap.add_argument("--literal-bytes", type=int, default=2048, help="flag a literal array over this many JSON bytes")
    ap.add_argument("--since", default="", help="only lanes added or changed since this commit")
    ap.add_argument("--top", type=int, default=0, help="print the K costliest lanes (default: the flagged ones)")
    ap.add_argument("--json", default="", help="write every row to this file")
    ap.add_argument("--workers", type=int, default=0, help="processes (default: os.cpu_count())")
    ap.add_argument("--times", default="", help="a verify report (the C smoke's output, or verify --json's document): "
                                                "rank the lanes by their measured time and measure the two rates")
    ap.add_argument("--slow", type=float, nargs="?", const=READER.SLOW_MS, default=None, metavar="MS",
                    help="with --times: list every lane over MS milliseconds (default %g, the one budget: "
                         "core/verify_documents.mojo VERIFY_TEST_BUDGET_NS) and exit %d when one is"
                         % (READER.SLOW_MS, READER.RC_SLOW))
    ap.add_argument("--declared", action="store_true",
                    help="with --times: each timed test with its declared row (always so here; the word that sends "
                         "tools/ops/verify_fixture_cost.py --times to this file)")
    ap.add_argument("--units", action="store_true",
                    help="per unit: tests, fitting tests, riders, distinct and repeated fits, launches, work, and with "
                         "--times the estimated seconds; then the twenty costliest tests")
    ap.add_argument("--unexplained-ms", type=float, default=250.0,
                    help="with --times: a timed test under this many ms is never listed UNEXPLAINED")
    ap.add_argument("--unexplained-ratio", type=float, default=8.0,
                    help="with --times: UNEXPLAINED when the time is over this many times the estimate")
    args = ap.parse_args(argv)
    if args.slow is not None and not args.times:
        ap.error("--slow reads the lanes' times: give --times REPORT")
    workers = args.workers or os.cpu_count() or 1
    conformance, function_conformance = read_documents()
    est_defaults, fn_defaults, allow = load_defaults(workers)
    only = None
    if args.since:
        specs = estimator_lane_specs(conformance) + function_lane_specs(function_conformance)
        only = changed_lanes(specs, args.since)
    rows = rows_for(conformance, function_conformance, est_defaults, fn_defaults, args, workers, only, allow,
                    table_facts())
    slow, rates = [], None
    if args.times:
        times = READER.read_times(args.times)
        for line in READER.timed_lines(rows, times, args.top or 20, row_line):
            print(line)
        if args.slow is not None:
            slow = READER.slow_lines(rows, times, args.slow, row_line)
            for line in slow:
                print(line)
            print("verify_fixture_cost --slow: %d lanes over %g ms (of %d timed)" % (len(slow), args.slow, len(times)))
        found = calibrate(rows, times)
        if found is None:
            print("verify_fixture_cost --times: fewer than four timed tests run on their own: no rate is measured")
        else:
            rates = found[:2]
            print("verify_fixture_cost --times: measured from %d tests: %.4f ms a launch, %.6f ms a unit of work"
                  % (found[2], rates[0], rates[1]))
            for line in unexplained_lines(rows, times, rates, args.unexplained_ms, args.unexplained_ratio):
                print(line)
    elif not args.units:
        shown = sorted(rows, key=lambda r: -r["score"])[:args.top] if args.top else [r for r in rows if r["flags"]]
        for r in shown:
            print(row_line(r))
    if args.units:
        for line in unit_lines(rows, rates, args.top or 20):
            print(line)
    for r in rows:
        if r.get("allowed"):
            print("allowed %-50s [%s] %s" % (r["lane"], ",".join(r["allowed_flags"]), r["allowed"]))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1) + "\n")
    print(summary(rows))
    # the exit code: bit 1 a fixture flag (as before), RC_SLOW a lane over the --slow budget
    return (1 if any(r["flags"] for r in rows) else 0) | (READER.RC_SLOW if slow else 0)


if __name__ == "__main__":
    sys.exit(main())

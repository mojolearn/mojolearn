#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE COST OF EVERY CORE VERIFY LANE, FROM ITS COMMITTED FIXTURE (lane fixtures-fast, 2026-12-08; Andrew: "make sure
the next fixtures for verify are small and fast so it is a quicker process").

The release records every verify lane once on four columns (CPU, Metal, CUDA, ROCm), so the time a lane takes is paid
four times. This tool reads only committed files (no build, no core, no box) and writes one row per lane of the core
verify's table (tools/ops/gen_verify_table.py: the estimator lanes of capi/tests/conformance.json "estimators" and
"verify_lanes", the function lanes of capi/tests/function_conformance.json):

    lane id, family, rows x cols of each array, total elements, the iteration parameters it declares (n_estimators,
    max_iter, epochs, n_iter, n_init, steps, population, ...), the folds, the size parameters (n_components,
    n_neighbors, hidden sizes, ...), the calls count and a COST SCORE = elements x iterations x folds x grid candidates
    (the product of what is declared; an iteration parameter the lane leaves at its default counts its schema default)

and flags a lane:

    elements    its arrays hold more than --elements values (default 4096)
    iterations  its iteration product is above --iterations (default 64)
    literal     one literal array (or array construct value) is over --literal-bytes of JSON (default 2048): write the
                generated form ({"fill": "ramp", "shape"} in a call, or a smaller fixture)
    default     an iteration parameter left at a schema default above --iterations (cap it in the construct)

    python3 tools/ops/verify_fixture_cost.py                     every lane; summary line; rc 1 on a flag
    python3 tools/ops/verify_fixture_cost.py --since c85d1d7162  only lanes added or changed since that commit
    python3 tools/ops/verify_fixture_cost.py --top 10 --json out.json

Parallel: the schema files (core/schema/*.json, core/schema/functions/*.json, the parameter defaults) are read and
the lanes scored across every core (worker count from os.cpu_count(); a lane's scoring holds a few kilobytes).
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFORMANCE = "capi/tests/conformance.json"
FUNCTION_CONFORMANCE = "capi/tests/function_conformance.json"
SCHEMA = REPO / "core" / "schema"

#: parameters that repeat work (the score multiplies them)
ITERATION_PARAMS = frozenset((
    "n_estimators", "max_iter", "max_iters", "max_iterations", "epochs", "max_epochs", "n_epochs", "n_iter",
    "n_iter_no_change_max", "n_init", "steps", "n_steps", "num_steps", "max_steps", "population", "population_size",
    "popsize", "n_population", "iterations", "num_iterations", "n_iterations", "num_boost_round", "n_rounds",
    "boosting_rounds", "n_restarts_optimizer", "n_restarts", "n_draws", "draws", "tune", "n_tune", "chains",
    "n_chains", "n_particles", "n_bootstrap", "n_bootstraps", "n_resamples", "n_permutations", "n_repeats_sampling",
    "max_new_tokens", "n_generations", "generations", "maxiter", "max_evals", "n_trials", "n_sweeps", "sweeps",
    "burn_in", "n_burnin", "n_samples_mcmc", "num_samples", "num_warmup", "warmup"))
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
#: "defaults_tol", but not flagged
CEILING_PARAMS = frozenset(("max_iter", "max_iters", "max_iterations", "maxiter", "max_steps"))
STOP_PARAMS = frozenset(("tol", "rtol", "ftol", "gtol", "xtol", "min_grad_norm", "n_iter_no_change",
                         "max_no_improvement", "convergence_iter", "early_stopping"))
#: the marker `schema_defaults` sets in a defaults dict whose entry declares a stopping rule
STOPPED = "__stopped__"
#: the conformance skip kinds that leave an estimator with no lane (tools/ops/gen_verify_table.py SKIP_WHY)
WHOLE_SKIPS = frozenset(("c_pending", "unrouted", "spec", "nested", "own_smoke"))
#: function case columns a lane never takes its case from (tools/ops/gen_verify_table.py `function_lanes`)
FAST_ONLY = frozenset(("gpu_fast", "gpu_fast_cuda_hip"))
ON_GPU = frozenset(("gpu", "gpu_identical"))


# ---- reading committed files

def read_committed(rel, commit=None):
    """The JSON of `rel` at `commit` (git show), or of the working tree's committed copy when `commit` is None."""
    if commit is None:
        return json.loads((REPO / rel).read_text())
    out = subprocess.run(["git", "-C", str(REPO), "show", "%s:%s" % (commit, rel)], capture_output=True, text=True)
    if out.returncode != 0:
        return {}
    return json.loads(out.stdout)


def schema_defaults(path):
    """One schema file's (family, {estimator name: {param: default}}, {function path: {param: default}}).
    One unit of the parallel read."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return Path(path).stem, {}, {}
    if not isinstance(doc, dict):
        return Path(path).stem, {}, {}
    family = Path(path).stem

    def params(entry):
        found = {}
        for p in entry.get("params") or []:
            if isinstance(p, dict) and isinstance(p.get("name"), str) and "default" in p:
                found[p["name"]] = p["default"]
            if isinstance(p, dict) and p.get("name") in STOP_PARAMS:
                found[STOPPED] = True
        return found

    estimators = {}
    for e in doc.get("estimators") or []:
        if isinstance(e, dict) and isinstance(e.get("name"), str):
            estimators[e["name"]] = params(e)
    functions = {}
    module = doc.get("module") or ""
    for f in doc.get("functions") or []:
        if isinstance(f, dict) and isinstance(f.get("name"), str):
            functions[(module + "." if module else "") + f["name"]] = params(f)
    return family, estimators, functions


def load_defaults(workers):
    """{name: (family, {param: default})} over every schema file, read in parallel."""
    paths = sorted(str(p) for p in list(SCHEMA.glob("*.json")) + list((SCHEMA / "functions").glob("*.json")))
    estimators, functions = {}, {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, min(workers, len(paths) or 1))) as pool:
        for family, est, fns in pool.map(schema_defaults, paths, chunksize=4):
            for name, d in est.items():
                estimators.setdefault(name, (family, d))
            for name, d in fns.items():
                functions.setdefault(name, ("functions/" + family, d))
    return estimators, functions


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
        if isinstance(value, dict) and set(value) == {"array"}:
            value = value["array"]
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
            return
        if name in ITERATION_PARAMS:
            self.iterations[name] = max(int(number), self.iterations.get(name, 0))
            if explicit:
                self.given.add(name)
        elif name in FOLD_PARAMS and float(number) == int(number) and number >= 2:
            self.folds[name] = max(int(number), self.folds.get(name, 0))

    def construct_list(self, where, items):
        """The resolved construct form [{"param", "kind", "value"}] (or a {name: value} keywords dict)."""
        if isinstance(items, dict):
            for name, value in items.items():
                self.value(where, name, value)
            return
        for c in items or []:
            if isinstance(c, dict):
                self.value(where, c.get("param", c.get("key")), c.get("value"))

    def case_values(self, where, values):
        """Function case values [{"key", "kind", "integer" | "number" | "tuple" | ...}]."""
        for v in values or []:
            if not isinstance(v, dict) or "ref" in v:
                continue
            kind = v.get("kind")
            value = (v.get("integer") if kind == "int" else v.get("number") if kind == "float"
                     else v.get("tuple") if kind == "numbers" else v.get("integers") if kind == "integers" else None)
            if value is not None:
                self.value(where, v.get("key"), value)

    def calls_list(self, where, calls, fixtures, fixture):
        for k, call in enumerate(calls or []):
            if not isinstance(call, dict):
                continue
            self.calls += 1
            w = "%s call %d %s" % (where, k, call.get("method", ""))
            self.case_values(w, call.get("values"))
            self.construct_list(w, call.get("keywords") or {})
            for a in call.get("arrays") or []:
                self.array(w, a, fixtures, fixture)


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
    return large


def score_lane(unit):
    """One lane's row (a dict). `unit` is (lane id, kind, spec, context): the parallel scoring's unit."""
    lane_id, kind, spec, ctx = unit
    cost = Cost(ctx["literal_bytes"])
    fixtures = ctx["fixtures"]
    est_defaults, fn_defaults = ctx["est_defaults"], ctx["fn_defaults"]
    family = ""
    default_large = []
    made = []
    if kind == "estimator":
        if "generic" in spec:
            e = spec["generic"]
            fixture = e.get("fixture", "shared")
            fx = fixtures.get(fixture) or {}
            cost.arrays.append(("fixture " + fixture, "%dx%d" % (fx.get("rows", 0), fx.get("cols", 0)),
                                int(fx.get("rows", 0)) * int(fx.get("cols", 0)) + len(fx.get("y") or [])))
            cost.construct_list("construct", e.get("construct"))
            cost.construct_list("fit", e.get("fit_keywords"))
            cost.calls = 1
            estimator = spec["name"]
        else:
            v = spec["verify"]
            fixture = v.get("fixture", "shared")
            fx = fixtures.get(fixture) or {}
            if v.get("fit_method", "fit") or v.get("calls"):
                cost.arrays.append(("fixture " + fixture, "%dx%d" % (fx.get("rows", 0), fx.get("cols", 0)),
                                    int(fx.get("rows", 0)) * int(fx.get("cols", 0)) + len(fx.get("y") or [])))
            estimator = v.get("estimator") or spec["name"]
            for k, mk in enumerate(v.get("makes") or []):
                cost.construct_list("make %d" % k, mk.get("construct"))
                for a in mk.get("fit_arrays") or []:
                    cost.array("make %d fit" % k, a)
                if mk.get("estimator"):
                    made.append(mk["estimator"])
            cost.construct_list("construct", v.get("construct"))
            cost.construct_list("fit", v.get("fit_keywords"))
            for g in v.get("grid") or []:
                cost.grid *= max(1, len(g.get("values") or []))
            call = v.get("call")
            if call:
                cost.calls += 1
                cost.construct_list("call", call.get("keywords"))
            cost.calls_list("", v.get("calls"), fixtures, fixture)
            fo = v.get("fit_output") or {}
            for a in fo.get("arrays") or []:
                cost.array("fit_output", a)
            peer = v.get("peer") or {}
            cost.construct_list("peer", peer.get("construct"))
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
        if form == "case":
            cost.case_values("", c.get("values"))
            for a in c.get("arrays") or []:
                cost.array("arrays", a)
            cost.calls = 1
        elif form == "verify":
            for k, mk in enumerate(c.get("makes") or []):
                cost.construct_list("make %d" % k, mk.get("construct"))
                for a in mk.get("fit_arrays") or []:
                    cost.array("make %d fit" % k, a)
                if mk.get("estimator"):
                    made.append(mk["estimator"])
            cost.calls_list("", c.get("calls"), fixtures, None)
            cost.calls_list("after", c.get("after"), fixtures, None)
            cost.case_values("", c.get("values"))
            for a in c.get("arrays") or []:
                cost.array("arrays", a)
            cost.calls += 1
        else:
            mk = c.get("make") or {}
            cost.construct_list("make", mk.get("construct"))
            for a in c.get("prefit") or []:
                cost.array("prefit", a)
            cost.case_values("", c.get("values"))
            for a in c.get("arrays") or []:
                cost.array("arrays", a)
            cost.calls = 1
            if mk.get("estimator"):
                made.append(mk["estimator"])
        family, d = fn_defaults.get(name, ("functions/" + name.split(".", 1)[0], {}))
        default_large += defaults_for(cost, name, d, ctx["iterations"])
        for m in made:
            default_large += [(m + "." + p, x) for p, x in defaults_for(cost, m, est_defaults.get(m, ("", {}))[1],
                                                                       ctx["iterations"])]
    elements = sum(n for _w, _t, n in cost.arrays)
    iterations = _product(cost.iterations.values()) if cost.iterations else 1
    folds = _product(cost.folds.values()) if cost.folds else 1
    score = max(elements, 1) * iterations * folds * cost.grid
    flags = []
    if elements > ctx["elements"]:
        flags.append("elements")
    bounded = {p for p, _x in cost.tol_bounded}
    fixed = _product(v for p, v in cost.iterations.items() if p not in bounded)
    if fixed > ctx["iterations"]:
        flags.append("iterations")
    if cost.literals:
        flags.append("literal")
    if default_large:
        flags.append("default")
    return {"lane": lane_id, "family": family, "arrays": [[w, t, n] for w, t, n in cost.arrays],
            "elements": elements, "iterations": dict(sorted(cost.iterations.items())), "iteration_product": iterations,
            "folds": folds, "grid": cost.grid, "sizes": {k: cost.sizes[k] for k in sorted(cost.sizes)},
            "calls": cost.calls, "score": score, "literals": [[w, n] for w, n in cost.literals],
            "defaults_large": [[p, x] for p, x in default_large],
            "defaults_tol": [[p, x] for p, x in cost.tol_bounded], "flags": flags}


# ---- --since

def changed_lanes(specs_now, commit):
    """The lane ids whose spec differs from (or is missing at) `commit`."""
    then = estimator_lane_specs(read_committed(CONFORMANCE, commit)) + \
        function_lane_specs(read_committed(FUNCTION_CONFORMANCE, commit))
    old = {lane: json.dumps(spec, sort_keys=True) for lane, _k, spec in then}
    return {lane for lane, _k, spec in specs_now if old.get(lane) != json.dumps(spec, sort_keys=True)}


def rows_for(conformance, function_conformance, est_defaults, fn_defaults, args, workers, only=None):
    """Every selected lane's row, scored across `workers` processes, in table order."""
    specs = estimator_lane_specs(conformance) + function_lane_specs(function_conformance)
    if only is not None:
        specs = [s for s in specs if s[0] in only]
    ctx = {"fixtures": conformance.get("fixtures") or {}, "est_defaults": est_defaults, "fn_defaults": fn_defaults,
           "elements": args.elements, "iterations": args.iterations, "literal_bytes": args.literal_bytes}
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
    return ("verify_fixture_cost: %d lanes, %d flagged (elements %d, iterations %d, literal %d, default %d), "
            "%d with a stopped solver's ceiling at its default%s") % (
        len(rows), len(flagged), counts["elements"], counts["iterations"], counts["literal"], counts["default"], tol,
        ", costliest %s score %d" % (top["lane"], top["score"]) if top else "")


def row_line(r):
    arrays = "; ".join("%s %s" % (w.strip() or "-", t) for w, t, _n in r["arrays"][:4])
    return "%-60s %-22s elements %6d iter %-28s folds %d grid %d calls %2d score %d %s [%s]" % (
        r["lane"], r["family"], r["elements"], ",".join("%s=%d" % kv for kv in r["iterations"].items()) or "-",
        r["folds"], r["grid"], r["calls"], r["score"], ",".join(r["flags"]) or "ok", arrays)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--elements", type=int, default=4096, help="flag a lane whose arrays hold more values")
    ap.add_argument("--iterations", type=int, default=64, help="flag a lane whose iteration product is larger")
    ap.add_argument("--literal-bytes", type=int, default=2048, help="flag a literal array over this many JSON bytes")
    ap.add_argument("--since", default="", help="only lanes added or changed since this commit")
    ap.add_argument("--top", type=int, default=0, help="print the K costliest lanes (default: the flagged ones)")
    ap.add_argument("--json", default="", help="write every row to this file")
    ap.add_argument("--workers", type=int, default=0, help="processes (default: os.cpu_count())")
    args = ap.parse_args(argv)
    workers = args.workers or os.cpu_count() or 1
    conformance = read_committed(CONFORMANCE)
    function_conformance = read_committed(FUNCTION_CONFORMANCE)
    est_defaults, fn_defaults = load_defaults(workers)
    only = None
    if args.since:
        specs = estimator_lane_specs(conformance) + function_lane_specs(function_conformance)
        only = changed_lanes(specs, args.since)
    rows = rows_for(conformance, function_conformance, est_defaults, fn_defaults, args, workers, only)
    shown = sorted(rows, key=lambda r: -r["score"])[:args.top] if args.top else [r for r in rows if r["flags"]]
    for r in shown:
        print(row_line(r))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1) + "\n")
    print(summary(rows))
    return 1 if any(r["flags"] for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())

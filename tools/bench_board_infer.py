# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The benchmark board's INFERENCE cells (tools/bench_board.py loads this).

The fit cells time training. These time batch prediction, each arm with ITS
OWN model from the same race's fit rounds (no fit is retimed), on the same
rows, in the same output kind, raced round by round like the fit:

  trees      bench/speed/forest_speed_arm.py --infer. Batches `test` (the
             held-out split FSPEED-ACC scores) and `large` (the first
             1,000,000 training rows, capped at the training rows). Lines
             FSPEED-INFER*, parsed here. Each arm's call is on its
             FSPEED-INFER-PATH line.
  classical  tools/classical_two_datasets.py race --infer, lanes kmeans
             (predict), pca (transform), ols (predict), svc (predict) on the
             eval rows Xq; the race JSON's `infer` record. knn and kde already
             time inference (kneighbors, score_samples) as their race; dbscan
             and hdbscan have no predict.

The cells go to a race record's `infer_cells`, never to `cells`, so every fit
table, the coverage count of fit cells and "Quality at a glance" read exactly
what they read before. Ratios are computed per batch, ours over each
opponent, never FAST over IDENTICAL. Nothing here states a direction.

This module imports nothing from bench_board at import time; the board passes
its own helpers in (`bb`, a namespace of bench_board's globals).
"""
import json
import re
import statistics

TREE_BATCHES = ("test", "large")
#: a cell's explicit reason for the quality it does not record (shown, never a gate; tools/paper_compare.py)
UNAVAILABLE = "quality_unavailable"
LARGE_UNAVAILABLE = ("large batch = training rows (a throughput batch, no held-out labels); "
                     "quality is the test batch's, same fitted model")
CLASSICAL_INFER_LANES = ("kmeans", "pca", "ols", "svc")
CLASSICAL_CALL = {"kmeans": "predict", "pca": "transform", "ols": "predict", "svc": "predict"}

#: What each trees arm's inference clock covers, for the board's settings and
#: docs (the driver's FSPEED-INFER-PATH line is the run's own record).
TREE_PATHS = {
    "ours": "predict_proba(X) column 1 (gbdt, rf, et); score_samples(X) (iforest, which "
            "rebuilds its forest inside every scoring call, DEVIATION 874); the task lanes: "
            "predict_proba(X) whole matrix (gbdt-multiclass), predict(X) raw scores "
            "(gbdt-rank-*), predict_proba(X) column 1 on the float32 codes (gbdt-categorical, "
            "where CatBoost and XGBoost predict from the frame kind their fit took, built "
            "inside the clock)",
    "catboost": "predict_proba(X, task_type GPU on the -gpu arm, CPU otherwise)",
    "xgboost": "Booster.inplace_predict (no DMatrix); on a CUDA booster the rows go up as a "
               "cupy array and the result comes back inside the clock",
    "lightgbm": "Booster.predict(X) (LightGBM predicts on the CPU)",
    "scikit-learn": "predict_proba(X) or score_samples(X), n_jobs -1",
    "cuml": "RandomForest converted once to FIL outside the clock, then FIL predict_proba on "
            "host rows; IsolationForest.score_samples",
}

NOT_COVERED = (
    "Inference, trees: a single-row latency batch is not timed (the batches are the held-out split and 1,000,000 "
    "training rows); ONNX, Treelite and other export paths are not raced.",
    "Inference, classical: the classical2 family's predict calls (the linear models, "
    "GaussianMixture, SVR, KernelRidge and others in tools/bench_board_more.py) are timed as "
    "those lanes define their clocks, not as a separate inference cell; svc times predict, "
    "not decision_function.",
)


def _kv(text):
    rx = re.compile(r"(\S+?)=(.*?)(?=\s+\S+?=|$)")
    return {m.group(1): m.group(2).strip() for m in rx.finditer(text.strip())}


def driver_args(race):
    """Extra driver arguments for this race when inference is on."""
    if race["family"] == "trees":
        return ["--infer"]
    if race["family"] == "classical" and race["lane"] in CLASSICAL_INFER_LANES:
        return ["--infer"]
    return []


def plan_cells(race):
    """(arm, batch) pairs of the inference cells this race will produce."""
    if race["family"] == "trees":
        return [(a, b) for b in TREE_BATCHES for a in race["arms"]]
    if race["family"] == "classical" and race["lane"] in CLASSICAL_INFER_LANES:
        return [(a, "Xq") for a in race["arms"]]
    return []


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_tree_infer(path):
    """The FSPEED-INFER* lines of one forest_speed_arm.py log."""
    out = {"paths": {}, "rounds": {}, "warmup": {}, "acc": {}, "refused": {}, "agree": {},
           "notes": [], "state_receipts": {}}
    try:
        fh = open(path, errors="replace")
    except OSError:
        return out
    with fh:
        for line in fh:
            head, _, rest = line.rstrip("\n").partition(" ")
            if not head.startswith("FSPEED-INFER"):
                continue
            if head == "FSPEED-INFER-STATE":
                state = json.loads(rest)
                out["state_receipts"].setdefault((state["arm"], state["batch"]), []).append(state["receipt"])
                continue
            f = _kv(rest)
            arm, batch = f.get("arm"), f.get("batch")
            if head == "FSPEED-INFER-PATH" and arm:
                out["paths"][arm] = f.get("call", "")
            elif head == "FSPEED-INFER" and arm and batch:
                rec = out["rounds"].setdefault((arm, batch), {"ms": [], "hashes": [], "rows": None})
                try:
                    rec["ms"].append(float(f["ms"]))
                    rec["rows"] = int(f["rows"])
                except (KeyError, ValueError):
                    pass
                if f.get("hash") not in (None, "-", "None"):
                    rec["hashes"].append(f["hash"])
                calls = _calls_mod().parse_suffix(f)   # calls record: calls=1 on a board (calls= min_ms= max_ms= on stored or forced-profile lines)
                if calls is not None:
                    rec.setdefault("scored_calls", []).append(dict(calls, round=f.get("round")))
            elif head == "FSPEED-INFER-WARMUP" and arm and batch:
                try:
                    out["warmup"][(arm, batch)] = (float(f["ms"]), int(f["rows"]))
                except (KeyError, ValueError):
                    pass
            elif head == "FSPEED-INFER-ACC" and arm and batch:
                try:
                    out["acc"].setdefault((arm, batch), {})[f["metric"]] = float(f["value"])
                except (KeyError, ValueError):
                    pass
            elif head == "FSPEED-INFER-REFUSED" and arm:
                out["refused"][(arm, batch or "all")] = f.get("reason", "")[:200]
            elif head == "FSPEED-INFER-AGREE" and batch:
                # keyed by (batch, the arm compared with ours): ours-ab
                other = (f.get("arms") or "ours,ours-ab").split(",")[-1]
                out["agree"][(batch, other)] = f
            elif head == "FSPEED-INFER-NOTE":
                out["notes"].append(rest[:300])
    return out


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

_CALLS_MOD = []


def _calls_mod():
    """tools/bench_board_calls.py by path, loaded once per process (one call per scored run; stored-cell readers)."""
    if not _CALLS_MOD:
        import importlib.util
        import os
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_board_calls.py")
        spec = importlib.util.spec_from_file_location("bench_board_infer_calls", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CALLS_MOD.append(mod)
    return _CALLS_MOD[0]


def _timing(cell, ms, rounds, refused, bb):
    cell.update(times_ms=ms, median_ms=float(statistics.median(ms)) if ms else None,
                min_ms=min(ms) if ms else None, max_ms=max(ms) if ms else None,
                rounds=len(ms), status=bb._status(ms, refused, rounds))


def _ratios(cells, bb):
    # our CPU is never on a board (Andrew, Oct 2 2026)
    cells = bb.strip_our_cpu_cells(cells)
    groups = {}
    for c in cells:
        groups.setdefault(c["batch"], []).append(c)
    for g in groups.values():
        bb.add_ratios(g)
    return cells


def tree_cells(bb, ctx, race, log_path, fit_cells):
    """Inference cells of one trees race, from its log."""
    p = parse_tree_infer(log_path)
    fit_q = {c["arm"]: (c.get("quality") or {}) for c in fit_cells}
    fit_verdict = next((c.get("verdict") for c in fit_cells if c.get("verdict")), "UNKNOWN")
    cells = []
    names = list(race["arms"]) + sorted({a for a, _ in p["rounds"]} - set(race["arms"]))
    for batch in TREE_BATCHES:
        for arm in names:
            agree = p["agree"].get((batch, arm)) or {}
            mode = race["our_arms"].get(arm)
            cell = bb.base_cell(ctx, race, arm, mode)
            cell.update(phase="infer", batch=batch, call=p["paths"].get(arm))
            rec = p["rounds"].get((arm, batch)) or {"ms": [], "hashes": [], "rows": None}
            warm = p["warmup"].get((arm, batch))
            refused = p["refused"].get((arm, batch)) or p["refused"].get((arm, "all"))
            _timing(cell, rec["ms"], ctx["rounds"], refused, bb)
            cell.update(_calls_mod().cell_fields(rec.get("scored_calls")))
            if not rec["ms"] and not refused:
                cell["status"] = "UNKNOWN(no inference lines)"
            cell["batch_rows"] = rec["rows"] or (warm[1] if warm else None)
            cell["warmup_ms"] = warm[0] if warm else None
            h = rec["hashes"]
            cell["hash"] = h[-1] if h else None
            cell["hash_stable"] = (len(set(h)) == 1) if h else None
            cell["state_receipts"] = p["state_receipts"].get((arm, batch), [])
            q = dict(p["acc"].get((arm, batch)) or {})
            for m, v in list(q.items()):
                fv = fit_q.get(arm, {}).get(m)
                if isinstance(fv, (int, float)):
                    q["%s_matches_fit" % m] = abs(fv - v) <= 1e-6 * max(1.0, abs(fv))
            if arm == "ours-ab" and agree:
                q["bits_equal_vs_ours_identical"] = agree.get("bits_equal") == "yes"
                try:
                    q["max_abs_diff_vs_ours_identical"] = float(agree.get("max_abs_diff"))
                except (TypeError, ValueError):
                    pass
            if batch == "large" and not any(not k.endswith("_matches_fit") for k in q):
                # QUALITY-MISSING FIX (2026-11-13, candidate ba08dac006 L40S): the large batch is the first
                # --infer-large-rows TRAINING rows (bench/speed/forest_speed_arm.py), a throughput batch the driver
                # scores no held-out metric on; its cell says so instead of an empty quality the completion check
                # read as "its scorer did not run". The model's quality is the test batch's (same fitted model).
                q[UNAVAILABLE] = LARGE_UNAVAILABLE
            cell["quality"] = q
            cell["verdict"] = fit_verdict
            fitted = next((c for c in fit_cells if c["arm"] == arm), {})
            # FAIRNESS FIX (2026-10-13 audit): inference cells lost the worker's
            # version/device record even though fit and inference share it.
            for field in ("library_version", "device_name", "mode_witness"):
                cell[field] = fitted.get(field)
            cell["comparability"] = {"fit_verdict": fit_verdict,
                                     "span": {"input_home": "host", "inside_clock": "inference call",
                                              "outside_clock": "post-processing, quality and consumed-output hashing",
                                              "source": "bench/speed/forest_speed_arm.py inference rounds"},
                                     "clock": "host rows in, host predictions out"}
            cells.append(cell)
    return _ratios(cells, bb)


def classical_cells(bb, ctx, race, r):
    """Inference cells of one classical race, from its JSON's `infer` record."""
    inf = (r or {}).get("infer")
    if not inf:
        return []
    fit = {c: a for c, a in ((r.get("arms") or {}).items())}
    qual = inf.get("quality") or {}
    cells = []
    for arm in list(race["arms"]) + [a for a in inf.get("arms", {}) if a not in race["arms"]]:
        a = (inf.get("arms") or {}).get(arm)
        mode = race["our_arms"].get(arm)
        cell = bb.base_cell(ctx, race, arm, mode)
        cell.update(phase="infer", batch=inf.get("batch", "Xq"), batch_rows=inf.get("rows"))
        if a is None:
            cell["status"] = "UNKNOWN(not in race json)"
            cells.append(cell)
            continue
        refused = None if a.get("status") == "ok" else "%s: %s" % (
            a.get("status"), json.dumps(a.get("error"))[:200])
        _timing(cell, a.get("ms") or [], ctx["rounds"], refused, bb)
        cell.update(_calls_mod().cell_fields(a.get("scored_calls")))   # calls record (one call on a board)
        # lane fx-harness (2026-11-18): worker NUMA node, scored calls' system time and faults, harness clock
        cell.update(bb.host_fields(a.get("info"), a.get("host_usage"), "infer"))
        cell["warmup_ms"] = a.get("warmup_ms")
        cell["call"] = a.get("call_text") or "%s(Xq)" % inf.get("call")
        cell["hash"] = (a.get("digests") or [None])[-1]
        cell["hash_stable"] = a.get("digest_stable")
        # FAIRNESS FIX (2026-10-13 audit): never discard failed inference
        # scoring, including an exception from the whole-race scorer.
        cell["quality"] = dict(qual.get(arm) or {})
        if qual.get("error"):
            cell["quality"]["error"] = qual["error"]
        if inf.get("quality_basis"):
            cell["quality_basis"] = inf["quality_basis"]
        span = ((fit.get(arm) or {}).get("span") or {})
        # the inference arm's own span fields (lane harness-evidence, 2026-10-14): `predict_upload_ms`, the predict
        # inputs' own host-to-device copy timed apart, gives this cell its second clock (board_clock_audit)
        span = dict(span, **(a.get("span") or {}))
        span.update(inside_clock=cell["call"], pre_clock_fit=True)
        info = a.get("info") or {}
        fitted_info = (fit.get(arm) or {}).get("info") or {}
        cell["library_version"] = info.get("version") or fitted_info.get("version")
        cell["device_name"] = info.get("device_name") or fitted_info.get("device_name")
        cell["shape"] = {"batch": cell.get("batch"), "rows": cell.get("batch_rows")}
        ours_span = ((fit.get("ours") or {}).get("span") or {})
        asym = []
        if bb.arm_library(arm) != "mojolearn" and span.get("input_home") == "device" \
                and ours_span.get("input_home") == "host":
            asym.append("upload_outside_its_clock")
        cell["verdict"] = ("SPAN-ASYMMETRIC(%s)" % "+".join(asym)) if asym else "LIKE-FOR-LIKE-SPAN"
        cell["comparability"] = {"span": span, "span_asymmetry": asym,
                                 "upload_ms_untimed": info.get("upload_ms_untimed")}
        cells.append(cell)
    return _ratios(cells, bb)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_race(bb, rr):
    """The inference table under one race's fit table ([] when none)."""
    ic = rr.get("infer_cells") or []
    if not ic:
        return []
    L = ["", "Inference (each arm predicts with its own model from the fit rounds above):", "",
         # Andrew 2026-10-10: every row names its exact hardware and version; never mix GPU models in a column.
         "| arm | hardware | version | batch | rows | median ms | min..max ms | rounds | ours IDENTICAL / arm | "
         "ours FAST / arm | " + bb.CLOCK_HEADER + " | quality | hash stable | comparability | status |",
         "|---|---|---|---|---|---|---|---|---|---|" + "---|" * bb.CLOCK_COLUMNS + "---|---|---|---|"]
    for c in ic:
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            bb._arm_label(c), bb._f(c.get("hardware")), bb._f(c.get("version")),
            c.get("batch"), bb._f(c.get("batch_rows")), bb._f(c["median_ms"]),
            "%s..%s" % (bb._f(c["min_ms"]), bb._f(c["max_ms"])) if c["min_ms"] is not None else "-",
            c["rounds"], bb.ratio_text(c, "ratio_ours_identical_over"),
            bb.ratio_text(c, "ratio_ours_fast_over"), bb.clock_cells(c),
            bb._q(c.get("quality")),
            bb._f(c.get("hash_stable")), bb.clean(c.get("verdict")), bb.clean(bb.status_text(c))))
    calls = []
    for c in ic:
        # the arm's constructor call line (tools/race_call_line.py), then what the inference clock ran
        line = bb.CALLS.arm_call_text(c)
        if line and (c["arm"], line) not in calls:
            calls.append((c["arm"], line))
    for arm, call in calls:
        L.append("")
        L.append("inference call, %s: %s" % (bb.clean(arm), bb.clean(call)))
    return L


def render_glance(bb, races):
    """'Inference at a glance': per race and batch, our medians, whether our
    FAST and IDENTICAL predictions agree bit for bit, each opponent's median
    and ratio."""
    rows = []
    for rid in sorted(races):
        ic = races[rid].get("infer_cells") or []
        for batch in sorted({c["batch"] for c in ic}, key=lambda b: (b != "test", b)):
            g = [c for c in ic if c["batch"] == batch]
            fast = bb.ours_of(g, "fast")
            ident = bb.ours_of(g, "identical")
            agree = "-"
            if fast is not None:
                q = fast.get("quality") or {}
                v = q.get("bits_equal_vs_ours_identical", q.get("bits_equal_vs_ours"))
                agree = bb._f(v) if v is not None else "-"
            opps = [c for c in g if c["library"] != "mojolearn"]
            rows.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                races[rid]["family"], races[rid]["lane"], races[rid]["dataset"], batch,
                bb._f((ident or fast or {}).get("batch_rows")),
                bb._f(fast["median_ms"]) if fast else "-",
                bb._f(ident["median_ms"]) if ident else "-", agree,
                "; ".join("%s %s ms (IDENTICAL/arm %s)" % (
                    c["arm"], bb._f(c["median_ms"]), bb.ratio_text(c, "ratio_ours_identical_over"))
                    for c in opps) or "-"))
    if not rows:
        return []
    return ["## Inference at a glance", "",
            "Batch prediction, each arm with its own fitted model from the same race; medians in "
            "ms. `FAST = IDENTICAL bits` compares our two tiers' predictions on the same rows. "
            "Our CPU is never raced or reported.", "",
            "| family | lane | dataset | batch | rows | ours FAST ms | ours IDENTICAL ms | "
            "FAST = IDENTICAL bits | opponents |",
            "|---|---|---|---|---|---|---|---|---|"] + rows + [""]


def coverage(races):
    st = {}
    n = 0
    for r in races.values():
        for c in r.get("infer_cells") or []:
            n += 1
            k = c["status"].split("(")[0]
            st[k] = st.get(k, 0) + 1
    if not n:
        return None
    return "Inference cells: %d (%s)." % (n, ", ".join("%s %d" % kv for kv in sorted(st.items())))

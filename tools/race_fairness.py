#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RACE FAIRNESS, applied by code (AGENTS.md "Race fairness: what the measurements are for", Andrew 2026-10-13).

The boards measure the cost of bitwise identity; every result is shown, wins and losses alike, and only a broken
comparison is hidden. This module is the one place the rule runs. It marks every (mode, phase) row of every race
of a board.json, and tools/main_board_ingest.py calls it on every rebuild. The paper (mlsys) and mojolearn.org
read the marks and omit rows with rerace "x" and opponent arms in race["opponents_excluded"]. A lane that is not a
race (lane_class: the call-overhead internal check, Andrew 2026-11-17) is marked NOT-A-RACE, rerace "x", whole.

    python3 tools/race_fairness.py bench/results/bench_board/main-nvidia-l40s/board.json ...   # apply, write
    python3 tools/race_fairness.py --check <board.json>...    # print what would change, write nothing
    python3 tools/race_fairness.py --review <board.json>...   # list warning signs on rows still shown

Publication requires sufficient evidence (Andrew, 2026-10-13, later clarification).
Existing supported audits remain usable; no blanket rerun is required. Unknown,
unresolved or unfair pairings are excluded individually. Each row carries the
admitted opponent arms, and is hidden only when none remain. Full measurement
fingerprints invalidate a decision when its supporting evidence changes.
Nothing here edits a measurement.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys

# Also support callers loading this module by absolute path with importlib.
if os.path.dirname(__file__) not in sys.path:
    sys.path.insert(0, os.path.dirname(__file__))
import board_quality as BQ
import board_clock_audit as BC
import board_pairing as PAIR

TIE_BAND = (0.95, 1.05)

# 1a. Code our harness wrote rather than a library's own implementation: never an opponent (Andrew, 2026-10-13).
# lane -> predicate on the arm name. (OLS torch-gpu is torch.linalg.lstsq, a library routine, and stays.)
_TORCH = lambda arm: str(arm).startswith("torch")
HARNESS_ARMS = {
    "kmeans": lambda a: a == "torch-gpu",          # k-means from torch ops (index_add_)
    "knn": lambda a: a == "torch-gpu",             # cdist + topk
    "pca": lambda a: a == "torch-gpu",             # covariance + torch.linalg.eigh assembled by the harness
    "ols": lambda a: a == "torch-gpu-eigh",        # normal equations by eigh, harness-written
}
for _lane in ("lm-forward", "lm-train-step", "lm-infer", "lm-host-train-step", "transformer-forward",
              "transformer-infer", "mamba1-forward", "mamba2-forward", "mamba3-forward", "mamba1-infer",
              "mamba2-infer", "mamba3-infer", "samba-forward", "samba-train-step", "samba-infer", "moe",
              "resnet-block"):
    HARNESS_ARMS[_lane] = _TORCH                   # harness twins and pure-PyTorch references (the stored cells)

# 1c. NOT A RACE: call overhead, internal (Andrew, 2026-11-17). The learning-rate schedule lanes (lr-step,
# lr-exponential, lr-onecycle, lr-constant, lr-warmup-linear, lr-warmup-cosine) timed a Python loop of single
# lr_at calls: no GPU work, only call overhead, so they are not races. Every race of this class gets the
# NOT-A-RACE mark (rerace "x"), so the paper and mojolearn.org, which omit rerace "x", never show it, and
# tools/main_board_ingest.py does not emit it on a main board. Stored cells and audits stay on disk (history and
# provenance). The one row kept, INTERNAL_CALL_OVERHEAD_LANE, is our arm only and is compared only with our own prior
# version on the same box in the same job (tools/paper_compare.py internal rows, the full-board screen).
INTERNAL_CALL_OVERHEAD_LANE = "internal-call-overhead-lr-at"
CALL_OVERHEAD = "call overhead, internal check"


#: the harness_clock suffix of a cell whose lane changed what EVERY arm's clock or settings key holds (lane fx-harness,
#: 2026-11-18): a stored opponent cell of that lane is BROKEN against it until the opponent job re-scores the arm
ALL_ARMS_CLOCK_SUFFIX = "(all arms)"


def opponent_rescore_owed(cell):
    """The cell's harness_clock when it changed every arm's clock or settings key (the stored opponent cells of its
    race wait for the opponent job's re-score), else None. tools/paper_compare.py lists those races once."""
    hc = (cell or {}).get("harness_clock") or ""
    return hc if hc.endswith(ALL_ARMS_CLOCK_SUFFIX) else None


def lane_class(lane):
    """CALL_OVERHEAD for a lane that is not a race (rule 1c), else None."""
    lane = str(lane or "")
    return CALL_OVERHEAD if lane == INTERNAL_CALL_OVERHEAD_LANE or lane.startswith("lr-") else None


def _mark_not_a_race(rr, modes, today):
    """Rule 1c: every row of a call-overhead race is NOT-A-RACE (rerace "x"); a prior audit moves to audit_history."""
    history = rr.setdefault("audit_history", [])
    for key, entry in (rr.get("audit") or {}).items():
        if entry.get("verdict") != "NOT-A-RACE" and dict(entry, row=key) not in history:
            history.append(dict(entry, row=key))
    if not history:
        rr.pop("audit_history", None)
    audit = {}
    for mode in modes:
        for phase in ("fit", "infer"):
            if any(is_own(c, mode) for c in phase_cells(rr, phase)):
                audit["%s/%s" % (mode, phase)] = {
                    "rule": "race_fairness.lane_class (Andrew, 2026-11-17)", "date": today,
                    "verdict": "NOT-A-RACE", "rerace": "x", "opponent": None, "ours_over_theirs": None,
                    "reason": CALL_OVERHEAD + ": host lr_at calls, no GPU work; not shown or raced"}
    rr["lane_class"] = CALL_OVERHEAD
    if audit:
        rr["audit"] = audit
    else:
        rr.pop("audit", None)
    rr["rerace"] = "x"


# No host-based exclusion (Andrew, 2026-10-14): the slow-host rule added on 2026-10-13 was never asked for and is
# removed. An opponent measured on another box of the same GPU model is judged like any other opponent cell.


def phase_cells(race, phase):
    return (race.get("cells") if phase == "fit" else race.get("infer_cells")) or []


def completed(cell):
    # "recompiled-in-clock" (Andrew 2026-10-14): timed in full with a torch.compile compile inside the
    # clock; shown with its ratio and flagged on the cell, never excluded
    ms = cell.get("median_ms")
    return cell.get("status") in ("ok", "recompiled-in-clock") and isinstance(ms, (int, float)) and ms > 0


def timed_not_scored(cell):
    """Every round timed, but the quality scorer failed or did not run (status "not-scored", lane
    harness-evidence 2026-10-14; or an older "ok" cell whose recorded quality error is a scorer failure).
    Such a cell is judged as "quality not scored (scorer failed)", never as a recorded quality failure."""
    ms = cell.get("median_ms")
    if not (isinstance(ms, (int, float)) and ms > 0):
        return False
    if cell.get("status") == "not-scored":
        return True
    return cell.get("status") == "ok" and BQ.scorer_failure(cell.get("quality")) is not None


def our_arm(mode):
    return "ours-fast" if mode == "fast" else "ours"


def is_own(cell, mode):
    """Our cell of one row: `our_arm(mode)`, or (smoke-fixes r13, tools/board_pairing.py) any own
    configuration of a paired race in that mode, each compared with its own opponents only."""
    if cell.get("arm") == our_arm(mode):
        return True
    return (cell.get(PAIR.PAIRS_FIELD) is not None and cell.get("library") == "mojolearn"
            and cell.get("mode") == mode)


def own_cells_for(our_cells, arm):
    """The own cells an opponent `arm` is compared with (all of them on an unpaired race)."""
    return [c for c in our_cells if PAIR.pairs(c, arm)]


def n_iter(cell):
    q = (cell or {}).get("quality") or {}
    for k in ("n_iter", "n_iter_", "iterations", "n_steps"):
        if isinstance(q.get(k), (int, float)) and not isinstance(q.get(k), bool):
            return q[k]
    return None


def legacy_pairing(race, mode, phase):
    """Fingerprint of what one (mode, phase) row measures: our arm's and every opponent's status and median."""
    rows = sorted((str(c.get("arm")), str(c.get("status")),
                   round(c["median_ms"], 6) if isinstance(c.get("median_ms"), (int, float)) else None)
                  for c in phase_cells(race, phase)
                  if is_own(c, mode) or c.get("mode") == "opponent")
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


def pairing(race, mode, phase, observations_only=False):
    """Bind approval to actual evidence, never just unchanged median times."""
    cells = sorted((c for c in phase_cells(race, phase)
                    if is_own(c, mode) or c.get("mode") == "opponent"),
                   key=lambda c: str(c.get("arm")))
    # Computed display ratios are not observations and can change on rebuild.
    ignored = {"ratio_ours_identical_over", "ratio_ours_fast_over", "ratio_ours_identical_clock",
               "ratio_ours_fast_clock", "clock", "constructor_call", "call_source", "ratio_ours_arm"}
    # The readable call line (lane harness-evidence, 2026-10-14) is derived from the recorded invocation, not an
    # observation. A fit cell never carried `call` before it; an inference cell's `call` (what its clock ran)
    # predates it and stays part of the evidence.
    records = [{k: v for k, v in c.items()
                if k not in ignored and not (k == "call" and c.get("phase") != "infer")} for c in cells]
    # Storage compaction is not changed measurement evidence. Resolve the
    # checked in-document reference before hashing, preserving the original
    # audit fingerprint and rejecting any changed referenced cell bytes.
    from board_observation import restore_observation
    for c in records:
        mb = c.get("main_board")
        if isinstance(mb, dict) and isinstance(mb.get("observation"), dict):
            c["main_board"] = dict(mb, observation=restore_observation(mb["observation"]))
    if observations_only:
        # Cross-vendor identity and newer-failure flags are derived annotations,
        # not a change to this race's measured work, device, source or settings.
        records = [dict(c, main_board={k: v for k, v in c["main_board"].items()
                                      if k not in ("identity", "newer_failed")})
                   if isinstance(c.get("main_board"), dict) else c for c in records]
        # FAIRNESS FIX (2026-10-13 audit): rebuilding from the same saved run
        # changed provenance labels and inserted empty paired-import fields,
        # discarding supported audits despite unchanged measurement evidence.
        for c in records:
            mb = c.get("main_board")
            if isinstance(mb, dict):
                ob = mb.get("observation")
                if isinstance(ob, dict):
                    mb["observation"] = {k: v for k, v in ob.items()
                        if not (k in ("paired_race", "paired_box", "measured_cell") and v is None)}
                settings = c.get("settings")
                if (isinstance(settings, dict) and re.fullmatch(
                        r"main board: one scored run of ours \((previous|algos|gridbb|json|paired)\)",
                        str(settings.get("source", "")))):
                    c["settings"] = {k: v for k, v in settings.items() if k != "source"}
                source = c.get("source")
                if isinstance(source, str) and source.startswith("main@") and "; identity vs " in source:
                    c["source"] = source.split("; identity vs ", 1)[0]
            copied = c.get("copied_from")
            if isinstance(copied, dict) and all(copied.get(k) for k in ("board", "race", "box", "measured")):
                # Local checkout location is not the measuring source revision;
                # board/run/worker identity and every cell byte still compare.
                c["copied_from"] = {k: v for k, v in copied.items() if k != "path"}
    basis = dict(cells=records,
                 params=race.get("params"), params_check=race.get("params_check"),
                 lane=race.get("lane"), dataset=race.get("dataset"),
                 lane_config=race.get("lane_config"))
    return "v2:" + hashlib.sha256(json.dumps(basis, sort_keys=True, default=str).encode()).hexdigest()


def exclusions(race):
    """{arm: reason} for the opponent arms rules 1a and 1b exclude from this race."""
    out = {}
    pred = HARNESS_ARMS.get(race.get("lane"))
    for c in phase_cells(race, "fit") + phase_cells(race, "infer"):
        arm = c.get("arm")
        if c.get("mode") != "opponent" or arm in out:
            continue
        if pred and pred(arm):
            implementation = (c.get("params") or {}).get("implementation") or {}
            module = implementation.get("module", "")
            # New real-library replacements retain the actual class read-back.
            # Historical harness arms keep their original exclusion.
            # smoke-fixes (2026-10-14; algos/resnet-block: "code our harness wrote, not a library's own
            # implementation"): the torch arm races torchvision's own BasicBlock since the 2026-10-13 audit
            # (tools/bench_board_algos.py _library_layer; its read-back is torchvision.models.resnet.BasicBlock),
            # so torchvision's modules count as a library's own implementation.
            if not module.startswith(("transformers.", "mamba_ssm.", "hipvs.", "cuml.", "sklearn.",
                                      "torchvision.")):
                out[arm] = "code our harness wrote, not a library's own implementation"
                continue
    return out


def _drop_slow_host_exclusions(race):
    """Undo exclusions written by the removed slow-host rule (2026-10-13); every other exclusion stays."""
    ex = race.get("opponents_excluded") or {}
    why = ex.get("why") or {}
    gone = [arm for arm, reason in why.items() if ", a slow box: " in str(reason)]
    if not gone:
        return
    for arm in gone:
        why.pop(arm)
    ex["arms"] = [arm for arm in ex.get("arms") or [] if arm not in gone]
    ex["reason"] = "; ".join("%s: %s" % kv for kv in sorted(why.items()))
    if not ex["arms"]:
        race.pop("opponents_excluded", None)


def exclude(race, today):
    """Merge rule 1 into race["opponents_excluded"] (arms a human audit excluded stay)."""
    found = exclusions(race)
    if not found:
        return
    ex = race.setdefault("opponents_excluded", {"arms": [], "reason": "", "date": today})
    why = ex.setdefault("why", {})
    for arm, reason in sorted(found.items()):
        if arm not in ex["arms"]:
            ex["arms"] = sorted(ex["arms"] + [arm])
        why.setdefault(arm, reason)
    if not ex.get("reason"):
        ex["reason"] = "; ".join("%s: %s" % kv for kv in sorted(why.items()))


def exclusion_basis(race):
    cells = [c for phase in ("fit", "infer") for c in phase_cells(race, phase) if c.get("mode") == "opponent"]
    return hashlib.sha256(json.dumps(cells, sort_keys=True, default=str).encode()).hexdigest()


def _parameters(race, cell):
    record = cell.get("params") or ((race.get("params") or {}).get("arms") or {}).get(cell.get("arm"))
    if not record:
        fit = next((c for c in phase_cells(race, "fit") if c.get("arm") == cell.get("arm")), {})
        record = fit.get("params")
    return (record or {}).get("params") or {}


def same_neural_input_bytes(race, ours, opp):
    """Resolve old wheel-derived dataset labels with retained tensor digests."""
    if race.get("family") != "neural":
        return False
    identities = [((c.get("measurement") or {}).get("dataset") or {}).get("identity")
                  for c in (ours, opp)]
    if not all(isinstance(i, str) and i.startswith("mojolearn-sources:") for i in identities):
        return False
    left = _parameters(race, ours).get("input_arrays")
    right = _parameters(race, opp).get("input_arrays")
    if not isinstance(left, dict) or not left or left != right:
        return False
    for value in left.values():
        if (not isinstance(value, dict)
                or not re.fullmatch(r"[0-9a-f]{64}", str(value.get("sha256", "")))
                or not isinstance(value.get("dtype"), str) or not value["dtype"]
                or not isinstance(value.get("shape"), list) or not value["shape"]
                or not all(type(n) is int and n > 0 for n in value["shape"])):
            return False
    return True


def _same_spelling(a, b):
    """FAIRNESS FIX (2026-10-30): one enumerated setting under two libraries' spellings ('Depthwise' in ours and
    CatBoost, 'depthwise' in XGBoost; 'Lossguide' / 'lossguide') is the same setting. Text values compare without
    case; every other value compares exactly."""
    return isinstance(a, str) and isinstance(b, str) and a.strip().lower() == b.strip().lower()


def _pair_problems(race, ours, opp):
    bad, missing = [], []
    if timed_not_scored(ours):
        pass                                   # timed in full; its quality is shown as "not scored", never gated
    elif not completed(ours):
        missing.append("our measurement did not complete")
    # Quality never decides whether a race is shown (Andrew, 2026-10-14): fairness is about the parameters
    # being set the same on both arms. Both arms' quality is always recorded and shown beside the time
    # (quality_comparison); it is for judging changes to our own algorithms, and it is fine for us to be better.
    # Different executed iteration counts are expected for different solvers; receipts stay as provenance.
    po, pt = _parameters(race, ours), _parameters(race, opp)
    exceptions = list((race.get("params") or {}).get("exceptions") or [])
    exceptions.extend((opp.get("measurement") or {}).get("parameter_exceptions") or [])
    allowed = {e.get("param") for e in exceptions if e.get("arm") == opp.get("arm") and e.get("reason")}
    for key in sorted(set(po) & set(pt) - {"seed"}):
        if key in allowed:
            continue
        if po[key] is None or pt[key] is None:
            missing.append("unresolved setting: " + key)
        elif po[key] != pt[key] and not _same_spelling(po[key], pt[key]):
            bad.append("setting %s differs: %r vs %r" % (key, po[key], pt[key]))
    for cell in (ours, opp):
        m = cell.get("measurement")
        if m:
            if m.get("completeness") != "complete":
                missing.extend(m.get("missing") or ["incomplete measurement record"])
            if (m.get("evidence_scope") == "results") or (cell is ours and m.get("evidence_scope") == "own-arms"):
                # A record since 2026-12-04 (AGENTS.md "What a run keeps", evidence_scope "results"), ours or an
                # opponent's, and our cell of an own-arms record (2026-11-20) keep no source or run archive: the
                # commit is the record of the source, and the scored output and model hashes stand in the record.
                # Such a cell needs its commit, never an archive. FAIRNESS FIX (2026-12-04 audit): an opponent cell
                # scored after the storage rule changed would otherwise be marked broken for the archive the rule
                # forbids; records of the older "opponent" scope keep their archive checks below.
                if not re.fullmatch(r"[0-9a-f]{40}", str((m.get("source") or {}).get("commit") or "")):
                    missing.append("measurement source commit missing")
                continue
            if any((m.get(k) or {}).get("status") != "verified" for k in ("source", "artifacts")):
                missing.append("measurement source/logs not verified in R2")
            if ((race.get("family") or cell.get("family")) == "classical"
                    and (m.get("retained_outputs") or {}).get("status") != "verified"):
                missing.append("scored classical output bytes lack verified archive membership and digest")
    mo, mt = ours.get("measurement") or {}, opp.get("measurement") or {}
    if mo and mt:
        # FAIRNESS FIX (2026-10-13 audit): neural dataset labels used the
        # whole wheel hash, which changes for unrelated packaging/repairs.
        # Preserve both original labels; exact typed input-array digests can
        # prove the input bytes unchanged without reracing valid opponents.
        if ((mo.get("dataset") or {}).get("identity") != (mt.get("dataset") or {}).get("identity")
                and not same_neural_input_bytes(race, ours, opp)):
            bad.append("different dataset identity")
        if mo.get("shape") and mt.get("shape") and mo["shape"] != mt["shape"]:
            bad.append("different measured input shape")
    # FAIRNESS FIX (2026-11-18 audit, lane fx-harness): train-test-split, resample, resample-indices, the
    # model_selection lanes and radius-neighbors copied, cast and reduced their outputs INSIDE every arm's clock; the
    # harness now does it after the clock and stamps the cell (harness_clock, "... (all arms)"). A stored opponent
    # cell timed before carries harness work our new cell does not: a harness-written difference in the work, so
    # the pair is BROKEN until the opponent job scores that arm again. A stamp ending "(our arm)" changed only our
    # clock (the opponents never held that work) and never makes a pair unfair.
    hc = opponent_rescore_owed(ours) or ""
    if hc and (opp.get("harness_clock") or "") != hc:
        bad.append("harness clock differs: ours %r, opponent %r (stored before the 2026-11-18 harness fix; "
                   "re-score the opponent)" % (hc, opp.get("harness_clock")))
    clock = BC.pair_ratio(BC.cell_clock(ours), BC.cell_clock(opp), opp)
    # FAIRNESS FIX (2026-10-13 audit): an alternate common clock may be
    # shown diagnostically, but cannot replace the owner's required clock.
    # In particular, missing CuPy copy time cannot admit kernel/kernel.
    # Ours timed WITH the host-to-device copy against an arm timed WITHOUT it charges us extra work only, so the
    # comparison can only understate us (Andrew, 2026-10-14: show these rows, labelled). The reverse mix stays out.
    conservative = (clock["kind"] == "mixed" and BC.cell_clock(ours).get("stored") == BC.WHOLE
                    and BC.cell_clock(opp).get("stored") == BC.KERNEL)
    if clock["kind"] != "preferred" and not conservative:
        missing.append("required %s/%s timing boundary not derivable: %s" %
                       (clock["preferred"], clock["preferred"], clock["label"]))
    return bad, missing, bool(po and pt and (set(po) & set(pt) - {"seed"}))


def fairness_rule(race, mode, phase, today, prior=None):
    """The entry for a row no audit covers, or None when there is no row (no our cell, or no completed opponent that
    is not excluded)."""
    cells = phase_cells(race, phase)
    all_own = [c for c in cells if is_own(c, mode)]
    ours = next(iter(all_own), None)
    excluded = set((race.get("opponents_excluded") or {}).get("arms") or [])
    # A timed opponent whose scorer failed is judged (INSUFFICIENT, "quality not scored"), not silently dropped.
    opps = [c for c in cells if c.get("mode") == "opponent" and (completed(c) or timed_not_scored(c))
            and c.get("arm") not in excluded]
    if ours is None:
        return None
    judged, admitted, paired_own = {}, [], {}
    def batch(c):
        return c.get("batch"), c.get("batch_rows")
    for arm in sorted({c["arm"] for c in opps}):
        group = [c for c in opps if c["arm"] == arm]
        # smoke-fixes r13: on a paired race only the own configuration paired with this opponent
        our_cells = own_cells_for(all_own, arm)
        mine = next(iter(our_cells), ours)
        opp = next((c for c in group if batch(c) == batch(mine)), group[0])
        arm = opp["arm"]
        bad, missing, readback = [], [], True
        quality_checks, timing_checks = [], []
        if not our_cells:
            missing.append("no own configuration is paired with this opponent (tools/board_pairing.py)")
            readback = False
        for candidate in (group if our_cells else ()):
            own = next((c for c in our_cells if batch(c) == batch(candidate)), None)
            if own is None:
                missing.append("no matching inference batch")
                continue
            quality_checks.append(dict(batch=candidate.get("batch"),
                                       **BQ.compare(own, candidate)))
            timing_checks.append(dict(batch=candidate.get("batch"), batch_rows=candidate.get("batch_rows"),
                **BC.pair_ratio(BC.cell_clock(own), BC.cell_clock(candidate), candidate)))
            problems, gaps, checked = _pair_problems(race, own, candidate)
            bad.extend(problems); missing.extend(gaps); readback = readback and checked
        if any(not any(batch(c) == batch(o) for c in group) for o in our_cells):
            missing.append("opponent lacks a matching batch")
        # Historical hand verdicts judged rows, not an explicit per-arm map.
        # A problem in our result (or an unscoped old finding) cannot be cured
        # by silently choosing a different opponent. A later audit can scope it.
        hand = prior and not prior.get("rule") and (prior.get("opponent") == arm or
            (prior.get("verdict") in ("UNFAIR", "SUSPECT", "INSUFFICIENT") and prior.get("scope") != "opponent"))
        old_pair = ((prior or {}).get("opponents") or {}).get(arm)
        if old_pair and old_pair.get("audit"):
            hand = old_pair
        else:
            hand = prior if hand else None
        # A stored verdict that rests only on quality no longer holds (2026-10-14: quality is shown, never gated).
        if hand and hand.get("verdict") in ("UNFAIR", "SUSPECT", "INSUFFICIENT") and str(hand.get("reason", "")).strip() and all(
                re.match(r"(quality outside declared margin|recorded quality failure|comparable quantitative "
                         r"quality evidence)", clause.strip())
                for clause in str(hand.get("reason", "")).split(";") if clause.strip()):
            hand = None
        # Retire only a precisely scoped obsolete count-only finding. Compound
        # findings (settings, harness code, data, etc.) still require review.
        superseded = None
        if (hand and re.fullmatch(r"iterations differ: ours [\d.]+, [\w-]+ [\d.]+", hand.get("reason", ""))
                and readback and race.get("params_check") == "MATCHED"):
            superseded, hand = hand, None
        if bad:
            verdict, reason = "UNFAIR", "; ".join(bad)
        elif missing:
            verdict, reason = "INSUFFICIENT", "; ".join(sorted(set(missing)))
        elif hand and hand.get("verdict") in ("UNFAIR", "SUSPECT", "INSUFFICIENT"):
            verdict, reason = hand["verdict"], hand.get("reason", "audit unresolved")
        elif hand and hand.get("verdict") in ("FAIR", "TIE", "MATCHED") and hand.get("evidence"):
            verdict, reason = hand["verdict"], hand.get("reason", "retained supported audit")
        elif readback and (race.get("params_check") == "MATCHED" or
                           (ours.get("measurement") and opp.get("measurement"))):
            verdict, reason = "MATCHED", "recorded effective settings match"
        else:
            verdict, reason = "INSUFFICIENT", "no supported audit or matched effective settings for this pairing"
        row = dict(verdict=verdict, reason=reason, rerace="" if verdict in ("FAIR", "TIE", "MATCHED") else "x")
        row["quality_comparison"] = quality_checks
        # display only (Andrew, 2026-10-14: quality is shown, never gated): a cell whose scorer failed or never
        # ran reads "quality not scored (scorer failed)", never "recorded quality failure"
        not_scored = sorted({n for q in quality_checks for n in q.get("not_scored") or []})
        if not_scored:
            row["quality_note"] = "; ".join(not_scored)
        own_main = next((c for c in our_cells if batch(c) == batch(opp)), our_cells[0]) if our_cells else None
        paired_own[arm] = own_main
        row["timing_comparison"] = (BC.pair_ratio(BC.cell_clock(own_main), BC.cell_clock(opp), opp)
                                    if own_main is not None else
                                    dict(value=None, kind="unpaired", preferred=None,
                                         label="no own configuration is paired with this opponent"))
        if own_main is not None and own_main.get(PAIR.PAIRS_FIELD) is not None:
            row["ours_arm"] = own_main.get("arm")
        row["timing_comparisons"] = timing_checks
        if superseded:
            row["superseded_iteration_audit"] = superseded
        if hand:
            row.update({k: hand[k] for k in ("audit", "evidence", "date") if k in hand})
        judged[arm] = row
        if not row["rerace"]:
            admitted.append(opp)
    best = max([c for c in admitted if c.get("device") == "gpu"] or admitted,
               key=lambda c: judged[c["arm"]]["timing_comparison"]["value"]) if admitted else None
    best_own = paired_own.get(best["arm"]) if best else None
    ratio = (judged[best["arm"]]["timing_comparison"]["value"]
             if best and best_own is not None and (completed(best_own) or timed_not_scored(best_own)) else None)
    entry = {"rule": "race_fairness.fairness_rule (%s, shown not gated; %s, 2026-10-14)" % (BQ.POLICY, BC.POLICY), "date": today, "opponent": best.get("arm") if best else None,
             "ours_over_theirs": round(ratio, 3) if ratio is not None else None,
             "pairing": pairing(race, mode, phase), "opponents": judged,
             "admitted_opponents": [c["arm"] for c in admitted]}
    if best is None:
        entry.update(verdict="UNFAIR" if any(e["verdict"] == "UNFAIR" for e in judged.values()) else "INSUFFICIENT",
                     rerace="x", reason="no opponent with sufficient valid comparison evidence")
    else:
        accepted = judged[best["arm"]]
        entry.update(verdict=accepted["verdict"], rerace="", reason=accepted["reason"])
        if ratio is not None and TIE_BAND[0] <= ratio <= TIE_BAND[1]:
            entry["verdict"] = "TIE"
    return entry


def apply(board, prev=None, today=None, upgrade_legacy=False):
    """Mark every row of every race of `board` (rules 1-3). `prev`: the previous version of the board, whose audit
    entries and exclusions carry over while unchanged (None: the board's own). Returns the races marked "x"."""
    today = today or datetime.date.today().isoformat()
    prev = board if prev is None else prev
    modes = (board.get("config") or {}).get("modes") or ["identical"]
    marked = 0
    for section in ("races", "extra_races"):
        for rid, rr in ((board.get(section) or {}).items()):
            if lane_class(rr.get("lane")):          # rule 1c: not a race, never shown or raced
                _mark_not_a_race(rr, modes, today)
                marked += 1
                continue
            prev_rr = (((prev or {}).get("races") or {}).get(rid)
                       or ((prev or {}).get("extra_races") or {}).get(rid) or {})
            old = prev_rr.get("audit") or {}
            for entry in prev_rr.get("audit_history") or []:
                history = rr.setdefault("audit_history", [])
                if entry not in history:
                    history.append(entry)
            old_ex = rr.get("opponents_excluded") or prev_rr.get("opponents_excluded")
            basis = exclusion_basis(rr)
            if old_ex and (old_ex.get("basis") == basis or (upgrade_legacy and not old_ex.get("basis"))):
                rr["opponents_excluded"] = json.loads(json.dumps(old_ex))
                _drop_slow_host_exclusions(rr)
            elif old_ex:
                rr.pop("opponents_excluded", None)
            exclude(rr, today)
            if rr.get("opponents_excluded"):
                rr["opponents_excluded"]["basis"] = basis
            audit = {}
            for mode in modes:
                for phase in ("fit", "infer"):
                    key = "%s/%s" % (mode, phase)
                    entry = old.get(key)
                    keep = entry and entry.get("pairing") == pairing(rr, mode, phase)
                    if (entry and not keep and entry.get("pairing") == pairing(prev_rr, mode, phase)
                            and pairing(rr, mode, phase, True) == pairing(prev_rr, mode, phase, True)):
                        keep = True
                    if upgrade_legacy and entry and entry.get("pairing") == legacy_pairing(rr, mode, phase):
                        keep = True
                        history = rr.setdefault("audit_history", [])
                        archived = dict(entry, row=key)
                        if archived not in history:
                            history.append(archived)
                    prior = entry if keep else None
                    if (entry and not keep and entry.get("pairing") == pairing(prev_rr, mode, phase)):
                        # Adding another opponent must not erase an unchanged
                        # supported per-arm audit. Recheck every arm's quality
                        # and clocks below; never transfer a row-wide finding.
                        unchanged = {}
                        field = "cells" if phase == "fit" else "infer_cells"
                        for arm, finding in (entry.get("opponents") or {}).items():
                            if not (finding.get("audit") and finding.get("evidence")
                                    and finding.get("verdict") in ("FAIR", "TIE", "MATCHED")):
                                continue
                            subsets = [dict(r, **{field: [c for c in phase_cells(r, phase)
                                if c.get("arm") == arm or (is_own(c, mode) and PAIR.pairs(c, arm))]})
                                for r in (rr, prev_rr)]
                            if pairing(subsets[0], mode, phase, True) == pairing(subsets[1], mode, phase, True):
                                unchanged[arm] = finding
                        if unchanged:
                            prior = {"opponents": unchanged}
                    if entry and (not keep or BQ.POLICY not in entry.get("rule", "")):
                        history = rr.setdefault("audit_history", [])
                        if entry not in history:
                            history.append(entry)
                    entry = fairness_rule(rr, mode, phase, today, prior=prior)
                    if entry:
                        audit[key] = entry
            if audit:
                rr["audit"] = audit
            else:
                rr.pop("audit", None)
            if any(e.get("rerace") == "x" for e in audit.values()):
                rr["rerace"] = "x"
                marked += 1
            else:
                rr.pop("rerace", None)
    return marked


def review(board):
    """Warning signs on rows still shown, for a human to judge: (lane, dataset, key, signs)."""
    out = []
    for section in ("races", "extra_races"):
        for rr in ((board.get(section) or {}).values()):
            excluded = set((rr.get("opponents_excluded") or {}).get("arms") or [])
            for key, e in sorted((rr.get("audit") or {}).items()):
                if e.get("rerace") == "x":
                    continue
                mode, phase = key.split("/")
                cells = phase_cells(rr, phase)
                opp = next((c for c in cells if c.get("arm") == e.get("opponent")), None)
                ours = next(iter(own_cells_for([c for c in cells if is_own(c, mode)],
                                               e.get("opponent"))), None)
                if ours is None or opp is None or opp.get("arm") in excluded:
                    continue
                signs = []
                r = e.get("ours_over_theirs")
                if isinstance(r, (int, float)) and (r < 0.2 or r > 20):
                    signs.append("extreme ratio %.3g" % r)
                qo, qt = ours.get("quality") or {}, opp.get("quality") or {}
                for k in ("accuracy", "r2", "auc", "logloss", "inertia", "explained_variance_ratio_sum", "mean_log_likelihood"):
                    a, b = qo.get(k), qt.get(k)
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and max(abs(a), abs(b)) > 0:
                        if abs(a - b) / max(abs(a), abs(b)) > 0.05:
                            signs.append("quality %s %.4g vs %.4g" % (k, a, b))
                        break
                times = ours.get("times_ms") or []
                med = ours.get("median_ms")
                if times and isinstance(med, (int, float)) and all(abs(t - med) > 1e-6 * max(1, med) for t in times):
                    signs.append("our median is not among our timed rounds")
                if e.get("verdict") == "UNCHECKED":
                    signs.append("no audit")
                if signs:
                    out.append((rr.get("lane"), rr.get("dataset"), key, e.get("verdict"), signs))
    return out


def _load(path):
    raw = open(path).read()
    board = json.loads(raw)
    second = raw.split("\n")[1] if "\n" in raw else ""
    fmt = dict(indent=len(second) - len(second.lstrip()) or None, tail="\n" if raw.endswith("\n") else "",
               sort=json.dumps(board, indent=len(second) - len(second.lstrip()) or None, sort_keys=True,
                               default=str) + ("\n" if raw.endswith("\n") else "") == raw)
    return board, raw, fmt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("boards", nargs="+")
    ap.add_argument("--check", action="store_true", help="print what would change; write nothing")
    ap.add_argument("--review", action="store_true", help="list warning signs on rows still shown")
    ap.add_argument("--date", default=datetime.date.today().isoformat())
    ap.add_argument("--upgrade-legacy-audits", action="store_true",
                    help="explicitly bind existing supported hand audits to the current full evidence (no measurements)")
    args = ap.parse_args(argv)
    for path in args.boards:
        board, raw, fmt = _load(path)
        if args.review:
            rows = review(board)
            print("%s: %d shown rows with warning signs" % (path, len(rows)))
            for lane, ds, key, verdict, signs in rows:
                print("  %-22s %-14s %-15s %-9s %s" % (lane, ds, key, verdict, "; ".join(signs)))
            continue
        before = json.loads(raw)
        marked = apply(board, None, args.date, upgrade_legacy=args.upgrade_legacy_audits)
        changed = []
        for section in ("races", "extra_races"):
            for rid, rr in (board.get(section) or {}).items():
                old = (before.get(section) or {}).get(rid) or {}
                for key, e in (rr.get("audit") or {}).items():
                    o = (old.get("audit") or {}).get(key) or {}
                    if (o.get("verdict"), o.get("rerace")) != (e.get("verdict"), e.get("rerace")):
                        changed.append((rr.get("lane"), rr.get("dataset"), key, o.get("verdict"), e.get("verdict")))
                if (old.get("opponents_excluded") or {}).get("arms") != (rr.get("opponents_excluded") or {}).get("arms"):
                    changed.append((rr.get("lane"), rr.get("dataset"), "excluded arms",
                                    (old.get("opponents_excluded") or {}).get("arms"),
                                    (rr.get("opponents_excluded") or {}).get("arms")))
        print("%s: %d races marked x, %d changes" % (path, marked, len(changed)))
        for ch in changed[:60]:
            print("  %-22s %-14s %-15s %s -> %s" % ch)
        if not args.check:
            text = json.dumps(board, indent=fmt["indent"], sort_keys=fmt["sort"], default=str) + fmt["tail"]
            with open(path + ".tmp", "w") as fh:
                fh.write(text)
            os.replace(path + ".tmp", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

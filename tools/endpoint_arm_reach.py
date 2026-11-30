#!/usr/bin/env python3
"""Every numerical public endpoint has a fault arm that reaches ITS code, on every side it runs.

Lane arms-all-api-1 (2026-11-30), from coverage-audit-1's build_coverage.py. Andrew (2026-11-30): "we should add in
verification lanes with fault injection on all of our exposed api for identical mode."

`tools/verification_endpoints.py --check` proves each numerical endpoint is LINKED: one of its lanes names an arm on
every required side. Linked is weaker than reached: an arm named on a lane for another class of that lane does not
change code this endpoint executes. This tool adds the reach test, per endpoint and side:

  direct    a file the arm's patch changes is in the source map (`lane_select.lane_sources`) of one of the
            endpoint's lanes, and the arm names that lane on that side;
  class     the endpoint's lanes are all generic-mechanism lanes (`GENERIC_LANE_PREFIXES`: they walk the public
            registry by name, so the static source map cannot see the classes they fit), a row of
            `tools/identity_lanes/generic_class_arms.tsv` (lane, class, side, arm, why) declares that the arm's fault
            moves what that generic lane hashes for that class (a one-ulp fault moves fitted attributes and
            continuous answers, rarely a classifier's labels: the row says which value moves), the arm names the
            lane on that side, AND the arm reaches (directly or reviewed) an answering endpoint of the same class
            (`ANSWER_OPS`: fit, predict, transform ...) through that class's own lanes. A generic lane digests a
            whole group, so the sabotage gate cannot see one class miss: the declaration is the per-class claim,
            and the class's own lane proves the fault runs in that class's code;
  reviewed  a row of `tools/identity_lanes/arm_reach_review.tsv` (arm, lane, side, symbol, evidence) states that
            the lane's public call reaches the patched symbol where the source map does not follow the route
            (a door dispatching by operation number, a host route chosen at run time). The row is checked, not
            trusted: the arm must exist, name the lane on that side, and its patch must still change a hunk in
            the function `symbol` (its `@@ ... def symbol` header or a changed line inside it), so a renamed or
            moved body drops the credit and --check fails.

Patch headers: a `+++ b/<path>` line may carry a tab and a timestamp (diff -u output); the path ends at the tab
(build_coverage.py kept the timestamp in the path, so 21 arms never matched a source map: fixed here).

Usage (orchestrator; a lane runs nothing):

    python3 tools/endpoint_arm_reach.py --out DIR [--sides <smoke>/lanes/SIDES.tsv] [--check]

Writes DIR/coverage.tsv (one row per endpoint: lanes, sides, linked and reaching arms per side, reach kind),
DIR/arms.tsv (one row per arm: files, lanes, whether any named lane's map holds a file or a review row credits it)
and DIR/summary.txt (counts and lists). --check exits 1 when a numerical endpoint has no reaching arm on a side it
is required on (both sides, or the one side `endpoint_device_scope.tsv` names) and that side is not declared
not-applicable for every one of its lanes in SIDES.tsv (when given); the failures are printed, one per line.

Serial by nature: one pass over about 5,000 endpoint rows in memory after the census build and the lane source map,
which `verification_endpoints.build()` and `lane_select.lane_sources()` own (and memoize); splitting the pass would
cost more in process start than it computes.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
REVIEW = ROOT / "tools" / "identity_lanes" / "arm_reach_review.tsv"
REVIEW_FIELDS = ("arm", "lane", "side", "symbol", "evidence")
GENERIC_CLASSES = ROOT / "tools" / "identity_lanes" / "generic_class_arms.tsv"
GENERIC_CLASS_FIELDS = ("lane", "class", "side", "arm", "why")

#: Lanes that walk the public registry by name (tools/identity_lanes/generic.py, checks_generic.py): the source map
#: cannot name the classes they fit, so their reach is taken from the class's own lanes (the `class` rule).
GENERIC_LANE_PREFIXES = ("generic-", "check-generic-")

#: The operations through which a class's own lanes run its arithmetic. An arm that reaches one of them for class C
#: runs in a generic lane that fits and answers C.
ANSWER_OPS = frozenset({
    "fit", "predict", "transform", "fit_predict", "fit_transform", "predict_proba", "predict_log_proba",
    "decision_function", "score_samples", "forecast", "kneighbors", "apply", "search", "train", "encode",
    "decode", "factor", "solve", "partial_fit",
})


def patch_files(patch_text):
    """The files a patch changes, from its `+++ b/<path>` lines; a tab ends the path (diff -u timestamps)."""
    out = []
    for line in patch_text.splitlines():
        m = re.match(r"^\+\+\+ b/([^\t]+)", line)
        if m:
            out.append(m.group(1).strip())
    return out


_DEF_RE = re.compile(r"^\s*(?:@\w+\s+)*(?:def|fn|struct)\s+([A-Za-z_][A-Za-z0-9_]*)")


def _enclosing(lines, index):
    """The name of the nearest `def` / `fn` / `struct` at or above 0-based line `index` of a file."""
    for i in range(min(index, len(lines) - 1), -1, -1):
        m = _DEF_RE.match(lines[i])
        if m:
            return m.group(1)
    return None


def _hunks(patch_text):
    """[(path, old_start, header_name, [(kind, text), ...])] of a unified diff."""
    out, path = [], None
    for line in patch_text.splitlines():
        if line.startswith("+++ "):
            m = re.match(r"^\+\+\+ b/([^\t]+)", line)
            path = m.group(1).strip() if m else None
            continue
        if line.startswith(("--- ", "diff ", "index ", "\\")):
            continue
        if line.startswith("@@"):
            m = re.search(r"@@[^@]*@@\s*(?:[\w@\[\]]+\s+)*(?:def|fn|struct)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
            h = re.match(r"^@@ -(\d+)", line)
            out.append((path, int(h.group(1)) if h else 1, m.group(1) if m else None, []))
            continue
        if out and line[:1] in (" ", "+", "-"):
            out[-1][3].append((line[:1], line[1:]))
        elif out and line == "":
            out[-1][3].append((" ", ""))
    return out


def _locate(lines, old, hint):
    """0-based index of the hunk's old-side block in the clean file: the exact block nearest the header's line
    (a patch applies at an offset when the file moved), else the header's line."""
    if not old:
        return max(hint, 0)
    best = None
    first = old[0]
    for i, text in enumerate(lines):
        if text == first and lines[i:i + len(old)] == old:
            if best is None or abs(i - hint) < abs(best - hint):
                best = i
    return best if best is not None else max(hint, 0)


def patch_symbols(patch_text, root=None):
    """The function names a patch changes code in. Per changed line: the nearest `def` / `fn` the hunk's own
    context opened above it, else the `@@ ... def NAME` hunk header, and (with `root`) the nearest definition
    above that line in the clean file, found by locating the hunk's old-side lines in the file (the line numbers
    of a patch go stale as the file moves; `git apply` applies at an offset), which also names the function of a
    hunk whose header and context carry none."""
    names, files = set(), {}
    for path, old_start, header, body in _hunks(patch_text):
        current = header
        lines = None
        if root is not None and path:
            if path not in files:
                try:
                    files[path] = (Path(root) / path).read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    files[path] = []
            lines = files[path]
        old = [text for kind, text in body if kind in (" ", "-")]
        pos = _locate(lines, old, old_start - 1) if lines else old_start - 1
        k = 0  # old-side lines passed so far
        for kind, text in body:
            m = _DEF_RE.match(text)
            if m:
                current = m.group(1)
            if kind in ("+", "-"):
                if current:
                    names.add(current)
                if lines:
                    # a removed line is old line pos + k; an added one sits after old line pos + k - 1
                    at = pos + k if kind == "-" else pos + k - 1
                    found = _enclosing(lines, at) if at >= 0 else None
                    if found:
                        names.add(found)
            if kind in (" ", "-"):
                k += 1
    return names


def read_sides(path):
    sides = defaultdict(dict)  # lane -> side -> (state, detail)
    if not path:
        return sides
    with open(path, encoding="utf-8") as fh:
        next(fh, None)
        for line in fh:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 3:
                continue
            sides[cols[0]][cols[1]] = (cols[2], cols[3] if len(cols) > 3 else "")
    return sides


def read_exclude(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, _, why = line.partition("\t")
        out[name.strip()] = why.strip()
    return out


def read_review(path, arms, patch_text, sides_of, root=None):
    """(arm, lane, side) -> evidence, for the review rows that still hold; and the rows that do not, with why."""
    credit, stale = {}, []
    if not path.exists():
        return credit, stale
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != len(REVIEW_FIELDS):
            stale.append(f"{path.name}:{n}: {len(cols)} columns, expected {len(REVIEW_FIELDS)}")
            continue
        row = dict(zip(REVIEW_FIELDS, cols))
        arm = arms.get(row["arm"])
        if row["lane"].startswith(GENERIC_LANE_PREFIXES):
            # a generic lane fits every class of its group: a lane-level row would credit the arm to all of them
            stale.append(f"{path.name}:{n}: {row['lane']} is a generic lane; it is credited per class, never by review")
        elif arm is None:
            stale.append(f"{path.name}:{n}: arm {row['arm']} is not in the arm table")
        elif row["lane"] not in arm["lanes"]:
            stale.append(f"{path.name}:{n}: arm {row['arm']} does not name lane {row['lane']}")
        elif row["side"] not in sides_of(arm):
            stale.append(f"{path.name}:{n}: arm {row['arm']} does not fault the {row['side']} side")
        elif row["symbol"] not in patch_symbols(patch_text.get(row["arm"], ""), root):
            stale.append(f"{path.name}:{n}: the patch of {row['arm']} no longer changes {row['symbol']}")
        elif not row["evidence"].strip():
            stale.append(f"{path.name}:{n}: no evidence")
        else:
            credit[(row["arm"], row["lane"], row["side"])] = row["evidence"]
    return credit, stale


def read_generic_classes(path, arms, sides_of):
    """(lane, class, side) -> {arm: why} for the declarations that still hold, and the ones that do not."""
    out, stale = defaultdict(dict), []
    if not path.exists():
        return out, stale
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != len(GENERIC_CLASS_FIELDS):
            stale.append(f"{path.name}:{n}: {len(cols)} columns, expected {len(GENERIC_CLASS_FIELDS)}")
            continue
        row = dict(zip(GENERIC_CLASS_FIELDS, cols))
        arm = arms.get(row["arm"])
        if not row["lane"].startswith(GENERIC_LANE_PREFIXES):
            stale.append(f"{path.name}:{n}: {row['lane']} is not a generic lane")
        elif arm is None:
            stale.append(f"{path.name}:{n}: arm {row['arm']} is not in the arm table")
        elif row["lane"] not in arm["lanes"] or row["side"] not in sides_of(arm):
            stale.append(f"{path.name}:{n}: arm {row['arm']} does not name {row['lane']} on the {row['side']} side")
        elif not row["why"].strip():
            stale.append(f"{path.name}:{n}: no why")
        else:
            out[(row["lane"], row["class"], row["side"])][row["arm"]] = row["why"]
    return out, stale


def public_state(row, exclude):
    names = [row.get("public") or ""] + list(row.get("aliases") or [])
    op = (row.get("op") or "").split(":", 1)[0]
    for name in names:
        parts = name.split(".")
        for i, part in enumerate(parts):
            for key in (part, part + "." + op, ".".join(parts[1:i + 1])):
                if key in exclude:
                    return f"excluded ({key}: {exclude[key]})"
    top = [n for n in names if n.count(".") == 1 and not n.split(".")[1].startswith("_")]
    if top:
        return "yes (" + top[0] + ")"
    sub = [n for n in names if not any(p.startswith("_") for p in n.split(".")[1:])]
    if sub:
        return "yes (" + sorted(sub, key=len)[0] + ")"
    return "no (" + (row.get("public") or "?") + ")"


def side_state(lanes, side, sides):
    if not lanes:
        return "no lane"
    states = [(lane, sides.get(lane, {}).get(side)) for lane in lanes]
    if not any(s for _, s in states):
        return "not in SIDES"
    for want in ("ok", "refused", "divergent", "invalid", "missing", "not-run"):
        hit = [lane for lane, s in states if s and s[0] == want]
        if hit:
            return want if want == "ok" else f"{want} ({hit[0]})"
    first = next(s for _, s in states if s and s[0] == "n/a")
    return "n/a (" + first[1][:160] + ")"


def split_endpoint(name):
    cls, _, op = name.rpartition(".")
    return cls, op.split(":", 1)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--sides", type=Path, help="a smoke's lanes/SIDES.tsv (lane, side, state, detail)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--endpoints-json", type=Path, help="a `verification_endpoints.py --json` dump to reuse")
    ap.add_argument("--check", action="store_true", help="exit 1 when an endpoint side has no reaching arm")
    args = ap.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "tools"))
    os.chdir(root)
    if args.endpoints_json:
        data = json.loads(args.endpoints_json.read_text())
    else:
        import verification_endpoints
        data = verification_endpoints.build()
    import coverage_sabotage
    import lane_select
    arms = coverage_sabotage.arms()
    sources = lane_select.lane_sources()[0]
    lane_files = {lane: {str(f)[len(str(root)) + 1:] if str(f).startswith(str(root)) else str(f) for f in fs}
                  for lane, fs in sources.items()}
    sides = read_sides(args.sides)
    exclude = read_exclude(root / "docs-site/api_exclude.txt")

    patch_text, arm_files = {}, {}
    for name, arm in arms.items():
        try:
            patch_text[name] = (root / arm["patch"]).read_text(encoding="utf-8", errors="replace")
        except OSError:
            patch_text[name] = ""
        arm_files[name] = patch_files(patch_text[name]) or ["<patch missing>"]
    review, stale = read_review(root / REVIEW.relative_to(ROOT), arms, patch_text, coverage_sabotage.arm_sides, root)
    declared, stale_classes = read_generic_classes(root / GENERIC_CLASSES.relative_to(ROOT), arms,
                                                   coverage_sabotage.arm_sides)
    stale += stale_classes

    by_lane_side = defaultdict(list)  # (lane, side) -> [arm]
    for name, arm in arms.items():
        for side in coverage_sabotage.arm_sides(arm):
            for lane in arm["lanes"]:
                by_lane_side[(lane, side)].append(name)

    def direct(arm, lane, side):
        return (side in coverage_sabotage.arm_sides(arms[arm]) and lane in arms[arm]["lanes"]
                and (any(f in lane_files.get(lane, ()) for f in arm_files[arm]) or (arm, lane, side) in review))

    endpoints = data["endpoints"]
    # class -> side -> arms that directly reach one of the class's answering endpoints through its own lanes
    class_reach = defaultdict(lambda: defaultdict(set))
    for ep in endpoints:
        cls, op = split_endpoint(ep["endpoint"])
        if op not in ANSWER_OPS:
            continue
        for lane in ep.get("lanes") or ():
            if lane.startswith(GENERIC_LANE_PREFIXES):
                continue
            for side in ("gpu", "cpu"):
                for arm in by_lane_side.get((lane, side), ()):
                    if direct(arm, lane, side):
                        class_reach[cls][side].add(arm)

    rows, counts, lists = [], Counter(), defaultdict(list)
    reached_arms = set()
    for ep in endpoints:
        name, status, lanes = ep["endpoint"], ep["status"], sorted(ep.get("lanes") or [])
        required = ep.get("required_native_fault_sides") or ([] if status == "not_numerical" else ["cpu", "gpu"])
        generic = bool(lanes) and all(lane.startswith(GENERIC_LANE_PREFIXES) for lane in lanes)
        cls, _ = split_endpoint(name)
        cells = {}
        for side in ("gpu", "cpu"):
            state = side_state(lanes, side, sides) if sides else "-"
            if status != "not_numerical" and side not in required:
                state = "n/a (scope: " + (ep.get("device_scope_reason") or "") + ")"
            linked = sorted({a for lane in lanes for a in by_lane_side.get((lane, side), ())})
            reach, kind = [], {}
            for a in linked:
                if any(direct(a, lane, side) for lane in lanes):
                    reach.append(a)
                    kind[a] = "reviewed" if not any(
                        f in lane_files.get(lane, ()) for lane in lanes if lane in arms[a]["lanes"]
                        for f in arm_files[a]) else "direct"
                elif generic and a in class_reach[cls][side] and any(
                        a in declared.get((lane, cls.split(".", 1)[-1], side), {}) for lane in lanes):
                    reach.append(a)
                    kind[a] = "class"
            reached_arms.update(reach)
            cells[side] = (state, linked, reach, kind)
        g, c = cells["gpu"], cells["cpu"]
        rows.append([name, status, public_state(ep, exclude), ",".join(lanes) or "-", g[0], c[0],
                     "+".join(required) or "-",
                     ";".join(f"{a}({','.join(arm_files[a])})" for a in g[1]) or "-",
                     ";".join(f"{a}({','.join(arm_files[a])})" for a in c[1]) or "-",
                     ",".join(f"{a}[{g[3][a]}]" for a in g[2]) or "-",
                     ",".join(f"{a}[{c[3][a]}]" for a in c[2]) or "-"])
        if status == "not_numerical":
            counts["not_numerical"] += 1
            continue
        counts["numerical"] += 1
        if not lanes:
            counts["no_lane"] += 1
            lists["no_lane"].append(name)
            continue
        for side in required:
            state, linked, reach, _ = cells[side]
            declared_na = bool(sides) and state.startswith("n/a") and not state.startswith("n/a (scope")
            if declared_na:
                counts[f"declared_na_{side}"] += 1
                continue
            if not linked:
                counts[f"no_arm_{side}"] += 1
                lists[f"no_arm_{side}"].append(f"{name} (lanes {','.join(lanes)})")
            elif not reach:
                counts[f"linked_no_reach_{side}"] += 1
                lists[f"linked_no_reach_{side}"].append(f"{name} (lanes {','.join(lanes)}; linked {','.join(linked)})")
            else:
                counts[f"reached_{side}"] += 1

    unreached = sorted(a for a in arms if not any(direct(a, lane, s) for lane in arms[a]["lanes"]
                                                  for s in coverage_sabotage.arm_sides(arms[a])))
    args.out.mkdir(parents=True, exist_ok=True)
    head = ["endpoint", "status", "public", "lanes", "gpu_side", "cpu_side", "required_sides", "arms_gpu(file)",
            "arms_cpu(file)", "reach_gpu[kind]", "reach_cpu[kind]"]
    (args.out / "coverage.tsv").write_text("\n".join("\t".join(r) for r in [head] + rows) + "\n")
    (args.out / "arms.tsv").write_text("arm\tside\tfiles\tlanes\treached_by_a_named_lane\n" + "\n".join(
        f"{n}\t{a['side']}\t{','.join(arm_files[n])}\t{','.join(a['lanes'])}\t{'no' if n in unreached else 'yes'}"
        for n, a in sorted(arms.items())) + "\n")
    out = [f"endpoints {len(rows)}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
           f"arms {len(arms)}; arms no named lane's map (or review row) reaches: {len(unreached)}",
           f"review rows that no longer hold: {len(stale)}"]
    for key in sorted(lists):
        out.append(f"\n## {key} ({len(lists[key])})")
        out.extend(lists[key])
    out.append(f"\n## arms_no_named_lane_reaches ({len(unreached)})")
    out.extend(f"{a} ({','.join(arm_files[a])}; lanes {','.join(arms[a]['lanes'])})" for a in unreached)
    out.append(f"\n## stale_review_rows ({len(stale)})")
    out.extend(stale)
    (args.out / "summary.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out[:3]))
    if args.check:
        failures = [f"{k}: {item}" for k in sorted(lists) for item in lists[k]] + [f"stale review: {s}" for s in stale]
        if failures:
            print("\n".join(failures))
            print(f"endpoint_arm_reach --check: {len(failures)} failures", file=sys.stderr)
            sys.exit(1)
        print("endpoint_arm_reach --check: every required endpoint side has a reaching arm")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Read-only freshness checks. Keys omit results and documentation. A release
also checks the byte-LM record against the actual bound column keys."""
import concurrent.futures
import json
from pathlib import Path

import evidence_record as er
import byte_lm_evidence as lm

REQUIRED = set(lm.COLUMNS)


def read(path):
    return json.loads(path.read_text())


def check_table(name, folder):
    table = read(folder / "table.json")
    if table["problems"] or table["stamp"]["identical"] is not True:
        return "failed", "comparison reported differences"
    columns = table["columns"]
    if not table["rows"] or not REQUIRED <= {c["device"] for c in columns}:
        return "incomplete", "need CPU and all GPU vendors"
    boxes = [read(p) for p in folder.glob("*/box.json")]
    if not boxes or any(b.get("dirty") is not False or b.get("mode") != "identical" for b in boxes):
        return "incomplete", "missing clean identical run provenance"
    key = er.input_key(name)
    if any(b.get("evidence_key") != key for b in boxes):
        return "stale", "run inputs changed or unstamped"
    if any(not c["library_sha256"] or not any(
            b["device"] == c["device"] and b["library"]["sha256"] == c["library_sha256"]
            for b in boxes) for c in columns):
        return "incomplete", "missing library provenance"
    if name == "custom-models":
        doc = read(folder / "record.json")
        if doc["problems"] or any(c["verdict"] == "DIFFER" for c in doc["claims"]):
            return "failed", "claim differed"
        if not doc["claims"] or any(c["verdict"] != "MATCH" for c in doc["claims"]):
            return "incomplete", "unproven claims"
    else:
        from xlang_identity import LANGS
        if any({c["language"] for c in columns if c["device"] == d} != set(LANGS) for d in REQUIRED):
            return "incomplete", "missing adapter"
        labels = {c["label"] for c in columns}
        for row in table["rows"]:
            if set(row["cells"]) != labels or any(cell["state"] != "ok" for cell in row["cells"].values()):
                return "incomplete", "missing or skipped cells"
    return "current", "complete comparison"


def check_multi(folder):
    key = er.input_key("multi-gpu")
    paths = list(folder.glob("*/record.json"))
    if not paths:
        return "missing", "no device records"
    covered = set()
    for path in paths:
        doc = read(path)
        if doc["status"] != "PASS" or doc["failed"] or any(u["rc"] for u in doc["units"].values()):
            return "failed", str(path)
        if doc.get("evidence_key") != key:
            return "stale", str(path)
        lines = [json.loads(s) for s in (path.parent / "cases.jsonl").read_text().splitlines()]
        if (doc["dirty"] is not False or not lines or len(lines) != doc["cases"]
                or any(c["verdict"] != "MATCH" for c in lines)):
            return "incomplete", "unqualified or skipped cases"
        if doc["devices"] >= 2 and doc["processes"] >= 2:
            covered.add(doc["device"])
    if not covered.intersection({"sm_89", "sm_80", "gfx942", "metal"}):
        return "incomplete", "no multi-device run"
    return "current", "multi-device comparison on " + ",".join(sorted(covered))


def release_keys(records):
    def one(item):
        device, name = item
        record = lm.release_changed.load_record(records / (name + ".record.json.gz"))
        if not record or not record["keys"]:
            raise ValueError(f"no bound release record for {name}")
        return device, lm.unit_keys(record["keys"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=er.usable_cores()) as pool:
        return dict(pool.map(one, lm.COLUMNS.items()))


def check_byte(path, records=None):
    if path.with_name("failure.json").exists():
        return "failed", "latest comparison failed or was interrupted"
    doc = read(path)
    if doc["evidence_key"] != er.input_key("byte-lm"):
        return "stale", "experiment inputs changed"
    if set(doc["runs"]) != REQUIRED or any(set(p) != {"continuous", "resume"} for p in doc["runs"].values()):
        return "incomplete", "missing trajectory or resume"
    lm.validate(doc)
    if records:
        keys = release_keys(records)
        if any(doc["runs"][d]["continuous"]["keys"] != keys[d] for d in REQUIRED):
            return "stale", "release unit keys changed"
    return "current", "all trajectories and handoffs agree"


def status(name, test, records=None):
    folder = er.ROOT / test["record"].split("/<")[0]
    try:
        if name == "byte-lm":
            return check_byte(folder / "record.json", records)
        if name == "multi-gpu":
            return check_multi(folder)
        return check_table(name, folder)
    except FileNotFoundError as exc:
        return "missing", str(exc.filename)
    except (KeyError, TypeError, ValueError, OSError, AttributeError, IndexError) as exc:
        return "failed", str(exc)


def report(args, tests):
    names = list(tests)
    def one(name):
        state, reason = status(name, tests[name], args.records)
        return dict(name=name, state=state, reason=reason, release=name == "byte-lm")
    with concurrent.futures.ThreadPoolExecutor(max_workers=er.usable_cores()) as pool:
        rows = list(pool.map(one, names))
    if args.json:
        print(json.dumps(rows, sort_keys=True))
    else:
        for r in rows:
            print("{name:15} {state:12} {reason}".format(**r))
    return 0


def gate(args):
    """Require a frozen-column comparison locally and recheck its receipt before upload."""
    try:
        head = er.git("rev-parse", "HEAD")
        if not head or not lm.SHA.fullmatch(args.manifest):
            raise ValueError("missing source or candidate manifest")
        if args.candidate:
            receipt = read(args.candidate)
            if receipt["commit"] != head or receipt["manifest"] != args.manifest:
                raise ValueError("receipt belongs to another candidate")
            doc, keys = receipt["record"], receipt["keys"]
        else:
            if (lm.RECORD / "failure.json").exists():
                raise ValueError("latest comparison failed or was interrupted")
            doc = read(lm.RECORD / "record.json")
            keys = release_keys(args.records)
        if doc["evidence_key"] != er.input_key("byte-lm"):
            raise ValueError("stale byte-LM experiment inputs")
        if set(keys) != REQUIRED:
            raise ValueError("missing release column keys")
        lm.validate(doc, keys)
        if args.receipt:
            args.receipt.write_text(json.dumps(dict(commit=head, manifest=args.manifest, keys=keys,
                                                    record=doc), sort_keys=True) + "\n")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        print(f"byte-lm release evidence refused: {exc}")
        return 1
    print("byte-lm release evidence current")
    return 0

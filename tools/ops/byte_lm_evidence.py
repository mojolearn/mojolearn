# SPDX-License-Identifier: Apache-2.0
"""Continuous byte-LM training and checkpoint handoff through the public adapter.

A trajectory is sequential by definition. Run independent columns on their own
hosts concurrently. The cross-machine comparison reads their records in parallel.
The harness owns fixtures and hashes only. All model operations use the core.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import evidence_record as er

sys.path.insert(0, str(er.ROOT / "tools"))
import release_changed

CORPUS = er.ROOT / "src/training/corpus/tinyshakespeare"
RECORD = er.ROOT / "verification/records/byte_lm/latest"
COLUMNS = {"cpu": "cpu", "metal": "metal", "sm_89": "cuda", "gfx942": "hip"}
VENDOR = {"cpu": 0, "metal": 1, "sm_89": 2, "gfx942": 3}
FIELDS = ("parameters", "m", "v", "gradient", "loss", "logits")
STEPS, HANDOFF, SIZE = 128, 64, 34944
SHA = re.compile("[0-9a-f]{64}")
#: the library units whose code a byte-LM trajectory runs: the LmByte family's unit and the stack unit that holds the
#: byte-LM sessions, trainer, glue, optimizers and training primitives its routes ask for (nntrain since the neural
#: runtime unit nnrt was cut into four units on 2026-12-15; a record keyed on "nnrt" is stale and is collected again)
UNITS = ("lmbyte", "nntrain")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unit_keys(doc):
    """Use the release verifier's own keys, including the neural provider behind the LM seam."""
    if doc["mode"] != "identical" or doc["schema"] != release_changed.KEYS_FORMAT:
        raise ValueError("expected bound identical release keys")
    def identity(unit):
        row = doc["units"][unit]
        binary = row["library_sha256"] if doc["form"] == "split" else doc["libraries"][doc["library"]]
        if not SHA.fullmatch(row["key"]) or not SHA.fullmatch(binary):
            raise ValueError(f"invalid key or binary for {unit}")
        inputs = [row["key"], binary, doc["target"], doc["form"], doc.get("runtime") or {},
                  {k: v for k, v in doc["libraries"].items() if k != doc["library"]}]
        return digest(json.dumps(inputs, sort_keys=True).encode())
    return {u: identity(u) for u in UNITS}


def tensor(a, size, dtype):
    import numpy as np
    a = np.asarray(a)
    if a.dtype != np.dtype(dtype) or a.size != size or not np.isfinite(a).all():
        raise ValueError(f"invalid {dtype} tensor, expected {size} finite values, got {a.shape} {a.dtype}")
    return digest(a.tobytes())


def inputs():
    import numpy as np
    spec = json.loads((CORPUS / "manifest.json").read_text())
    data = (CORPUS / "input.txt").read_bytes()
    if digest(data) != spec["sha256"] or spec["planned_steps"] != STEPS:
        raise ValueError("wrong corpus or step count")
    text = np.frombuffer(data, dtype="u1").astype("int32")
    start = spec["validation_batch_starts"][0]
    held = text[start:start + 64].reshape(2, 32)
    starts = (np.arange(STEPS * 2) * 32) % (spec["train_range"][1] - 32)
    ids = text[starts[:, None] + np.arange(33)].reshape(STEPS, 2, 33)
    # Exact dyadic values, independent of a random library's version.
    params = (((np.arange(SIZE) * 73 + 19) % 257 - 128) / 2048).astype("float32")
    return params, ids, held, json.dumps({"corpus": spec["sha256"], "n_vocab": 256, "steps": STEPS})


def trajectory(model, ids, held, directory, start):
    """A step consumes the preceding AdamW state. Replay begins with the foreign step-64 state."""
    rows = []
    for i in range(start, STEPS):
        result = model.train_step(ids[i])
        state = model.export_state()
        if state["completed_steps"] != i + 1:
            raise ValueError(f"incorrect step after batch {i}")
        gradient = model.export_gradients(False)
        row = {k: tensor(state[k], SIZE, "float32") for k in ("parameters", "m", "v")}
        row.update(step=i + 1, loss=tensor(result.loss, 1, "float64"),
                   gradient=tensor(gradient, SIZE, "float32"),
                   logits=tensor(model.logits(held), 2 * 32 * 256, "float32"))
        if i + 1 in (HANDOFF, STEPS):
            path = directory / f"step-{i + 1}.bin"
            model.export_checkpoint_binary(str(path))
            row["checkpoint"] = er.sha256_file(path)
        rows.append(row)
    return rows


def check_rows(rows, start=0):
    if len(rows) != STEPS - start:
        raise ValueError("incomplete trajectory")
    for i, row in enumerate(rows, start + 1):
        fields = FIELDS + (("checkpoint",) if i in (HANDOFF, STEPS) else ())
        if row.get("step") != i or any(not SHA.fullmatch(row.get(k, "")) for k in fields):
            raise ValueError(f"missing or malformed tensor at step {i}")


def difference(reference, rows):
    if len(rows) != len(reference):
        return "length"
    for left, right in zip(reference, rows):
        for k in left.keys() | right.keys():
            if left.get(k) != right.get(k):
                return f"step {left['step']} {k}"
    return None


def prior_run(folder, device, kind, stamp, peer=None):
    """Only a complete, previously admitted set may supply a column. A peer
    replay is reusable only for the same sender and identical checkpoint."""
    path = folder / "record.json"
    if not path.is_file() or (folder / "failure.json").exists():
        return None
    doc = json.loads(path.read_text())
    if doc["evidence_key"] != stamp["evidence_key"]:
        return None
    validate(doc)
    old = doc["runs"][device][kind]
    if old["keys"] != stamp["keys"]:
        return None
    if peer and (old["peer"] != peer["device"] or old["received"] != peer["rows"][HANDOFF-1]["checkpoint"]):
        return None
    return old


def run(args):
    device, out = args.device, args.out
    if device not in COLUMNS:
        raise ValueError("byte-lm needs cpu, metal, sm_89 or gfx942")
    libdir, runtime, name, library = er.column_library(device, "identical")
    if not library.is_file():
        raise ValueError(er.missing_library(library, device, "identical"))
    bound = release_changed.bind(libdir, name)
    if not bound["bound"] and not args.diagnostic:
        raise ValueError(bound["why"])
    os.environ.update(MOJOLEARN_LIB_NAME=name, MOJOLEARN_LIB_DIR=str(libdir),
                      MOJOLEARN_RUNTIME_LIB_DIR=str(runtime))
    sys.path.insert(0, str(er.ROOT / "python_capi"))
    import mojolearn_capi as ml
    stamp = er.stamp("tools/ops/byte_lm_evidence.py run", device, "identical", library, runtime)
    check_column(stamp)
    stamp["diagnostic"] = args.diagnostic
    if not args.diagnostic:
        if stamp["dirty"] is not False or not stamp["commit"]:
            raise ValueError("use a clean, committed source tree for release evidence")
        if runtime != libdir and bound["keys"].get("runtime"):
            raise ValueError("use the bound runtime libraries from MOJOLEARN_LIB_DIR")
        stamp["keys"] = unit_keys(bound["keys"])
    out.mkdir(parents=True, exist_ok=True)
    # Never combine a failed attempt with an older successful run in a reused directory.
    kind = "resume" if args.peer else "continuous"
    dest = out / (kind + ".json")
    if dest.exists():
        raise ValueError(f"use a fresh output directory, {dest} already exists")
    peer = None
    if args.peer:
        peer = json.loads((args.peer / "continuous.json").read_text())
        check_rows(peer["rows"])
        if (peer["device"] == device or peer["device"] not in VENDOR or peer["device"] == "cpu"
                or peer["status"] != "ok" or peer["evidence_key"] != stamp["evidence_key"]
                or peer["diagnostic"] != args.diagnostic or peer["dirty"] is not False):
            raise ValueError("resume requires another GPU vendor's qualified continuous run")
    if not args.diagnostic:
        old = prior_run(RECORD, device, kind, stamp, peer)
        if old:
            dest.write_text(json.dumps(old, sort_keys=True) + "\n")
            print(f"byte-lm SUMMARY reused {device} {kind} from {old['commit']}, no training")
            return
    dest.write_text(json.dumps(dict(stamp, status="failed")))
    params, ids, held, schedule = inputs()
    trainer = ml.SmallByteLanguageModelTrainer
    start = 0
    if peer:
        checkpoint = args.peer / f"step-{HANDOFF}.bin"
        stamp["peer"] = peer["device"]
        stamp["received"] = er.sha256_file(checkpoint)
        if stamp["received"] != peer["rows"][HANDOFF-1]["checkpoint"]:
            raise ValueError("peer checkpoint digest differs")
        model = trainer.from_checkpoint_binary(str(checkpoint))
        start = HANDOFF
    else:
        model = trainer(params, data_schedule=schedule, step_result="full")
    rows = trajectory(model, ids, held, out, start)
    check_rows(rows, start)
    stamp.update(status="ok", rows=rows, date=er.now())
    dest.write_text(json.dumps(stamp, sort_keys=True) + "\n")
    print(f"byte-lm SUMMARY {device} {kind} steps={len(rows)} diagnostic={args.diagnostic} comparison pending")


def check_column(box):
    d = box["device"]
    actual = box["library"]["column"]
    if actual != dict(device=int(d == "cpu"), vendor=VENDOR[d], mode=1) or box["mode"] != "identical":
        raise ValueError(f"unexpected native column for {d}: {actual}")


def validate(record, expected=None):
    """Recompute comparisons on every admission, including reused evidence."""
    runs = record["runs"]
    if (record["steps"], record["checkpoint_step"], record["parameters"]) != (STEPS, HANDOFF, SIZE):
        raise ValueError("wrong experiment profile")
    if len({pair["continuous"]["library"]["sha256"] for pair in runs.values()}) != len(COLUMNS):
        raise ValueError("need four distinct native columns")
    if set(runs) != set(COLUMNS):
        raise ValueError("need CPU, Apple, NVIDIA and AMD")
    reference = runs["cpu"]["continuous"]["rows"]
    check_rows(reference)
    for d, pair in runs.items():
        if set(pair) != {"continuous", "resume"}:
            raise ValueError("expected exactly two trajectories per column")
        for kind, start in (("continuous", 0), ("resume", HANDOFF)):
            box = pair[kind]
            check_column(box)
            if (box["device"] != d or box["status"] != "ok" or box["diagnostic"] or box["dirty"] is not False
                    or box["evidence_key"] != record["evidence_key"] or not SHA.fullmatch(box["library"]["sha256"])
                    or not re.fullmatch("[0-9a-f]{40,64}", box["commit"]) or not box["host"]
                    or (d != "cpu" and not box["gpu"])):
                raise ValueError(f"unqualified {d} {kind}")
            if set(box["keys"]) != set(UNITS) or not all(SHA.fullmatch(v) for v in box["keys"].values()):
                raise ValueError("missing unit key")
            if box["keys"] != pair["continuous"]["keys"] or (expected and box["keys"] != expected[d]):
                raise ValueError(f"stale {d} unit keys")
            check_rows(box["rows"], start)
            diff = difference(reference[start:], box["rows"])
            if diff:
                raise ValueError(f"{d} {kind} differs at {diff}")
        resume = pair["resume"]
        peer = resume["peer"]
        if peer == d or peer not in COLUMNS or peer == "cpu" or resume["received"] != reference[HANDOFF-1]["checkpoint"]:
            raise ValueError(f"invalid checkpoint source for {d}")
    if {runs[d]["resume"]["peer"] for d in COLUMNS if d != "cpu"} != set(COLUMNS) - {"cpu"}:
        raise ValueError("every GPU must both send and receive a checkpoint")
    # Deliberate comparator control: change only the recorded gradient, leaving loss untouched.
    altered = dict(reference[0], gradient=digest(b"deliberately altered gradient"))
    if difference(reference[:1], [altered]) != "step 1 gradient":
        raise ValueError("gradient control escaped detection")


def compare(args):
    # A failed or interrupted comparison must not be masked by an earlier successful record.
    args.write.mkdir(parents=True, exist_ok=True)
    pending = args.write / "failure.json"
    pending.write_text(json.dumps({"date": er.now(), "reason": "comparison incomplete"}) + "\n")
    try:
        compare_files(args)
    except (TypeError, ValueError, KeyError, OSError, IndexError) as exc:
        pending.write_text(json.dumps({"date": er.now(), "reason": str(exc)}) + "\n")
        raise
    pending.unlink()


def compare_files(args):
    def read(p):
        return json.loads(p.read_text())

    with concurrent.futures.ThreadPoolExecutor(max_workers=er.usable_cores()) as pool:
        runs = {}
        for path, box in zip(args.files, pool.map(read, args.files)):
            name = path.stem
            pair = runs.setdefault(box["device"], {})
            if name not in ("continuous", "resume") or name in pair:
                raise ValueError(f"duplicate or unknown run {path}")
            # Keep the scientific record portable. Command lines may contain private local paths.
            box.pop("argv", None)
            for k in ("path", "resolved"):
                box["library"].pop(k, None)
            pair[name] = box
    doc = dict(evidence_key=er.input_key("byte-lm"), runs=runs, date=er.now(), steps=STEPS,
               parameters=SIZE, checkpoint_step=HANDOFF, control="gradient digest substitution")
    # Different inputs are never allowed to replace the prior evidence with an unqualified run.
    validate(doc)
    tmp = args.write / "record.json.tmp"
    tmp.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n")
    tmp.replace(args.write / "record.json")
    print(f"byte-lm SUMMARY current, {len(runs)} columns, {STEPS} steps, checkpoint handoffs and control detected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("run")
    p.add_argument("--device", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--diagnostic", action="store_true", help="unqualified local smoke, never accepted for release")
    p.add_argument("--peer", type=Path, help="another GPU vendor's continuous run directory, resume only")
    p.set_defaults(fn=run)
    p = sub.add_parser("compare")
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--write", type=Path, default=RECORD)
    p.set_defaults(fn=compare)
    args = parser.parse_args()
    try:
        args.fn(args)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The MOJOLEARN half of the imaging end-to-end harness (lane imaging-e2e-1, 2026-11-29). Test tooling under
tools/, never product code. Imports mojolearn and NumPy only (never torch): it reads the reference directory that
tools/e2e/imaging/export_reference.py wrote (MODELS.json, <name>.onnx, inputs, torch outputs) and, for every model
in the manifest, on device='cpu' and, when this installation has a GPU (mojolearn.vendor() != 'cpu'),
device='gpu':

  1. mojolearn.import_model(<name>.onnx, numeric_mode='identical', device=...): imported, or the refusal text
     VERBATIM (mojolearn.importers.UnsupportedModel names the operator and attribute), or the exception;
  2. the program's operator list (Program.inspect()["nodes"][i]["op"], counted);
  3. run on the saved input; every output compared with torch's: max |ours - torch|, that over max |torch| (the
     relative difference judged against the model's tolerance, 1e-4 in float32 unless the manifest row says why
     not), NaN positions, shape; written to <name>.ours_<device>.npy (output 0) and .npz (every output);
  4. nnU-Net family (the manifest's "twin"): the same network as a Mojolearn Sequential with the PlainConvUNet's
     weights (load_state_dict), predict (<name>.ours_<device>_twin.npy) against torch, predict(dtype='float16')
     (<name>.ours_<device>_fp16.npy) against the float16 autocast reference, sliding_window_inference with the
     manifest's roi / overlap / Gaussian / mirror axes (<name>.ours_<device>_swi.npy) against MONAI's, and the same
     with dtype='float16' (<name>.ours_<device>_swi_fp16.npy). An imported ONNX program has no sliding window and
     no float16 run, so the twin is how those two are compared whole;
  5. after both devices: `identical` checks, cpu output bytes == gpu output bytes for every array both wrote;
     then the REPORT (tools/e2e/imaging/imaging_report.py): e2e_imaging_report.md and e2e_imaging_rows.json.

It never stops at the first failure: each (model, device) unit is its own process (a crash or an out-of-memory
kill loses that unit only; its row says so with the tail of its log), and each step inside a unit has its own
try/except.

    python tools/e2e/imaging/run_mojolearn.py --ref <reference dir> --out <results dir> [--devices cpu,gpu]
        [--models a,b] [--timeout 3600] [--serial]

PARALLEL PLAN: two lanes at once, one per device: the CPU lane runs the units for device='cpu' one after another
(each Mojolearn host run already spreads over every core of the allocation), the GPU lane runs the device='gpu'
units one after another (each fills the one GPU; two programs on one GPU would only queue). The lanes overlap, so
the host cores and the GPU are busy together. --serial runs the CPU lane, then the GPU lane (when host memory
cannot hold one model on each side at once).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # imaging_report beside this file (also under python -I)


def load_manifest(ref):
    with open(os.path.join(ref, "MODELS.json")) as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------ comparison
def compare(ours, ref, tol):
    """max |ours - ref| and that over max |ref|; NaN positions must agree (and are excluded from the max)."""
    import numpy as np
    o = np.asarray(ours, dtype=np.float32)
    r = np.asarray(ref, dtype=np.float32)
    res = {"shape_ours": list(o.shape), "shape_ref": list(r.shape), "tol_rel": tol}
    if o.shape != r.shape:
        if o.size != r.size:
            res.update(ok=False, error="shape %s, torch %s" % (list(o.shape), list(r.shape)))
            return res
        o = o.reshape(r.shape)
        res["reshaped"] = True
    on, rn = np.isnan(o), np.isnan(r)
    res["nan_ours"], res["nan_ref"] = int(on.sum()), int(rn.sum())
    nan_ok = bool(np.array_equal(on, rn))
    keep = ~(on | rn)
    ov, rv = o[keep].astype(np.float64), r[keep].astype(np.float64)
    inf_ok = bool(np.array_equal(np.isinf(ov), np.isinf(rv))) and bool(np.all(ov[np.isinf(ov)] == rv[np.isinf(rv)]))
    fin = np.isfinite(ov) & np.isfinite(rv)
    d = np.abs(ov[fin] - rv[fin])
    scale = float(np.abs(rv[fin]).max()) if fin.any() else 0.0
    max_abs = float(d.max()) if d.size else 0.0
    rel = max_abs / scale if scale > 0 else (0.0 if max_abs == 0 else float("inf"))
    res.update(max_abs=max_abs, max_ref=scale, rel=rel, nan_agree=nan_ok, inf_agree=inf_ok,
               ok=bool(rel <= tol and nan_ok and inf_ok))
    return res


def arrays_equal_bytes(a, b):
    import numpy as np
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


# ------------------------------------------------------------------------------------------------ one unit
def step(row, key, fn):
    """Run one step; its exception (type, message, traceback tail) goes into row[key] and the unit goes on."""
    t0 = time.time()
    try:
        out = fn()
        row.setdefault("seconds", {})[key] = round(time.time() - t0, 3)
        return out
    except Exception as e:
        row.setdefault("errors", {})[key] = {"type": type(e).__name__, "message": str(e),
                                             "traceback_tail": traceback.format_exc().splitlines()[-8:]}
        row.setdefault("seconds", {})[key] = round(time.time() - t0, 3)
        return None


def run_unit(entry, ref, out, device):
    import numpy as np
    import mojolearn as ml
    from mojolearn.importers import UnsupportedModel
    name = entry["name"]
    row = {"name": name, "device": device, "vendor": ml.vendor(), "mojolearn": getattr(ml, "__version__", "?")}
    tol = float(entry.get("tol_rel", 1e-4))
    p = lambda f: os.path.join(ref, f)  # noqa: E731
    o = lambda f: os.path.join(out, f)  # noqa: E731

    # 1. import
    row["import"] = "not tried"
    prog = None
    t0 = time.time()
    try:
        prog = ml.import_model(p(entry["onnx"]), numeric_mode="identical", device=device)
        row["import"] = "imported"
    except UnsupportedModel as e:
        row["import"] = "refused"
        row["refusal"] = str(e)
    except Exception as e:
        row["import"] = "error"
        row["refusal"] = "%s: %s" % (type(e).__name__, e)
        row["import_traceback_tail"] = traceback.format_exc().splitlines()[-8:]
    row.setdefault("seconds", {})["import"] = round(time.time() - t0, 3)

    if prog is not None:
        row["program_inputs"] = step(row, "program_inputs", lambda: [list(map(str, i)) for i in prog.inputs])
        row["program_outputs"] = step(row, "program_outputs", lambda: [list(map(str, i)) for i in prog.outputs])

        def ops():
            nodes = prog.inspect()["nodes"]
            return dict(sorted(collections.Counter(str(nd["op"]) for nd in nodes).items()))
        row["program_ops"] = step(row, "inspect", ops)

        def run():
            saved = np.load(p(entry["name"] + ".inputs.npz"))
            names = [str(i[0]) for i in prog.inputs]
            if all(n in saved.files for n in names):
                arrays = [saved[n] for n in names]
            else:  # the program's input names differ from the export's: the graph inputs in export order
                arrays = [saved[i["name"]] for i in entry["inputs"] if i.get("in_graph", True)]
                row["inputs_by_position"] = True
            r = prog.run(*arrays)
            return r if isinstance(r, tuple) else (r,)
        outs = step(row, "run", run)
        if outs is not None:
            refs = np.load(p(name + ".torch_outs.npz"))
            onames = [x["name"] for x in entry["outputs"]]
            got = {}
            row["outputs"] = []
            for i, a in enumerate(outs):
                a = np.asarray(a)
                key = onames[i] if i < len(onames) else "output%d" % i
                got[key] = a
                cmp = compare(a, refs[key], tol) if key in refs.files else {"ok": False, "error": "no torch output"}
                cmp["name"] = key
                row["outputs"].append(cmp)
            if len(outs) != len(onames):
                row.setdefault("errors", {})["outputs"] = {"type": "count",
                                                           "message": "%d outputs, torch %d" % (len(outs), len(onames))}
            np.savez(o("%s.ours_%s.npz" % (name, device)), **got)
            if outs:
                np.save(o("%s.ours_%s.npy" % (name, device)), np.asarray(outs[0]))
            row["import_ok"] = all(c.get("ok") for c in row["outputs"]) and len(outs) == len(onames)

    # 4. the nnU-Net twin: Sequential with the same weights
    tw = entry.get("twin")
    if tw:
        row["twin"] = {}

        def build():
            m = ml.Sequential(numeric_mode="identical", input_shape=tuple(tw["input_shape"]), device=device)
            for kind, args in tw["layers"]:
                m = getattr(m, kind)(*args)
            m = m.compile(loss="dice_ce", optimizer="sgd", lr=0.01)
            state = dict(np.load(p(tw["weights"])))
            holder["state"] = state
            try:
                m = m.load_state_dict(state)
            except Exception as e:
                if "fit" not in str(e).lower():
                    raise
                m = refit(m, e)
            return m

        def refit(m, why):
            # a model that wants a fit before it takes weights or predicts: one step on one zero window, then the
            # PlainConvUNet's weights again (the step's update is overwritten); said in the row
            c = tw["input_shape"]
            X = np.zeros((1,) + tuple(c), dtype=np.float32)
            Y = np.zeros((1, tw["classes"]) + tuple(c[1:]), dtype=np.float32)
            Y[:, 0] = 1.0
            m = m.fit(X, Y, epochs=1, batch_size=1, seed=0)
            m = m.load_state_dict(holder["state"])
            row["twin"]["fit_before_load"] = "yes (%s)" % str(why)[:160]
            return m

        holder = {}
        row["twin"]["fit_before_load"] = False
        model = step(row["twin"], "build", build)

        def fitted(fn):
            nonlocal model
            try:
                return fn(model)
            except Exception as e:
                if "fit" not in str(e).lower() or row["twin"]["fit_before_load"]:
                    raise
                model = refit(model, e)
                return fn(model)
        if model is not None:
            x = np.load(p(name + ".input.npy"))
            ref32 = np.load(p(name + ".torch_out.npy"))

            def pred(dtype):
                y = np.asarray(fitted(lambda m: m.predict(x, dtype=dtype)))
                return y.reshape(ref32.shape) if y.size == ref32.size else y
            y = step(row["twin"], "predict", lambda: pred("float32"))
            if y is not None:
                np.save(o("%s.ours_%s_twin.npy" % (name, device)), y)
                row["twin"]["predict"] = compare(y, ref32, tol)
            fp = entry.get("fp16")
            if fp:
                y16 = step(row["twin"], "predict_fp16", lambda: pred("float16"))
                if y16 is not None:
                    np.save(o("%s.ours_%s_fp16.npy" % (name, device)), y16)
                    row["twin"]["fp16"] = compare(y16, np.load(p(fp["reference"])), float(fp["tol_rel"]))
                    ca = fp.get("cpu_autocast", {})
                    if ca.get("file"):
                        row["twin"]["fp16_vs_cpu_autocast"] = compare(y16, np.load(p(ca["file"])), float(fp["tol_rel"]))
            sw = entry.get("sliding_window")
            if sw:
                vol = np.load(p(sw["input"]))
                axes = tuple(sw["mirror_axes"]) if sw.get("mirror_axes") else None

                def swi(dtype):
                    return np.asarray(fitted(lambda m: m.sliding_window_inference(
                        vol, roi_size=None, sw_batch_size=sw["sw_batch_size"], overlap=sw["overlap"],
                        mode=sw["mode"], sigma_scale=sw["sigma_scale"], padding_mode=sw["padding_mode"],
                        cval=sw["cval"], roi_weight_map=None, mirror_axes=axes, dtype=dtype)))
                s32 = step(row["twin"], "sliding_window", lambda: swi("float32"))
                if s32 is not None:
                    np.save(o("%s.ours_%s_swi.npy" % (name, device)), s32)
                    row["twin"]["sliding_window"] = compare(s32, np.load(p(sw["reference"])), float(sw["tol_rel"]))
                if fp:
                    s16 = step(row["twin"], "sliding_window_fp16", lambda: swi("float16"))
                    if s16 is not None:
                        np.save(o("%s.ours_%s_swi_fp16.npy" % (name, device)), s16)
                        row["twin"]["sliding_window_fp16"] = compare(s16, np.load(p(sw["reference_fp16"])),
                                                                     float(sw["tol_rel_fp16"]))
    return row


def unit_main(args):
    man = load_manifest(args.ref)
    entry = next((m for m in man["models"] if m["name"] == args.unit), None)
    rows_dir = os.path.join(args.out, "rows")
    os.makedirs(rows_dir, exist_ok=True)
    path = os.path.join(rows_dir, "%s.%s.json" % (args.unit, args.device))
    t0 = time.time()
    if entry is None:
        row = {"name": args.unit, "device": args.device, "import": "error", "refusal": "not in MODELS.json"}
    else:
        try:
            row = run_unit(entry, args.ref, args.out, args.device)
        except Exception as e:  # mojolearn itself did not import, for example
            row = {"name": args.unit, "device": args.device, "import": "error",
                   "refusal": "%s: %s" % (type(e).__name__, e), "traceback_tail": traceback.format_exc().splitlines()[-8:]}
    row["unit_seconds"] = round(time.time() - t0, 2)
    with open(path, "w") as f:
        json.dump(row, f, indent=1, default=str)
    print("UNIT %s %s import=%s %.1fs" % (args.unit, args.device, row.get("import"), row["unit_seconds"]), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ driver
def lane(device, names, args, results, lock):
    logs = os.path.join(args.out, "logs")
    for n in names:
        lf = os.path.join(logs, "%s.%s.log" % (n, device))
        t0 = time.time()
        with open(lf, "w") as f:
            cmd = [sys.executable, "-I", os.path.abspath(__file__), "--unit", n, "--device", device,
                   "--ref", args.ref, "--out", args.out]
            try:
                rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout after %ds" % args.timeout
        rp = os.path.join(args.out, "rows", "%s.%s.json" % (n, device))
        if os.path.isfile(rp):
            with open(rp) as f:
                row = json.load(f)
        else:
            with open(lf, errors="replace") as f:
                tail = f.read().splitlines()[-12:]
            row = {"name": n, "device": device, "import": "crash",
                   "refusal": "the unit process ended with rc=%s before writing its row" % rc, "log_tail": tail}
        row["rc"] = rc
        with lock:
            results.append(row)
        print("IMAGING %s %s import=%s rc=%s %.0fs" % (n, device, row.get("import"), rc, time.time() - t0), flush=True)


def bits_rows(out, names, rows):
    """cpu bytes == gpu bytes for every array both devices wrote, per model."""
    import numpy as np
    have = {(r["name"], r["device"]) for r in rows}
    res = {}
    for n in names:
        if (n, "cpu") not in have or (n, "gpu") not in have:
            continue
        per = {}
        for kind in ("", "_twin", "_fp16", "_swi", "_swi_fp16"):
            a = os.path.join(out, "%s.ours_cpu%s.%s" % (n, kind, "npz" if kind == "" else "npy"))
            b = os.path.join(out, "%s.ours_gpu%s.%s" % (n, kind, "npz" if kind == "" else "npy"))
            if not (os.path.isfile(a) and os.path.isfile(b)):
                continue
            if kind == "":
                za, zb = np.load(a), np.load(b)
                keys = sorted(set(za.files) | set(zb.files))
                per["import"] = all(k in za.files and k in zb.files and arrays_equal_bytes(za[k], zb[k]) for k in keys)
                per["import_outputs_differing"] = [k for k in keys if not (k in za.files and k in zb.files
                                                                          and arrays_equal_bytes(za[k], zb[k]))]
            else:
                per[kind[1:]] = arrays_equal_bytes(np.load(a), np.load(b))
        res[n] = per
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", required=True, help="the reference dir (MODELS.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--devices", default="", help="cpu,gpu (default: cpu, and gpu when vendor() != 'cpu')")
    ap.add_argument("--models", default="")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per (model, device) unit")
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--unit", default="", help=argparse.SUPPRESS)
    ap.add_argument("--device", default="cpu", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    args.ref = os.path.abspath(os.path.expanduser(args.ref))
    args.out = os.path.abspath(os.path.expanduser(args.out))
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    if args.unit:
        return unit_main(args)
    man = load_manifest(args.ref)
    names = [m["name"] for m in man["models"] if m.get("status") == "ok"]
    skipped = [m["name"] for m in man["models"] if m.get("status") != "ok"]
    if args.models:
        want = [x for x in args.models.split(",") if x]
        names = [n for n in names if n in want]
    if args.devices:
        devices = [d for d in args.devices.split(",") if d]
    else:
        import mojolearn as ml
        devices = ["cpu"] + (["gpu"] if ml.vendor() != "cpu" else [])
    print("IMAGING parallel plan: %d model(s) x %s; %s; %d core(s)" %
          (len(names), ",".join(devices), "lanes one after another" if args.serial else
           "one lane per device at once, units serial within a lane", os.cpu_count() or 1), flush=True)
    if skipped:
        print("IMAGING reference failed for %s (no Mojolearn run)" % ",".join(skipped), flush=True)
    results, lock = [], threading.Lock()
    t0 = time.time()
    if args.serial:
        for d in devices:
            lane(d, names, args, results, lock)
    else:
        th = [threading.Thread(target=lane, args=(d, names, args, results, lock)) for d in devices]
        for t in th:
            t.start()
        for t in th:
            t.join()
    bits = bits_rows(args.out, names, results)
    man["reference_dir"] = args.ref
    import imaging_report
    path = imaging_report.write(man, results, bits, devices, args.out, seconds=round(time.time() - t0, 1))
    print("IMAGING report %s" % path, flush=True)
    bad = [r for r in results if not unit_ok(r)]
    split = sorted(n for n, b in bits.items() if any(v is False for v in b.values()))
    print("IMAGING done: %d unit(s), %d imported and within tolerance (twin included), %d not; cpu != gpu bits: %s" %
          (len(results), len(results) - len(bad), len(bad), ",".join(split) or "none"), flush=True)
    return 0 if not bad and not skipped and not split else 1


def unit_ok(r):
    if r.get("import") != "imported" or not r.get("import_ok"):
        return False
    tw = r.get("twin")
    if tw is not None:
        if tw.get("errors"):
            return False
        for k in ("predict", "fp16", "sliding_window", "sliding_window_fp16"):
            if k in tw and not tw[k].get("ok"):
                return False
    return True


if __name__ == "__main__":
    sys.exit(main())

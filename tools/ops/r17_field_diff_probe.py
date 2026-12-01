#!/usr/bin/env python3
"""Diagnostic (lane r17-ivfpq-gbdt, 2026-12-01): which stored FIELD differs, for two column splits of the
f2929bd12ddd records that reading the product did not decide (`~/mojolearn-evidence/briefs-20261201/
r17-ivfpq-gbdt-RESULT.md`).

  ivfpq  IVFPQIndex on the generic `wide` fixture (64 x 4, |X|, n_lists=2, n_probes=2, pq_dim=2, pq_bits=4): the
         generic attrs/digest/pickle lanes read NVIDIA == AMD against CPU == Apple. This fits it with device="gpu"
         and device="cpu" IN ONE PROCESS (the class takes `device=`), plus IVFIndex with the same lists (the coarse
         stage alone), and writes every fitted array as one hex word per line. On a CUDA or HIP box the gpu/cpu pair
         of files shows which stage moves first: IVFIndex centers (the coarse k-means, ivf/), IVFPQ codebooks_ (the
         batched Lloyd, x_ann/pq_kmeans_device.mojo) or only codes_ (the encode).
  gbdt   GradientBoosting, part `model`, on `denormal`: Apple alone differs in the saved file while every
         prediction agrees. This fits the gbdt-depthwise and gbdt-onevsall lanes on `denormal` and `denormal_ftz`
         and writes the saved model text (the npz members verbatim). Run it on the Apple laptop and on any x86
         column (CPU wheel or a GPU box), then `diff`: the first differing record (`feature ... borders`, `leaf`,
         `weight`, `loss`, `bias`) names the field.

Each unit is its own process; the units run in parallel across the cores (worker count from os.cpu_count()).

    python tools/ops/r17_field_diff_probe.py run <out_dir> [ivfpq] [gbdt]     # default: both
    python tools/ops/r17_field_diff_probe.py diff <out_dir_a> <out_dir_b> [<max_lines>]
    (ivfpq: `diff <out>/ivfpq-gpu <out>/ivfpq-cpu`; gbdt: `diff <apple out> <x86 out>`)

`run` imports the installed mojolearn; it is an on-box experiment, never a lane step.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CHILD = r'''
import os, sys, tempfile, zipfile
import numpy as np
sys.path.insert(0, ROOT + "/tools")
import identity_break as ib
import mojolearn as ml

def words(a):
    a = np.ascontiguousarray(np.asarray(a))
    if a.dtype.itemsize == 4:
        w = a.view(np.uint32).ravel()
        return "\n".join("%d %08x %r" % (i, int(v), float(x) if a.dtype.kind == "f" else int(x))
                         for i, (v, x) in enumerate(zip(w, a.ravel())))
    return "\n".join("%d %r" % (i, x) for i, x in enumerate(a.ravel().tolist()))

def dump_est(est, prefix, sub=""):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    for name in sorted(set(dir(est))):
        if not name.endswith("_") or name.startswith("_"):
            continue
        try:
            v = getattr(est, name)
        except Exception as e:
            v = None
        if isinstance(v, np.ndarray):
            open(os.path.join(OUT, sub, prefix + "." + name + ".txt"), "w").write(words(v) + "\n")

if UNIT.startswith("ivfpq:"):
    device = UNIT.split(":")[1]
    X = ib.fixture("wide")[0]
    Xp = np.ascontiguousarray(np.abs(np.asarray(X[:64, :4], dtype=np.float32)))
    pq = ml.IVFPQIndex(n_lists=2, n_probes=2, pq_dim=2, pq_bits=4, device=device).fit(Xp)
    dump_est(pq, "ivfpq", "ivfpq-" + device)
    flat = ml.IVFIndex(n_lists=2, n_probes=2, device=device).fit(Xp)
    dump_est(flat, "ivf", "ivfpq-" + device)
else:
    _, lane, kind = UNIT.split(":")
    X, yc, yr = ib.fixture(kind)
    if lane == "depthwise":
        m = ib._gbdt(ml.GradientBoosting, n_estimators=20, max_depth=6, grow_policy="Depthwise",
                     loss="Logloss").fit(X, yc)
    else:
        X = X[:4000]
        trees = 8
        m = ib._gbdt(ml.GradientBoosting, n_estimators=trees, max_depth=6,
                     loss="MultiClassOneVsAll").fit(X, ib._three_class_centered(X))
    with tempfile.TemporaryDirectory(prefix="r17-") as d:
        p = os.path.join(d, "model.npz")
        m.save(p)
        with zipfile.ZipFile(p) as z:
            for member in sorted(z.namelist()):
                arr = np.load(z.open(member), allow_pickle=False)
                if arr.dtype.kind in "SU" or arr.dtype == np.uint8:
                    text = arr.tobytes().decode("utf-8", "replace") if arr.dtype == np.uint8 else str(arr)
                else:
                    text = words(arr)
                open(os.path.join(OUT, "gbdt-%s-%s.%s.txt" % (lane, kind, member)), "w").write(text + "\n")
print("UNIT", UNIT, "ok")
'''


def _units(which):
    units = []
    if "ivfpq" in which:
        units += ["ivfpq:gpu", "ivfpq:cpu"]
    if "gbdt" in which:
        units += ["gbdt:%s:%s" % (lane, kind) for lane in ("depthwise", "onevsall")
                  for kind in ("denormal", "denormal_ftz")]
    return units


def _run_unit(out, unit):
    env = dict(os.environ)
    code = "ROOT=%r\nOUT=%r\nUNIT=%r\n" % (str(ROOT), str(out), unit) + CHILD
    log = out / ("log-" + unit.replace(":", "-") + ".txt")
    with open(log, "w") as fh:
        rc = subprocess.call([sys.executable, "-c", code], stdout=fh, stderr=subprocess.STDOUT, env=env)
    return unit, rc


def run(out, which):
    out.mkdir(parents=True, exist_ok=True)
    units = _units(which)
    with ThreadPoolExecutor(max_workers=max(1, min(len(units), os.cpu_count() or 1))) as pool:
        for unit, rc in pool.map(lambda u: _run_unit(out, u), units):
            print("UNIT %s rc=%d" % (unit, rc))


def diff(a, b, max_lines):
    names = sorted(set(p.name for p in a.glob("*.txt") if not p.name.startswith("log-"))
                   | set(p.name for p in b.glob("*.txt") if not p.name.startswith("log-")))
    for name in names:
        pa, pb = a / name, b / name
        if not pa.exists() or not pb.exists():
            print("ONLY-ONE-SIDE", name)
            continue
        la, lb = pa.read_text().splitlines(), pb.read_text().splitlines()
        bad = [i for i in range(max(len(la), len(lb)))
               if (la[i] if i < len(la) else None) != (lb[i] if i < len(lb) else None)]
        print("%s %s lines=%d/%d differing=%d" % ("SAME" if not bad else "DIFF", name, len(la), len(lb), len(bad)))
        for i in bad[:max_lines]:
            print("  %d A: %s" % (i + 1, la[i] if i < len(la) else "<none>"))
            print("  %d B: %s" % (i + 1, lb[i] if i < len(lb) else "<none>"))


def main(argv):
    if len(argv) >= 2 and argv[0] == "run":
        run(Path(argv[1]), set(argv[2:]) or {"ivfpq", "gbdt"})
    elif len(argv) >= 3 and argv[0] == "diff":
        diff(Path(argv[1]), Path(argv[2]), int(argv[3]) if len(argv) > 3 else 20)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

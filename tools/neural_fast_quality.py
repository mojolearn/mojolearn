#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FAST MAY DIFFER IN BITS, NEVER IN QUALITY: the neural family's paired check.

The neural bindings (training, mamba, transformer, embedding) build FAST since
2026-09-27 (lane neural). FAST is the same kernels with the pins in
checks/numerics.mojo on the free schedule; since the Apple FAST neural pass
(2026-10-03) FAST on Apple also carries the MOJOLEARN_AFN_* experiments
(docs/apple-fast/PLAN-neural.md). This tool is the quality rule: FAST against
IDENTICAL from the SAME initial weights and the SAME batches, and both against
torch eager float32 (TF32 off) from those same weights and batches. The full
rule wants at least 5 seeds on at least 2 datasets; ANDREW'S ONE-SEED DEFAULT
(2026-10-03): an A/B of one experiment is judged at ONE seed (`--seeds 1`,
`compare --min-seeds 1`, or `pair` on two runs), because every A/B runs once
and the paired rule below degenerates to its tolerance terms at n = 1.

WHICH LIBRARY IT JUDGES. Every subcommand that imports the product puts ONE
adapter directory first on sys.path: `--package-dir DIR` (DIR holds
`mojolearn_capi/`), else $MOJOLEARN_NFQ_PACKAGE_DIR, else this checkout's
python_capi/. The core library judged is the one MOJOLEARN_LIB_DIR /
MOJOLEARN_LIB_NAME load (a fast and an identical library: run the subcommand
once per library).

Subcommands (each writes one JSON; `compare` reads a directory of them):

  (samba and samba-torch, the SambaStack study, left with Samba on
               2026-12-01; compare and pair still read stored samba records.)
  (mlp-data, mlp and mlp-torch, the SmallMLPTrainer study, left with
               SmallMLPTrainer on 2026-12-01; compare and pair still read
               stored mlp records.)
  blocks       Block-level accuracy against the float64 references: every
               Mamba-1/2/3 corpus case (checks/native_tests/fixtures/mamba, ref64 from the
               reference algorithms) and TransformerBlock forward against a
               float64 NumPy restatement of HF's LlamaDecoderLayer at 5
               seeds x 2 shapes. Error = max|y - ref64| / max|ref64|.
  compare      The verdict table over a directory of JSON files
               (`--min-seeds`, default 1 since 2026-10-03).
  pair         Two runs of ONE subcommand (samba, mlp or blocks) from the
               same seed and batches, `--ref A.json --cand B.json`: the
               candidate judged against the reference by the same rule at
               n = 1 (held-out loss, accuracy, or per-case block error).
               Prints one `AFN-QUALITY <tag> ...` line (tools/afn_ab.sh).

THE RULE `compare` APPLIES. For each (task, dataset): the paired difference
d_s = FAST_s - IDENTICAL_s of the final held-out loss (lower is better) over
the seeds. FAST PASSES when mean(d) <= 2 * stderr(d) + 1e-4 * mean(IDENTICAL)
(no significant loss of quality) and no single seed is worse by more than 1%.
The same rule is applied to torch vs IDENTICAL and printed, so the reader sees
where the reference sits. For accuracy the sign flips. For `blocks`, FAST's
error must not exceed max(2 x IDENTICAL's error, the case's torch-float32
error, 1e-6).
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "mojolearn.neural-fast-quality.v1"


def package_dir(args):
    """The directory whose `mojolearn_capi/` adapter this process imports (see the module docstring):
    --package-dir, $MOJOLEARN_NFQ_PACKAGE_DIR, else ROOT/python_capi. The core library it drives is
    MOJOLEARN_LIB_DIR / MOJOLEARN_LIB_NAME (python_capi/README.md)."""
    d = getattr(args, "package_dir", None) or os.environ.get("MOJOLEARN_NFQ_PACKAGE_DIR") \
        or str(ROOT / "python_capi")
    d = str(Path(d).expanduser().resolve())
    if not (Path(d) / "mojolearn_capi" / "__init__.py").is_file():
        sys.exit(f"neural_fast_quality: {d} holds no mojolearn_capi package (--package-dir / "
                 "MOJOLEARN_NFQ_PACKAGE_DIR names the directory that contains mojolearn_capi/)")
    return d


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def base(args, kind):
    return dict(schema=SCHEMA, kind=kind, host=os.uname().nodename,
                harness_sha256=_sha(Path(__file__).read_bytes()),
                args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()})


# ---------------------------------------------------------------- blocks
def _llama64(x, w, nh, eps=1e-6, theta=10000.0):
    """HF LlamaDecoderLayer (modeling_llama.py: RMSNorm, rotate_half RoPE,
    causal eager softmax attention, SwiGLU), in float64 NumPy."""
    import numpy as np
    f = {k: np.asarray(v, dtype=np.float64) for k, v in w.items()}
    b, l, dm = x.shape
    hd = dm // nh

    def rms(t, g):
        return g * (t / np.sqrt(np.mean(t * t, -1, keepdims=True) + eps))
    h = rms(x, f["input_layernorm.weight"])
    q = (h @ f["q_proj.weight"].T).reshape(b, l, nh, hd).transpose(0, 2, 1, 3)
    k = (h @ f["k_proj.weight"].T).reshape(b, l, nh, hd).transpose(0, 2, 1, 3)
    v = (h @ f["v_proj.weight"].T).reshape(b, l, nh, hd).transpose(0, 2, 1, 3)
    inv = 1.0 / theta ** (np.arange(0, hd, 2) / hd)
    fr = np.outer(np.arange(l), inv)
    emb = np.concatenate([fr, fr], -1)
    cos, sin = np.cos(emb), np.sin(emb)

    def rope(t):
        t1, t2 = t[..., :hd // 2], t[..., hd // 2:]
        return t * cos + np.concatenate([-t2, t1], -1) * sin
    q, k = rope(q), rope(k)
    s = q @ k.transpose(0, 1, 3, 2) / math.sqrt(hd)
    s = np.where(np.triu(np.ones((l, l), bool), 1), -np.inf, s)
    s = np.exp(s - s.max(-1, keepdims=True))
    s = s / s.sum(-1, keepdims=True)
    o = (s @ v).transpose(0, 2, 1, 3).reshape(b, l, dm)
    x = x + o @ f["o_proj.weight"].T
    h = rms(x, f["post_attention_layernorm.weight"])
    g = h @ f["gate_proj.weight"].T
    return x + ((g / (1 + np.exp(-g))) * (h @ f["up_proj.weight"].T)) @ f["down_proj.weight"].T


def _f32(path, shape):
    import numpy as np
    return np.fromfile(path, dtype="<f4").reshape(shape)


# The corpus weight readers (formerly imported from the old package's tests/test_mamba_surface.py; the old Python
# is not run, so the fixture readers live here): the tensors of one committed case directory, by name and shape.
def _m1_weights(case_dir, dm):
    di, r = 2 * dm, (dm + 15) // 16
    j = os.path.join
    return {"norm.weight": _f32(j(case_dir, "norm.weight.f32"), (dm,)),
            "in_proj.weight": _f32(j(case_dir, "in_proj.weight.f32"), (2 * di, dm)),
            "conv1d.weight": _f32(j(case_dir, "conv1d.weight.f32"), (di, 1, 4)),
            "conv1d.bias": _f32(j(case_dir, "conv1d.bias.f32"), (di,)),
            "x_proj.weight": _f32(j(case_dir, "x_proj.weight.f32"), (r + 32, di)),
            "dt_proj.weight": _f32(j(case_dir, "dt_proj.weight.f32"), (di, r)),
            "dt_proj.bias": _f32(j(case_dir, "dt_proj.bias.f32"), (di,)),
            "A_log": _f32(j(case_dir, "A_log.f32"), (di, 16)),
            "D": _f32(j(case_dir, "D.f32"), (di,)),
            "out_proj.weight": _f32(j(case_dir, "out_proj.weight.f32"), (dm, di))}


def _m2_weights(case_dir, dm):
    di = 2 * dm
    h = di // 64
    cd = di + 256
    dip = 2 * di + 256 + h
    j = os.path.join
    return {"block_norm.weight": _f32(j(case_dir, "block_norm.weight.f32"), (dm,)),
            "in_proj.weight": _f32(j(case_dir, "in_proj.weight.f32"), (dip, dm)),
            "conv1d.weight": _f32(j(case_dir, "conv1d.weight.f32"), (cd, 1, 4)),
            "conv1d.bias": _f32(j(case_dir, "conv1d.bias.f32"), (cd,)),
            "dt_bias": _f32(j(case_dir, "dt_bias.f32"), (h,)),
            "A_log": _f32(j(case_dir, "A_log.f32"), (h,)),
            "D": _f32(j(case_dir, "D.f32"), (h,)),
            "norm.weight": _f32(j(case_dir, "norm.weight.f32"), (di,)),
            "out_proj.weight": _f32(j(case_dir, "out_proj.weight.f32"), (dm, di))}


def _m3_weights_corpus(case_dir, dm):
    di = 2 * dm
    h = di // 64
    dip = 2 * di + 256 + 3 * h + 32
    j = os.path.join
    return {"block_norm.weight": _f32(j(case_dir, "block_norm.weight.f32"), (dm,)),
            "in_proj.weight": _f32(j(case_dir, "in_proj.weight.f32"), (dip, dm)),
            "dt_bias": _f32(j(case_dir, "dt_bias.f32"), (h,)),
            "B_norm.weight": _f32(j(case_dir, "B_norm.weight.f32"), (128,)),
            "C_norm.weight": _f32(j(case_dir, "C_norm.weight.f32"), (128,)),
            "B_bias": _f32(j(case_dir, "B_bias.f32"), (h, 128)),
            "C_bias": _f32(j(case_dir, "C_bias.f32"), (h, 128)),
            "D": _f32(j(case_dir, "D.f32"), (h,)),
            "out_proj.weight": _f32(j(case_dir, "out_proj.weight.f32"), (dm, di))}


def cmd_blocks(args):
    import numpy as np
    sys.path.insert(0, package_dir(args))
    import mojolearn_capi as ml
    from mojolearn_capi import Mamba1Block, Mamba2Block, Mamba3Block, TransformerBlock
    # The mode is the loaded core library's (MOJOLEARN_LIB_NAME=mojolearn_core_<target>_<mode>), read back.
    got = ml.column()["numeric_mode"]
    if got != args.mode:
        sys.exit(f"neural_fast_quality blocks: the loaded core library ({ml.column()['library']}) is {got!r} "
                 f"but --mode {args.mode}")
    cases = []
    root = ROOT / "src" / "checks" / "native_tests" / "fixtures" / "mamba"
    fams = [("mamba1", root, Mamba1Block, _m1_weights, "block.out"),
            ("mamba2", root / "mamba2", Mamba2Block, _m2_weights, "residual.out"),
            ("mamba3", root / "mamba3", Mamba3Block, _m3_weights_corpus, "residual.out")]
    for fam, d, cls, weights_of, stage in fams:
        for case in sorted(p for p in d.iterdir() if (p / "manifest.json").is_file()):
            m = json.loads((case / "manifest.json").read_text())
            st = m.get("stages", {}).get(stage)
            rec = dict(family=fam, case=case.name)
            if st is None or not (case / "x.f32").is_file():
                cases.append(dict(rec, skipped=f"no {stage} stage or no x.f32"))
                continue
            if "init_states" in case.name:
                # its reference starts from a planted state this zero-state
                # forward does not load
                cases.append(dict(rec, skipped="needs the case's initial state"))
                continue
            B, L, dm = m["B"], m["L"], m["d_model"]
            try:
                kw = {}
                if "dt_limit" in m:
                    kw["dt_limit"] = tuple(float(v["value"]) for v in m["dt_limit"])
                blk = cls(weights_of(str(case), dm), **kw)
                x = _f32(str(case / "x.f32"), (B, L, dm))
                y = np.asarray(blk.forward(x, blk.allocate_state(B)), dtype=np.float64).reshape(-1)
            except Exception as exc:  # recorded, never a pass
                cases.append(dict(rec, error=repr(exc)[:300]))
                continue
            r64 = np.fromfile(case / st["ref64"], dtype="<f8").reshape(-1)
            r32 = np.fromfile(case / st["ref32"], dtype="<f4").astype(np.float64).reshape(-1)
            scale = float(np.max(np.abs(r64))) or 1.0
            cases.append(dict(rec, err=float(np.max(np.abs(y - r64))) / scale,
                              torch32_err=float(np.max(np.abs(r32 - r64))) / scale))
    for (dm, nh, l) in ((64, 4, 16), (128, 2, 64)):
        for seed in range(args.seeds):
            rng = np.random.default_rng(7000 + seed)
            it = 2 * dm

            def lin(o, i):
                return rng.uniform(-1 / math.sqrt(i), 1 / math.sqrt(i), (o, i)).astype(np.float32)
            w = {"input_layernorm.weight": (1 + 0.1 * rng.standard_normal(dm)).astype(np.float32),
                 "post_attention_layernorm.weight": (1 + 0.1 * rng.standard_normal(dm)).astype(np.float32),
                 "q_proj.weight": lin(dm, dm), "k_proj.weight": lin(dm, dm), "v_proj.weight": lin(dm, dm),
                 "o_proj.weight": lin(dm, dm), "gate_proj.weight": lin(it, dm), "up_proj.weight": lin(it, dm),
                 "down_proj.weight": lin(dm, it)}
            x = rng.standard_normal((2, l, dm)).astype(np.float32)
            blk = TransformerBlock(w, n_heads=nh)
            y = np.asarray(blk.forward(x, blk.allocate_state(2, l)), dtype=np.float64)
            r64 = _llama64(x.astype(np.float64), w, nh)
            scale = float(np.max(np.abs(r64)))
            cases.append(dict(family="transformer", case=f"d{dm}_h{nh}_l{l}_seed{seed}",
                              err=float(np.max(np.abs(y - r64))) / scale))
    return dict(base(args, "blocks"), mode=args.mode, package_dir=package_dir(args), cases=cases)


# --------------------------------------------------------------- compare
def paired(fast, ident, lower_is_better=True):
    """(verdict, mean d, stderr d, worst relative) for FAST - IDENTICAL."""
    d = [(f - i) if lower_is_better else (i - f) for f, i in zip(fast, ident)]
    n = len(d)
    mean = sum(d) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in d) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    ref = sum(abs(v) for v in ident) / n
    worst = max((v / abs(i) if i else 0.0) for v, i in zip(d, ident))
    ok = mean <= 2 * se + 1e-4 * ref and worst <= 0.01
    return ok, mean, se, worst


def cmd_compare(args):
    runs = [json.loads(p.read_text()) for p in sorted(Path(args.dir).glob("*.json"))]
    groups = {}
    for r in runs:
        if r.get("kind") in ("samba", "mlp"):
            groups.setdefault((r["kind"], r["dataset"]), {}).setdefault(r["mode"], {})[r["seed"]] = r
    lines, bad = [], 0
    lines.append("| task | dataset | seeds | IDENTICAL held-out | FAST held-out | torch held-out | "
                  "FAST-IDENT mean (se) | worst seed | verdict |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for (kind, ds), by in sorted(groups.items()):
        seeds = sorted(set(by.get("fast", {})) & set(by.get("identical", {})))
        if len(seeds) < args.min_seeds:
            lines.append(f"| {kind} | {ds} | {len(seeds)} | | | | | | TOO FEW SEEDS |")
            bad += 1
            continue
        fi = [by["fast"][s]["heldout_after"] for s in seeds]
        ii = [by["identical"][s]["heldout_after"] for s in seeds]
        tt = [by["torch"][s]["heldout_after"] for s in seeds if s in by.get("torch", {})]
        ok, mean, se, worst = paired(fi, ii)
        extra = ""
        if kind == "mlp":
            fa = [by["fast"][s]["accuracy"] for s in seeds]
            ia = [by["identical"][s]["accuracy"] for s in seeds]
            ok_a, ma, sa, wa = paired(fa, ia, lower_is_better=False)
            ok = ok and ok_a
            extra = f"; acc {sum(ia)/len(ia):.4f} vs {sum(fa)/len(fa):.4f}"
        bad += 0 if ok else 1
        tm = f"{sum(tt)/len(tt):.5f}" if tt else "-"
        lines.append(f"| {kind} | {ds} | {len(seeds)} | {sum(ii)/len(ii):.5f} | {sum(fi)/len(fi):.5f} | {tm} | "
                     f"{mean:+.2e} ({se:.1e}) | {100*worst:+.3f}% | {'PASS' if ok else 'FAIL'}{extra} |")
    blocks = {r["mode"]: r for r in runs if r.get("kind") == "blocks"}
    if blocks:
        lines.append("")
        lines.append("| block case | IDENTICAL err | FAST err | torch fp32 err | verdict |")
        lines.append("|---|---|---|---|---|")
        fb = {(c["family"], c["case"]): c for c in blocks.get("fast", {}).get("cases", [])}
        for c in blocks.get("identical", {}).get("cases", []):
            k = (c["family"], c["case"])
            f = fb.get(k, {})
            if "err" not in c or "err" not in f:
                why = c.get("skipped") or c.get("error") or f.get("skipped") or f.get("error") or "missing"
                ok = "skipped" in c and "skipped" in f
                bad += 0 if ok else 1
                lines.append(f"| {k[0]}/{k[1]} | | | | {'SKIPPED' if ok else 'FAIL'}: {why} |")
                continue
            bound = max(2 * c["err"], c.get("torch32_err", 0.0), 1e-6)
            ok = f["err"] <= bound
            bad += 0 if ok else 1
            t32 = f"{c['torch32_err']:.2e}" if "torch32_err" in c else "-"
            lines.append(f"| {k[0]}/{k[1]} | {c['err']:.2e} | {f['err']:.2e} | {t32} | {'PASS' if ok else 'FAIL'} |")
    text = "\n".join(lines) + f"\n\nVERDICT: {'PASS' if bad == 0 else 'FAIL (%d)' % bad}\n"
    sys.stdout.write(text)
    return 0 if bad == 0 else 1


def _block_cases(run):
    return {(c["family"], c["case"]): c for c in run.get("cases", [])}


def cmd_pair(args):
    """Candidate B against reference A, two runs of one subcommand at one seed.
    samba/mlp: B's held-out loss may exceed A's by at most 1e-4 * |A| (the
    paired rule's tolerance term at n = 1) and never by more than 1%; mlp
    accuracy the same with the sign flipped. blocks: per case, B's error must
    not exceed max(2 x A's error, the case's torch-float32 error, 1e-6)."""
    a = json.loads(Path(args.ref).read_text())
    b = json.loads(Path(args.cand).read_text())
    ka, kb = a.get("kind"), b.get("kind")
    if ka != kb:
        sys.exit(f"pair: {args.ref} is {ka!r} but {args.cand} is {kb!r}")
    tag = args.tag
    if ka in ("samba", "mlp"):
        for key in ("dataset", "seed"):
            if a.get(key) != b.get(key):
                sys.exit(f"pair: {key} differs ({a.get(key)!r} vs {b.get(key)!r}); same seed, same batches")
        if ka == "samba" and a.get("init_sha256") != b.get("init_sha256"):
            sys.exit("pair: samba initial weights differ; run the candidate with --init from the "
                     "reference's --init-out")
        la, lb = float(a["heldout_after"]), float(b["heldout_after"])
        ok, mean, _se, worst = paired([lb], [la])
        parts = [f"heldout_after={la:.6f} vs {lb:.6f}", f"rel={(lb - la) / abs(la) if la else 0.0:+.3e}"]
        if ka == "mlp":
            aa, ab_ = float(a["accuracy"]), float(b["accuracy"])
            ok_a, _m, _s, _w = paired([ab_], [aa], lower_is_better=False)
            ok = ok and ok_a
            parts.append(f"accuracy={aa:.4f} vs {ab_:.4f}")
        print(f"AFN-QUALITY {tag} kind={ka} dataset={a.get('dataset')} seed={a.get('seed')} "
              f"{' '.join(parts)} status={'OK' if ok else 'DIFF'}", flush=True)
        return 0 if ok else 1
    if ka == "blocks":
        ca, cb = _block_cases(a), _block_cases(b)
        n = bad = 0
        worst = (0.0, "-")
        for k, c in ca.items():
            f = cb.get(k, {})
            if "err" not in c or "err" not in f:
                if not ("skipped" in c and "skipped" in f):
                    bad += 1
                continue
            n += 1
            bound = max(2 * c["err"], c.get("torch32_err", 0.0), 1e-6)
            ratio = f["err"] / bound if bound else 0.0
            if ratio > worst[0]:
                worst = (ratio, "%s/%s" % k)
            if f["err"] > bound:
                bad += 1
                print(f"AFN-QUALITY-CASE {tag} {k[0]}/{k[1]} ref_err={c['err']:.3e} cand_err={f['err']:.3e} "
                      f"bound={bound:.3e} status=DIFF", flush=True)
        print(f"AFN-QUALITY {tag} kind=blocks cases={n} failed={bad} worst_err_over_bound={worst[0]:.3f} "
              f"at={worst[1]} status={'OK' if bad == 0 and n > 0 else 'DIFF'}", flush=True)
        return 0 if bad == 0 and n > 0 else 1
    sys.exit(f"pair: kind {ka!r} is not samba, mlp or blocks")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("blocks")
    p.add_argument("--mode", choices=("fast", "identical"), required=True)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("compare")
    p.add_argument("dir")
    p.add_argument("--min-seeds", type=int, default=1,
                   help="seeds a (task, dataset) pair needs before a verdict; 1 is Andrew's "
                        "one-seed A/B default (2026-10-03), the full rule is 5")
    p = sub.add_parser("pair")
    p.add_argument("--ref", type=Path, required=True, help="arm A's JSON (the reference)")
    p.add_argument("--cand", type=Path, required=True, help="arm B's JSON (the candidate)")
    p.add_argument("--tag", default="pair")
    for name, p in sub.choices.items():
        if name == "blocks":
            p.add_argument("--package-dir", default=None,
                           help="directory that contains the mojolearn_capi/ adapter to import "
                                "(default $MOJOLEARN_NFQ_PACKAGE_DIR, else this checkout's python_capi/)")
    args = ap.parse_args()
    if args.cmd == "compare":
        return cmd_compare(args)
    if args.cmd == "pair":
        return cmd_pair(args)
    if args.out.exists():
        ap.error(f"{args.out} exists; evidence is never overwritten")
    record = cmd_blocks(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=1, allow_nan=False) + "\n"
    with args.out.open("x") as fh:
        fh.write(text)
    print(json.dumps(dict(out=str(args.out), heldout_after=record.get("heldout_after"))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

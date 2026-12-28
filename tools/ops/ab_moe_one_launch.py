#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of Mojolearn
"""tools/ops/ab_moe_one_launch.py -- the A/B of -D MOJOLEARN_IDN_MOE_ONE_LAUNCH on one NVIDIA L40S. Test tooling only, never
product execution; measured when Andrew asks for it.

    python3 tools/ops/ab_moe_one_launch.py run --arm base|arm --out FILE
    python3 tools/ops/ab_moe_one_launch.py summary FILE [FILE ...]

THE ARMS. One process is one arm: it times the library its environment names (MOJOLEARN_LIB_DIR, MOJOLEARN_LIB_NAME,
MOJOLEARN_RUNTIME_LIB_DIR). Both are `identical` libraries of one commit and one column; the arm is built with the define:
the two expert products of MoEBlock.forward in one launch each for all experts (sequence/moe_one_launch.mojo) in place of
one GEMM an expert after a download of the pair offsets.
THE CASES. MoEBlock.forward with 8, 64, 256 and 1024 experts, two picks a token, 'silu', at two widths (hidden 64 with 128
features, one leaf of the GEMM contract each; hidden 256 with 512, two leaves and four), with few tokens (4 pairs an
expert on average) and with many (256). Synthetic normal inputs, no board dataset. The whole call is timed: the tokens in,
the answers out; the weights go to the device in the excluded warm-up.
One excluded warm-up call, then one scored call, or the median of 20 when the warm-up's follower takes under 10 ms.
THE VERDICT (summary): arm / base a case; FASTER or SLOWER past 2 percent. The two arms compute the same cells, so every
output must be the same bytes: the summary refuses a pair whose digests differ, and one that is not of one host. The arm
is promoted as it is only if it is slower on no case; otherwise the crossing it shows is what a rule from cost would need.

Parallel plan: the timed calls are serial on the one GPU by nature (two at once would time each other); NumPy makes the
inputs."""
import argparse
import hashlib
import json
import os
import socket
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python_capi") not in sys.path:
    sys.path.insert(0, str(ROOT / "python_capi"))

SMALL_MS = 10.0
SMALL_N = 20
NOISE = 0.02
EXPERTS = (8, 64, 256, 1024)
WIDTHS = ((64, 128), (256, 512))
PAIRS_AN_EXPERT = {"few": 4, "many": 256}
TOP_K = 2


def cases():
    for hidden, features in WIDTHS:
        for experts in EXPERTS:
            for load, pairs in PAIRS_AN_EXPERT.items():
                yield hidden, features, experts, load, experts * pairs // TOP_K


def arrays_of(answer):
    """Every array of a forward's answer, in its own order."""
    import numpy as np
    parts = answer if isinstance(answer, (tuple, list)) else (answer,)
    return [np.ascontiguousarray(part) for part in parts if part is not None]


def scored(call):
    """(the last answer, ms, calls): one excluded warm-up, then the rule of the module note."""
    call()
    t0 = time.perf_counter()
    answer = call()
    times = [(time.perf_counter() - t0) * 1000.0]
    if times[0] < SMALL_MS:
        for _ in range(SMALL_N - 1):
            t0 = time.perf_counter()
            answer = call()
            times.append((time.perf_counter() - t0) * 1000.0)
    return answer, statistics.median(times), len(times)


def cmd_run(args):
    import numpy as np
    import mojolearn_capi as ml
    with open(args.out, "a", encoding="utf-8") as sink:
        for hidden, features, experts, load, tokens in cases():
            x = np.random.default_rng(7).standard_normal((tokens, hidden), dtype=np.float32)
            block = ml.MoEBlock(hidden, features, num_experts=experts, top_k=TOP_K, norm_topk_prob=True,
                                hidden_act="silu", random_state=0, numeric_mode="identical", device="gpu")
            answer, ms, calls = scored(lambda: block.forward(x))
            digest = hashlib.sha256()
            for part in arrays_of(answer):
                digest.update(part.tobytes())
            row = {"arm": args.arm, "hidden": hidden, "features": features, "experts": experts, "load": load,
                   "tokens": tokens, "ms": ms, "calls": calls, "sha256": digest.hexdigest(),
                   "host": socket.gethostname(), "library": os.environ.get("MOJOLEARN_LIB_DIR", ""),
                   "library_name": os.environ.get("MOJOLEARN_LIB_NAME", "")}
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            print("%s hidden %d experts %d %s (%d tokens): %.3f ms (%d)"
                  % (args.arm, hidden, experts, load, tokens, ms, calls))
            del block, answer
    return 0


def cmd_summary(args):
    cells = {}
    for path in args.files:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (row["hidden"], row["features"], row["experts"], row["load"])
            cells.setdefault(key, {})[row["arm"]] = row
    red = 0
    print("hidden\tfeatures\texperts\tload\ttokens\tbase_ms\tarm_ms\tarm/base\tcalls\tverdict")
    for hidden, features, experts, load, tokens in cases():
        arms = cells.get((hidden, features, experts, load), {})
        if set(arms) != {"base", "arm"}:
            print("%d\t%d\t%d\t%s\t%d\tINCOMPLETE: only %s"
                  % (hidden, features, experts, load, tokens, ", ".join(sorted(arms)) or "nothing"))
            red = 1
            continue
        b, a = arms["base"], arms["arm"]
        ratio = a["ms"] / b["ms"]
        verdict = "FASTER" if ratio < 1.0 - NOISE else "SLOWER" if ratio > 1.0 + NOISE else "NOISE"
        if a["host"] != b["host"] or a["library"] == b["library"]:
            verdict, red = "REFUSED: the arms are not two libraries on one host", 1
        elif a["sha256"] != b["sha256"]:
            verdict, red = "REFUSED: the arms' answers differ", 1
        elif a["calls"] != b["calls"]:
            verdict += " (SCORING-MIXED)"
        print("%d\t%d\t%d\t%s\t%d\t%.3f\t%.3f\t%.3f\t%d/%d\t%s"
              % (hidden, features, experts, load, tokens, b["ms"], a["ms"], ratio, b["calls"], a["calls"], verdict))
    return red


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--arm", choices=("base", "arm"), required=True)
    run.add_argument("--out", required=True)
    summary = sub.add_parser("summary")
    summary.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())

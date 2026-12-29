#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of Mojolearn
"""tools/ops/ab_conv3d_direct.py -- the A/B of the 3-D convolution's route rule on one NVIDIA L40S. Test tooling only, never
product execution; measured when Andrew asks for it.

    python3 tools/ops/ab_conv3d_direct.py run --arm base|arm --out FILE
    python3 tools/ops/ab_conv3d_direct.py summary FILE [FILE ...]

THE ARMS. One process is one arm, as in tools/ops/ab_moe_one_launch.py, whose helpers this file uses. Both are `identical`
libraries of one commit and one column; the arm is built with -D MOJOLEARN_CONV3D_DIRECT_ALL: every 3-D convolution takes the
direct path (autograd/rankn_conv_direct.mojo), where the base takes it only for more than 2^26 column words a sample.
THE CASES. A training step's work on one layer, conv3d with a 3 x 3 x 3 kernel, padding 1 and a bias: forward, sum,
backward, the loss and the three gradients out; the volume and the weights are on the device before. Two channel counts, one
and two samples, and cubes from a twentieth of the bound to nearly three times it. Synthetic normal inputs, no board dataset. Past the bound both arms run the same path:
those cases are the pair's own noise and must come out NOISE.
One excluded warm-up call, then one scored call, or the median of 20 when the warm-up's follower takes under 10 ms.
THE VERDICT (summary): arm / base a case; FASTER or SLOWER past 2 percent. The two paths give the same words, so the summary
refuses a pair whose digests differ, and one that is not of one host. The bound is right if the arm is SLOWER up to it; a
size from which the arm is FASTER on every case is where a bound from cost belongs.

Parallel plan: the timed calls are serial on the one GPU by nature (two at once would time each other). The inputs and the
answers' digest run on a thread a core of the allocation, idle while a call is timed."""
import argparse
import concurrent.futures
import json
import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ab_moe_one_launch import NOISE, cores, digest_of, scored, tokens_of  # noqa: E402  (it also finds mojolearn_capi)

BOUND = 1 << 26
KERNEL = 3
SIDES = {8: (32, 48, 56, 64, 72, 96), 32: (16, 24, 32, 40, 44, 60)}
SAMPLES = (1, 2)


def cases():
    for channels, sides in SIDES.items():
        for side in sides:
            for samples in SAMPLES:
                yield channels, side, samples, side ** 3 * channels * KERNEL ** 3


def step_of(ml, volume, weight, bias):
    """One step on a session of its own, its three tensors kept across calls (reset keeps what was uploaded): the loss and
    the gradients of the volume, weight and bias."""
    session = ml.Session(device="gpu", numeric_mode="identical")
    x, w, b = [session.tensor(a, requires_grad=True) for a in (volume, weight, bias)]

    def step():
        session.reset()
        loss = session.sum(session.conv3d(x, w, b, padding=1))
        session.backward(loss)
        return [session.numpy(loss)] + [session.grad(h) for h in (x, w, b)]

    return step


def cmd_run(args):
    import mojolearn_capi as ml
    import numpy as np
    with (open(args.out, "a", encoding="utf-8") as sink,
          concurrent.futures.ThreadPoolExecutor(max_workers=cores()) as pool):
        for channels, side, samples, columns in cases():
            volume = tokens_of(pool, samples * channels * side, side * side).reshape(samples, channels, side, side, side)
            weight = tokens_of(pool, channels * channels, KERNEL ** 3).reshape(channels, channels, KERNEL, KERNEL, KERNEL)
            bias = np.zeros(channels, dtype=np.float32)
            answer, ms, calls = scored(step_of(ml, volume, weight, bias))
            row = {"arm": args.arm, "channels": channels, "side": side, "samples": samples, "columns": columns, "ms": ms,
                   "calls": calls, "sha256": digest_of(pool, [np.ascontiguousarray(a) for a in answer]),
                   "host": socket.gethostname(), "library": os.environ.get("MOJOLEARN_LIB_DIR", ""),
                   "library_name": os.environ.get("MOJOLEARN_LIB_NAME", "")}
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            print("%s %d channels, side %d, %d samples: %.3f ms (%d)" % (args.arm, channels, side, samples, ms, calls))
            del answer
    return 0


def cmd_summary(args):
    cells = {}
    for path in args.files:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cells.setdefault((row["channels"], row["side"], row["samples"]), {})[row["arm"]] = row
    red = 0
    print("channels\tside\tsamples\tcolumns/bound\tbase_ms\tarm_ms\tarm/base\tcalls\tverdict")
    for channels, side, samples, columns in cases():
        arms = cells.get((channels, side, samples), {})
        if set(arms) != {"base", "arm"}:
            print("%d\t%d\t%d\tINCOMPLETE: only %s" % (channels, side, samples, ", ".join(sorted(arms)) or "nothing"))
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
        if columns > BOUND:
            verdict += " (same path in both arms)"
        print("%d\t%d\t%d\t%.2f\t%.3f\t%.3f\t%.3f\t%d/%d\t%s"
              % (channels, side, samples, columns / BOUND, b["ms"], a["ms"], ratio, b["calls"], a["calls"], verdict))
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

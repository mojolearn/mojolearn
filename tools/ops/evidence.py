# SPDX-License-Identifier: Apache-2.0
"""THE FRONT DOOR OF THE EVIDENCE TESTS (lane evidence-section, 2026-12-08). An evidence test is what we run on
special hardware or setup (every language toolchain, several GPUs, model files), whose stored record in the repository
is what people inspect. It is not part of `python -m mojolearn verify` (the PUBLIC verify, which any user runs from the
installed package and which this file never touches), or the adapters. Byte-LM gates release publication. The index is
verification/EVIDENCE.md; the shared stamp and record are tools/ops/evidence_record.py.

    python3 tools/ops/evidence.py list
        one block per evidence test: the claim it backs, what it needs, its command, its record.

    python3 tools/ops/evidence.py run <name>[,<name>...|all] --device cpu|metal|sm_80|sm_89|gfx942 --out <dir>
            [-- <the tool's own run arguments>]
        runs each named test's tool (`<tool> run --device <device> --out <dir>/<name> ...`; the arguments after `--`
        are passed on, with one name only), its complete output in <dir>/<name>.log; prints each test's rc and its
        SUMMARY line. rc 0 when every test's tool returned 0, else the largest rc. The cross-machine `compare` of the
        xlang, custom-models and byte-lm tests is run after the device jobs (`list` gives the command).

The table TESTS below is the only place a test is named: one entry per test, one code path for all.

PARALLEL PLAN (AGENTS.md hard rules): the unit is a TEST (its tool, one process). The tests that do not need every GPU
run side by side: each gets an equal share of the worker cap (MOJOLEARN_TEST_WORKERS when set, else the cores this
process may use), passed on as its MOJOLEARN_TEST_WORKERS, so together they use every core once; on a host with
several GPUs of the column, side-by-side test i is given GPU i mod G (CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES), so
they also spread over the devices. A test that needs every GPU (multi-gpu) runs alone, after them, with the whole host.
Inside a test the tool runs its own cases in parallel (its own PARALLEL PLAN).
"""
import argparse
import concurrent.futures
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_record as er  # noqa: E402  the probes and the worker count: one implementation

#: THE EVIDENCE TESTS (verification/EVIDENCE.md has the same rows). all_gpus: the test needs every GPU of the host and
#: runs alone. compare: the tool's cross-machine join, run by hand after the runs (None: the run writes the record).
TESTS = {
    "byte-lm": dict(
        tool="tools/ops/byte_lm_evidence.py",
        claim="128 training steps, per-tensor hashes and step-64 cross-vendor checkpoint continuation",
        needs="identical CPU, metal, sm_89 and gfx942 libraries with bound unit keys, NumPy and the pinned corpus",
        record="verification/records/byte_lm/latest",
        compare="python3 tools/ops/byte_lm_evidence.py compare <continuous and resume JSON files>",
        all_gpus=False),
    "xlang": dict(
        tool="tools/ops/xlang_identity.py",
        claim="the same bytes from every language adapter (C, C++, Go, Rust, Julia, Python, R, Mojo, MATLAB) on every "
              "device column, for eight selected estimators, in identical mode",
        needs="the column's C library (tools/ops/capi_build.sh) and each language's toolchain (a missing one is a "
              "recorded skip)",
        record="verification/records/cross_language_identity/latest",
        compare="python3 tools/ops/xlang_identity.py compare <run dir> [<run dir> ...]",
        all_gpus=False),
    "custom-models": dict(
        tool="tools/ops/custom_model_evidence.py",
        claim="the paper's section 6.2 sentence by sentence: custom models that train and predict with the same "
              "bits on every GPU vendor and the Arm CPU, the six pretrained models of Appendix C.4, a program saved "
              "on one column (NVIDIA) reloaded on another (Apple)",
        needs="the column's C library, the generated python_capi adapter, numpy, the committed fixtures "
              "(tests/custom_models/gen_models.py); for the pretrained tier the six models fetched by pinned URL "
              "and SHA-256 (custom_model_evidence.py fetch; onnx, torch, torchvision, transformers to prepare them); "
              "the saving column's run directory for the moved-model cases (--peer)",
        record="verification/records/custom_models/latest",
        compare="python3 tools/ops/custom_model_evidence.py compare <run dir> [<run dir> ...]",
        all_gpus=False),
    "multi-gpu": dict(
        tool="tools/ops/multi_gpu_evidence.py",
        claim="composed models trained on N devices or P processes give the bits of one device / one process; "
              "checkpoints move between device counts; step_all_reduce on device-resident parameters equals the "
              "host step",
        needs="the column's C library with the internal entry mojolearn_verify_multi_gpu; a host with two or more "
              "GPUs of the column (one GPU or the CPU checks N = 1 only); --faults on the CPU column rebuilds per patch",
        record="verification/records/multi_gpu_composed/latest/<device>",
        compare=None,
        all_gpus=True),
}


def visible_devices_var(device):
    if device in ("sm_80", "sm_89"):
        return "CUDA_VISIBLE_DEVICES"
    if device == "gfx942":
        return "HIP_VISIBLE_DEVICES"
    return None


def cmd_list(_args):
    print("%s tests (%s): separate from public verify; the record is the evidence. Index: verification/EVIDENCE.md"
          % (er.SECTION, er.KIND))
    for name, t in TESTS.items():
        print("\n%s%s\n  claim:   %s\n  needs:   %s\n  run:     python3 tools/ops/evidence.py run %s --device <d> "
              "--out <dir>\n  tool:    %s\n  record:  %s" % (
                  name, " (needs every GPU: runs alone)" if t["all_gpus"] else "", t["claim"], t["needs"], name,
                  t["tool"], t["record"]))
        if t["compare"]:
            print("  compare: %s" % t["compare"])
    return 0


def one_test(name, device, out, extra, env):
    t = TESTS[name]
    argv = [sys.executable, er.ROOT / t["tool"], "run", "--device", device, "--out", out / name] + list(extra)
    log = out / ("%s.log" % name)
    rc = er.run_cmd(argv, log, env)
    summary = [ln for ln in log.read_text(errors="replace").splitlines() if "SUMMARY" in ln][-1:]
    return name, rc, summary[0] if summary else "(no SUMMARY line: %s)" % log


def cmd_run(args):
    names = list(TESTS) if args.names == "all" else [x for x in args.names.split(",") if x]
    if args.names == "all" and args.device == "sm_80":
        # The NVIDIA evidence trajectory runs once on the native sm_89 column.
        names.remove("byte-lm")
    unknown = [x for x in names if x not in TESTS]
    if unknown or not names:
        print("evidence: unknown test(s) %s (known: %s)" % (",".join(unknown) or "-", ",".join(TESTS)))
        return 2
    extra = list(args.extra or [])
    if extra and len(names) > 1:
        print("evidence: tool arguments after -- go with one test name only")
        return 2
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    side = [n for n in names if not TESTS[n]["all_gpus"]]
    alone = [n for n in names if TESTS[n]["all_gpus"]]
    cap = int(os.environ.get("MOJOLEARN_TEST_WORKERS") or er.usable_cores())
    share = max(1, cap // max(1, len(side)))
    gpus = er.gpu_probe(args.device)["count"]
    var = visible_devices_var(args.device)
    print("evidence: %s on %s: %d side by side (%d worker(s) each of %d), %d alone; %d GPU(s) shown" % (
        ",".join(names), args.device, len(side), share, cap, len(alone), gpus), flush=True)
    results = []

    def env_of(i):
        env = dict(os.environ, MOJOLEARN_TEST_WORKERS=str(share))
        if var and gpus > 1 and var not in os.environ:
            env[var] = str(i % gpus)  # side-by-side tests spread over the devices
        return env

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(side))) as pool:
        futures = [pool.submit(one_test, n, args.device, out, extra, env_of(i)) for i, n in enumerate(side)]
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())
            print("evidence: %-14s rc=%s %s" % results[-1], flush=True)
    for n in alone:  # needs every GPU and every core: one at a time, the host to itself
        results.append(one_test(n, args.device, out, extra, dict(os.environ)))
        print("evidence: %-14s rc=%s %s" % results[-1], flush=True)
    worst = max(rc for _, rc, _ in results)
    print("evidence: SUMMARY device=%s tests=%d failed=%d out=%s" % (
        args.device, len(results), sum(1 for _, rc, _ in results if rc != 0), out))
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="the evidence tests, their claims, needs, commands and records").set_defaults(
        fn=cmd_list)
    p = sub.add_parser("run", help="run evidence tests on this host's column")
    p.add_argument("names", help="a test name, several comma-separated, or all (%s)" % ",".join(TESTS))
    p.add_argument("--device", required=True, choices=er.DEVICES)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_run)
    for command in ("status", "gate"):
        check = sub.add_parser(command, help="inspect evidence freshness or enforce required release evidence")
        check.add_argument("--records", type=Path, help="directory of frozen column.record.json.gz files")
        if command == "status":
            check.add_argument("--json", action="store_true")
        if command == "gate":
            check.add_argument("--candidate", type=Path, help="verify uploaded byte-LM receipt")
            check.add_argument("--receipt", type=Path, help="write a receipt after checking release records")
            check.add_argument("--manifest", required=True, help="SHA256 of candidate SHA256SUMS")
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:  # the tool's own run arguments (one test only): split here, never parsed by this front door
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]
    args = ap.parse_args(argv)
    args.extra = extra
    if args.cmd in ("status", "gate"):
        import evidence_status
        if args.cmd == "gate":
            if bool(args.records) == bool(args.candidate) or (args.receipt and not args.records):
                ap.error("gate requires either --records [--receipt] or --candidate")
            return evidence_status.gate(args)
        return evidence_status.report(args, TESTS)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

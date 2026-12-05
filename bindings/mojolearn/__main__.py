# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`python -m mojolearn <subcommand>`.

    python -m mojolearn verify           check this build against the
                                         reference card shipped in the wheel;
                                         with no card shipped, `verify --quick`
    python -m mojolearn verify --json    the same, machine readable
    python -m mojolearn verify --check MODEL --estimator CLASS --inputs X.npy
    python -m mojolearn verify --fit-both --estimator CLASS --inputs X.npy --fit-inputs XTRAIN.npy
                                         run your saved model on your rows on
                                         the GPU and on the CPU of this machine
                                         and compare the bits (_verify_check.py)
    python -m mojolearn env              what this process loaded, no GPU
    python -m mojolearn check-fixture    rebuild and hash the pinned fixture,
                                         no GPU and no extension call
    python -m mojolearn install-reference PRODUCED CONFIRMED
                                         install an agreed pair of candidate
                                         cards as the reference; host-side,
                                         refusal-first (docs/VERIFY.md)
    python -m mojolearn conformance {export,validate,diff}
                                         the identity claim as a portable
                                         bundle an external implementation
                                         can check itself against
                                         (docs/CONFORMANCE.md)
    python -m mojolearn verify-model MODEL [--inputs F.npz] [--expect R.json]
                                         run a saved model on this install
                                         and check its output bits against
                                         a report from another install
                                         (_verify_model.py)
    python -m mojolearn identity         run the identity harness on this box
                                         against the admitted reference table; --check resolves the files
                                         and runs nothing (_identity.py)

The logic is in `_verify.py`; this file is argument parsing and nothing else,
so a new subcommand is a parser entry and a function rather than a rewrite.

WHY NOT A CONSOLE SCRIPT AS THE PRIMARY SPELLING. `python -m mojolearn` needs
no entry point, works from a source checkout with PYTHONPATH set, and cannot
be shadowed by a stale script on PATH from an earlier install. The
distribution already installs a `mojolearn` console script pointing at
`mojolearn_diagnostics`, which deliberately lives OUTSIDE this package so it
still runs when importing the extensions is the thing being diagnosed. This
module is the opposite case and must import them, so the two are separate on
purpose.

EXIT CODES, because people put this in continuous integration.

    0  VERIFIED       the card matched the reference, stage for stage
    1  MISMATCH       the fit ran, the card differs, a stage is named
    2  USAGE          bad arguments
    3  REFUSED        this process loaded the `fast` binaries, which make no
                      identity claim; nothing was judged
    4  CANNOT RUN     no GPU, no identical binaries, the fit raised, the
                      trace never reached the binary, or no comparator;
                      also NumPy absent for a command that needs it
                      (`_numpy_feature`): one line naming
                      `pip install "mojolearn[verify]"`, before any work
    5  NO REFERENCE   this install ships no usable reference card, or the
                      one it ships is still the placeholder

docs/VERIFY.md is the human document for all of it.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

# Every command (verify above all) runs on the loaded set the package had
# before lazy family import: every family and every unit (`_families.load_all`),
# so verify's enumeration and binding provenance find each one.
from . import _families
_families.load_all()
from . import _conformance
from . import _identity
from . import _verify
from . import _verify_all


def _wants_suite(args):
    """`verify` runs the identity suite (`_verify_all.py`) when any of its
    flags is given, else the pinned k-means card as before."""
    return bool(getattr(args, "profile", None) or getattr(args, "quick", False)
                or getattr(args, "lanes", "")
                or getattr(args, "emit_models", None)
                or getattr(args, "tamper_test", False)
                or getattr(args, "cross_check", None)
                or getattr(args, "compare", None)
                # sealing a document is a pure function over one JSON file, the
                # same as comparing two, and must not fall through to the
                # pinned k-means card, which needs a reference this party has
                # no reason to own
                or getattr(args, "commitment", None)
                or getattr(args, "commitment_a", None)
                or getattr(args, "commitment_b", None)
                # answering a challenge is a run, not a card check, and the
                # compare-side flags must not fall through to the k-means card
                # either
                or getattr(args, "challenge", None)
                or getattr(args, "challenge_from", None)
                or getattr(args, "challenge_commitment_a", None)
                or getattr(args, "challenge_commitment_b", None)
                or getattr(args, "coverage", False)
                or getattr(args, "include_pending", False)
                or getattr(args, "models_only", False)
                or getattr(args, "routine", False)
                or getattr(args, "batch_checks", False))


def _asks_for_card(args):
    """True when a flag names the pinned k-means card path itself, so a
    missing card must stay exit 5 rather than fall back to the table."""
    return bool(getattr(args, "all_stages", False)
                or getattr(args, "keep", False)
                or getattr(args, "emit_reference", None)
                or getattr(args, "confirm_reference", None)
                or getattr(args, "reference_name", _verify.REFERENCE_NAME)
                != _verify.REFERENCE_NAME)


QUICK_FALLBACK_NOTE = ("# no reference card ships with this install; running "
                       "`verify --quick` against the reference table instead "
                       "(`verify --all` is the full check: every classic and neural lane)")


def _verify_dispatch(args):
    if getattr(args, "report", False):
        # reads the shipped ledger and table and runs nothing (_verify_ledger.py)
        from . import _verify_ledger
        return _verify_ledger.cmd_report(args)
    if getattr(args, "show_paths", None) is not None:
        # reads a saved activity record and runs nothing (_verify_paths.py)
        from . import _verify_paths
        return _verify_paths.cmd_show_paths(args)
    if getattr(args, "recipe", None):
        # a user's algorithm, fitted from scratch on every device (`--self-test`
        # with it is the recipe's own self-test, not the suite's)
        from . import _verify_recipe
        return _verify_recipe.cmd_recipe(args)
    if getattr(args, "check", None) or getattr(args, "fit_both", False):
        from . import _verify_check
        return _verify_check.cmd_check(args)
    if getattr(args, "profile", None) == "neural":
        # the bundled saved models belong to the classic profile; --all runs them
        args.no_models = True
    if not _asks_for_card(args):
        args.routine = True
    if _wants_suite(args):
        return _verify_all.cmd_verify_all(args)
    return _verify.cmd_verify(args)


#: The commands that need NumPy on every path: the identity harness (`identity`; its fixtures are NumPy draws),
#: `ops` sessions and `.npz` inputs (`verify-model`, `verify-distributed-program`, `verify-partitioned-program`,
#: `verify-graph`) and the generation controller's joins (`verify-generation`).
_NUMPY_COMMANDS = frozenset(("identity", "verify-model", "verify-generation", "verify-graph",
                             "verify-distributed-program", "verify-partitioned-program"))


def _numpy_feature(args):
    """The command line `args` asks for, when it needs NumPy; None when it does not.

    Mirrors `_verify_dispatch` route for route without changing `args`. Needs NumPy: `verify` (the identity
    suite loads the harness, whose fixtures are NumPy draws; `--recipe` generates its data with NumPy; `--check`
    and `--fit-both` read `.npy`/`.npz` rows), `identity` and `_NUMPY_COMMANDS`. Needs none: `verify --compare`
    and `--commitment` (pure functions over JSON files), `verify --show-paths` (reads a saved record), the
    pinned k-means card (`_verify.cmd_verify`: an `array.array` fixture and the standard-library comparator),
    `identity --check` (reports a missing NumPy among its problems), `env`, `check-fixture`,
    `install-reference`, `conformance` and `verify-causal-lm` (`Array` fixtures)."""
    command = getattr(args, "command", None)
    if command == "verify":
        if getattr(args, "show_paths", None) is not None or getattr(args, "report", False):
            return None
        if getattr(args, "recipe", None) or getattr(args, "check", None) or getattr(args, "fit_both", False):
            return "python -m mojolearn verify"
        if _wants_suite(args) or not _asks_for_card(args):
            if getattr(args, "compare", None) or getattr(args, "commitment", None):
                return None
            return "python -m mojolearn verify"
        return None
    if command == "identity":
        return None if getattr(args, "check", False) else "python -m mojolearn identity"
    if command in _NUMPY_COMMANDS:
        return "python -m mojolearn " + command
    return None


def _numpy_refusal(args):
    """The refusal for a command that needs NumPy when NumPy is not installed, else None.

    One presence test at start-up, before the thread-budget child and any dispatch: it imports nothing
    (`importlib.util.find_spec`), so a command that runs imports NumPy where it did before. A NumPy that is
    installed but broken is not reported as absent; its own error surfaces where the command imports it."""
    feature = _numpy_feature(args)
    if feature is None:
        return None
    try:
        if importlib.util.find_spec("numpy") is not None:
            return None
    except ValueError:
        # `numpy` is in sys.modules without a spec: it is imported, so present
        return None
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
    from ._optional import refusal
    return refusal("numpy", feature=feature, package="NumPy", extra="verify")


def _causal_lm_dispatch(args):
    from . import _verify_causal_lm as proof
    if args.compare:
        left, right = (json.loads(Path(p).read_text()) for p in args.compare)
        notes = []
        equal = proof.compare(left, right, notes)
        print(json.dumps({'status': 'NUMERICAL_MATCH_UNQUALIFIED' if equal else 'DIVERGENT',
                          'release_qualified': False, **({'recorded': notes} if notes else {})}))
        return 0 if equal else 1
    path = Path(args.output)
    if path.exists():
        raise ValueError('capture output already exists; choose a new path to preserve evidence')
    result = proof.capture(args.device, tuple(args.formats))
    with path.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'output': str(path), 'release_qualified': False}))
    return 0 if result['status'] == 'CAPTURED_UNQUALIFIED' else 1


# `verify-distributed` and `verify-cross-validation` (two-GPU checks) were unregistered (Andrew, 2026-11-26: everything
# verify ships is one GPU only; the wheel ships CPU and single-GPU code only). Their code moved out of the wheel to
# tools/multi_gpu/verify_distributed.py and verify_parallel_cv.py (with parallel_cv_witness.py and their tests).


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m mojolearn",
        description=(
            "In identical mode, mojolearn returns the same bits on Apple, "
            "NVIDIA and AMD GPUs. Check that claim on this machine. See "
            "docs/VERIFY.md for what a local run does and does not prove."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "exit codes\n"
            "  0 verified   1 mismatch   2 usage   3 refused (fast build)\n"
            "  4 cannot run 5 no reference\n"),
    )
    sub = parser.add_subparsers(dest="command", metavar="<subcommand>")

    lm = sub.add_parser('verify-causal-lm',
        help='capture tiny loaded-model inference properties or compare two captures',
        description='End-to-end loaded-model logits, stateful decode, batch, reset and reload checks. '
                    'A successful capture or numerical comparison is not release qualification.')
    action = lm.add_mutually_exclusive_group(required=True)
    action.add_argument('--output', metavar='PATH', help='write a fresh capture; never overwrite')
    action.add_argument('--compare', nargs=2, metavar=('LEFT', 'RIGHT'),
                        help='compare matching captures without executing models')
    lm.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    lm.add_argument('--formats', nargs='+', choices=('float32', 'bfloat16', 'int8'),
                    default=['float32', 'bfloat16', 'int8'])
    lm.add_argument('--cpu-threads', type=int, default=1)
    lm.set_defaults(func=_causal_lm_dispatch)

    v = sub.add_parser(
        "verify",
        help="verify bounded public API identity, classical and neural training and inference",
        description=(
            "Default (no profile flag): bounded public API/TAPE checks with fault controls, the classic lanes "
            "on the base fixture, the bundled saved models and, on a GPU install, the GPU/CPU inference "
            "cross-check. --classic runs every classic lane (classical training and inference, the routine "
            "tape steps, loaded-weight neural inference) on every fixture with the bundled saved models; "
            "--neural runs the neural training, backward and optimizer lanes on every fixture; --all runs "
            "both in one process and one report. --quick samples one lane per family of the selected "
            "profile on the base fixture. Reports name the selected profile and every lane it leaves out."),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    v.add_argument("--json", action="store_true",
                   help="emit one JSON object instead of the human report")
    v.add_argument("--batch-checks", action="store_true",
                   help="include gradient, batch-size, ragged and sampler/replay probes in default, quick or selected-lane runs (already included in --classic, --neural and --all); missing references read OWED")
    v.add_argument("--coverage", action="store_true",
                   help="inspect all appendix variants, lane availability and batch contracts without fitting")
    v.add_argument("--report", action="store_true",
                   help="print the identity ledger shipped with the reference table: every admitted record (column, "
                        "device class, commit, file, sha256, lanes, how it was admitted), the admission and repack "
                        "receipts and where the full records and logs are; fits nothing")
    v.add_argument("--smoke", action="store_true",
                   help="for lanes this box can run but cannot judge, fit each TWICE on the base fixture and report "
                        "whether it ran, kept its shape, stayed finite and gave the same bits "
                        "both times. SMOKE is never VERIFIED and is counted separately; a FAILED "
                        "smoke is a real defect and fails the run. Off by default because two "
                        "full fits per lane is real work")
    v.add_argument("--include-pending", action="store_true",
                   help="also execute unqualified CPU routes and supported logical-shard drivers; stale references read OWED, and missing routes remain scope gaps")
    # THE PROFILES (Andrew, 2026-11-26): `--all` used to be the classic scope only, and the neural training lanes ran
    # only under a separate `--neural-training`. Now `--classic` and `--neural` name the two halves and `--all` is
    # both, in one sweep and one report. The old `--full` (alias of --all), `--neural-training`, `--training` (now
    # `--no-models`) and `--inference` (alias of --models-only) flags were removed with no alias.
    scope = v.add_mutually_exclusive_group()
    scope.add_argument("--classic", dest="profile", action="store_const", const="classic",
                       help="every classic lane on every fixture: the identity_break lanes outside neural "
                            "training (every lane on a GPU install, the public CPU reference lanes on a "
                            "CPU-only one) plus the portable GPU-trained models, including applicable "
                            "gradient, batch-size, ragged and sampler/replay probes; each cell part compared "
                            "with the reference table shipped in the wheel (docs/VERIFY.md)")
    scope.add_argument("--neural", dest="profile", action="store_const", const="neural",
                       help="every neural training, backward and optimizer lane on every fixture, with the "
                            "same probes and the same reference table")
    scope.add_argument("--all", dest="profile", action="store_const", const="all",
                       help="--classic and --neural together: every lane, the portable models and every probe "
                            "in one process, one report (one JSON, one set of counts, one verdict) and one exit "
                            "status; the cell workers run both profiles' cells in one parallel sweep. It also "
                            "runs the single-device verify commands, each with its own profile name, counts and "
                            "verdict: verify-distributed-program and verify-partitioned-program (logical shards "
                            "and stages on device 0), verify-graph, "
                            "verify-generation and verify-causal-lm (CPU and GPU captures compared on a GPU "
                            "install), one bundled recipe (verify-recipe) and one saved program checked with "
                            "verify-model. A capture with nothing to compare against reads OWED. One device only")
    scope.add_argument("--models-only", dest="models_only", action="store_true",
                       help="check bundled GPU-trained models through the saved-model loader, including "
                            "HostForest and HostGBDT, without training")
    v.add_argument("--show-paths", dest="show_paths", nargs="?", const="", default=None, metavar="LANE",
                   help="SEE THE TWO PATHS: read the activity record the last `verify --all` saved (or --from) and "
                        "show what each side did, running nothing. No LANE: every lane, CPU and GPU counts side by "
                        "side (device launches, bytes and calls to and from the device, host thread splits and "
                        "tasks) with each side's output hash. With LANE: that lane's CPU steps and GPU steps in "
                        "full, then both hashes (a DIVERGENT lane shows the two that differ)")
    v.add_argument("--from", dest="paths_from", metavar="PATH", default=None,
                   help="with --show-paths: a saved what-ran record or a verify --all JSON report, for example "
                        "one made on another machine")
    v.add_argument("--cpu-threads", type=int, default=1, metavar="N",
                   help="thread setting for supported CPU libraries (default: 1); capped below the available logical CPU count where possible; not a hard CPU or memory limit")
    v.add_argument("--quick", action="store_true",
                   help="representative checks from the selected profile (classic by default) on the base fixture")
    v.add_argument("--lanes", default="",
                   help="only these comma separated lanes within the selected profile (classic by default)")
    v.add_argument("--fixtures", default="",
                   help="only these comma separated fixtures")
    v.add_argument("--repeats", type=int, default=1,
                   help="fits per cell; two or more also catch a "
                        "cell that moves on this box (default %(default)s)")
    v.add_argument("--cell-timeout", type=float, default=120.0,
                   help="seconds allowed for each self-test or portable-model worker, and the "
                        "least allowed for each cell: a cell gets four times its lane's measured "
                        "seconds when that is longer; a cell past its limit fails and the sweep "
                        "goes on (default %(default)s)")
    v.add_argument("--cell-workers", dest="cell_workers", type=int, default=None, metavar="N",
                   help="cell worker processes at once (default: the process's core "
                        "allocation, bounded by available memory)")
    v.add_argument("--batch-cells", dest="batch_cells", type=int, default=None, metavar="N",
                   help="cells per worker process (default 24); a crash or "
                        "unhealthy-device signal runs the rest of that batch one cell per process")
    v.add_argument("--fresh-process-per-cell", dest="fresh_process_per_cell", action="store_true",
                   help="run every cell in its own process (slower; for diagnosis)")
    v.add_argument("--no-models", dest="no_models", action="store_true",
                   help="skip the portable models")
    # `--self-test` was renamed `--tamper-test` (Andrew, 2026-11-26), no alias.
    v.add_argument("--tamper-test", dest="tamper_test", action="store_true",
                   help="TAMPER WITH ONE INPUT AND SHOW VERIFY CATCHES IT: runs one lane twice, once untouched "
                        "and once with the first input column moved up by one ULP; passes only if the first "
                        "reads IDENTICAL and the second DIVERGENT. The perturbation is real arithmetic at run "
                        "time, not a printed verdict, and it needs no sabotage build. With --recipe: the "
                        "recipe's own tamper controls (one ULP moved on each device, a fast recipe, a data file "
                        "with another hash and a record of another version must each be caught)")
    v.add_argument("--cross-check", dest="cross_check", nargs="?", const="default",
                   choices=("quick", "default", "all"), default=None,
                   help="COMPARE YOUR GPU AGAINST YOUR CPU, on this machine. Fits "
                        "each lane once on the GPU, then asks the same fitted "
                        "model for the same held-out answer twice: from the GPU "
                        "estimator, and from the saved model reloaded through the "
                        "CPU host binding. It requires trusting nobody, because "
                        "you generated both sides on two different pieces of "
                        "hardware. It compares the infer part (cross-vendor "
                        "identity) and, where the lane has one, the batch part "
                        "(batch invariance, a different axis). 'quick' is one "
                        "lane per family on the base fixture, seconds; the "
                        "default is up to 24 lanes on the base fixture; "
                        "'all' runs every eligible lane on every fixture, "
                        "including on Apple, in sequential process batches. "
                        "--lanes and --fixtures explicitly select a custom "
                        "scope. Missing or failed checks exit nonzero. On a CPU-only "
                        "install it says so rather than silently skipping")
    v.add_argument("--check", metavar="MODEL", default=None,
                   help="CHECK YOUR OWN MODEL AND DATA ON THE GPU AND ON THE CPU of this "
                        "machine. MODEL is a file an estimator's save wrote; --estimator "
                        "names the class that saved it and --inputs a .npy or .npz file of "
                        "rows. The model answers --method for those rows twice in this process, "
                        "from the GPU estimator and from the same fitted model on device='cpu' "
                        "(a class without device= is loaded on the CPU with mojolearn.host_model "
                        "from the same file), and the report shows both sides (device, "
                        "binaries loaded, what the runtime counted while it ran, wall time, and the shape, dtype, SHA-256 and first "
                        "values of the output) and one verdict line: MATCH, or MISMATCH with "
                        "the index and the two values of the first differing element. It is "
                        "the same check --cross-check runs on the fixtures in the wheel. "
                        "identical mode only: fast makes no promise about bits and is "
                        "refused (exit 3). Without a GPU the CPU side is shown and the GPU side is "
                        "not applicable (exit 4). --cpu-threads sets the CPU side's threads")
    v.add_argument("--recipe", metavar="RECIPE", default=None,
                   help="VERIFY YOUR ALGORITHM, NOT ONLY A FITTED MODEL: RECIPE is a JSON file "
                        "(mojolearn.recipe(model, ...) writes one) that says how the model is made "
                        "(the estimator and its parameters or the layers of a Sequential, the seed, "
                        "the fit arguments, the data: a built-in generator or a file with its "
                        "SHA-256) and what to compare (digest_, the fitted parameters, predictions on "
                        "stated rows, score), or "
                        "example:NAME for a shipped one. It is fitted from scratch on every device "
                        "of this installation (the CPU, and the GPU when there is one), in this "
                        "process through the model's device=; the report prints IDENTICAL or DIVERGENT with the first differing "
                        "value (NOT FINITE, exit 5, when the answers agree but hold NaN or "
                        "infinity) and writes RECIPE.record.json (--record-out). --against RECORD then "
                        "compares with a record made on another machine or vendor; --self-test with "
                        "it shows the comparison can fail. identical mode only: a fast recipe, a "
                        "data file with another hash and a record of another version are refused "
                        "(exit 3)")
    v.add_argument("--against", metavar="RECORD", default=None,
                   help="with --recipe: a record of the same recipe made on another machine or "
                        "vendor, compared output by output")
    v.add_argument("--record-out", dest="record_out", metavar="PATH", default=None,
                   help="with --recipe: where to write the record (default RECIPE.record.json)")
    v.add_argument("--fit-both", dest="fit_both", action="store_true",
                   help="CHECK A FIT ON THE GPU AND ON THE CPU of this machine, for an "
                        "estimator whose fitted model cannot be loaded on the CPU: "
                        "--estimator CLASS (built with --fit-params, a JSON object of constructor "
                        "arguments) is fitted on --fit-inputs (and --fit-targets) once on each "
                        "side, in this process with device='cpu' and on the GPU, "
                        "and each fitted model answers --method for --inputs. Same report and "
                        "verdict as --check, with the CPU side's fit and wall time. Opt-in: "
                        "the CPU fit can be slow (--fit-rows N fits both sides on the first N "
                        "rows). A class the CPU does not run reports why (exit 4)")
    v.add_argument("--fit-inputs", dest="fit_inputs", metavar="FILE", default=None,
                   help="with --fit-both: the training rows, a .npy or .npz file")
    v.add_argument("--fit-targets", dest="fit_targets", metavar="FILE", default=None,
                   help="with --fit-both: the training targets, when the estimator takes them")
    # `--fit-params`, not `--params`: argparse accepts unique prefixes, so `--params` made the retired `--par X` parse
    # as `--params X` instead of a usage error (verify smoke 44831067327, test_retired_two_device_flags_are_usage_errors).
    v.add_argument("--fit-params", dest="params", metavar="JSON", default=None,
                   help="with --fit-both: the constructor arguments as a JSON object")
    v.add_argument("--fit-rows", dest="fit_rows", type=int, default=None, metavar="N",
                   help="with --fit-both: fit both sides on the first N training rows only")
    v.add_argument("--estimator", metavar="CLASS", default=None,
                   help="with --check: the mojolearn class whose save wrote MODEL, for "
                        "example RandomForestClassifier")
    v.add_argument("--inputs", metavar="FILE", default=None,
                   help="with --check: the rows to answer for, a .npy file or a .npz file "
                        "(its array X, else its first array)")
    v.add_argument("--method", metavar="NAME", default=None,
                   help="with --check: the method to check (default: predict when the "
                        "model has it, else transform)")
    # `--par`, `--par-devices` and `--par-self-test` (the two-device column
    # of the par-* lanes) were removed when multi-GPU verification was
    # retired (owner, 2026-10-31); argparse refuses them as unknown options.
    # TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by a417309926; code recoverable at a417309926^.
    # Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch
    v.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None,
                   help="DIFF TWO EVIDENCE DOCUMENTS, with us out of the loop. "
                        "Two people on different hardware each run "
                        "`verify --all --json-out mine.json`, swap files, and "
                        "run this: it compares every cell hash and bundled GPU/CPU result, reports where "
                        "they agree and differ, shows the two provenance blocks "
                        "side by side, and says whether the machines were "
                        "genuinely different. A cell present in only one "
                        "document is INCOMPARABLE, never a match. Needs no GPU, "
                        "no bindings and no network")
    v.add_argument("--commitment", metavar="DOC", default=None,
                   help="COMMIT TO YOUR OWN EVIDENCE DOCUMENT BEFORE YOU SEE "
                        "THEIRS. Writes a random nonce into DOC and prints a "
                        "64-character commitment over the document's cells, "
                        "its provenance block, its verification contract, its "
                        "binding digests and its own verdict. Publish that "
                        "line anywhere, by any means, BEFORE the two parties "
                        "exchange documents; then exchange them, nonces "
                        "included, and pass both lines back to --compare. "
                        "Without this step nothing stops whoever receives the "
                        "other file first from pasting its numbers into a "
                        "document carrying their own hardware. Adds no network "
                        "code and needs no GPU, no bindings and no repo")
    v.add_argument("--commitment-a", dest="commitment_a", metavar="C", default=None,
                   help="with --compare: the commitment published for the FIRST "
                        "document before the exchange, as the 64-character line "
                        "itself or a path to the .commitment file. A comparison "
                        "without commitments is not an error; it is labelled a "
                        "weaker result")
    v.add_argument("--commitment-b", dest="commitment_b", metavar="C", default=None,
                   help="with --compare: the same, for the SECOND document")
    v.add_argument("--challenge", metavar="DOC", default=None,
                   help="ANSWER A CHALLENGE NEITHER PARTY CHOSE, so the "
                        "document cannot have been written without running. A "
                        "commitment settles the ORDER of two documents; it "
                        "says nothing about execution, because the reference "
                        "table ships in the wheel with every expected cell "
                        "hash in it and a document can be written straight out "
                        "of it. After both parties publish their commitments "
                        "and exchange the two lines, this reruns DOC's own "
                        "lanes on a fixture derived from that pair, appends "
                        "the answers and prints a SECOND line to publish. "
                        "Needs --challenge-from. Costs about a ninth of what "
                        "--all cost on the same box")
    v.add_argument("--challenge-from", dest="challenge_from", nargs=2,
                   metavar=("C_A", "C_B"), default=None,
                   help="with --challenge: the two commitments published "
                        "before the exchange, as the 64-character lines "
                        "themselves or paths to the .commitment files. The "
                        "challenge is those two hashed together in sorted "
                        "order, so neither party controls it alone and neither "
                        "could have known it before both were published")
    v.add_argument("--challenge-commitment-a", dest="challenge_commitment_a", metavar="C",
                   default=None,
                   help="with --compare: the SECOND line the FIRST party "
                        "published, over their challenge response, before the "
                        "documents were exchanged. Two honest responses are "
                        "identical, so a response nobody was bound to can be "
                        "copied out of the other file. A comparison without "
                        "these is not an error; it is labelled a weaker result")
    v.add_argument("--challenge-commitment-b", dest="challenge_commitment_b", metavar="C",
                   default=None,
                   help="with --compare: the same, for the SECOND document")
    v.add_argument("--json-out", dest="json_out", metavar="PATH", default=None,
                   help="also write the full evidence document "
                        "(per-cell hashes computed here and expected, per-lane "
                        "timings, the sha256 of every binding loaded, and the "
                        "committed column each reference came from) to PATH")
    v.add_argument("--reference-table", dest="reference_table", metavar="PATH",
                   default=None,
                   help="compare against this table instead of "
                        "the one shipped in the wheel; with --emit-reference "
                        "and --lanes, update only those lanes in this base table")
    v.add_argument("--records", action="append", metavar="DIR", default=None,
                   help="MAINTAINER PATH, with --all --emit-reference: the "
                        "identity_break record directories or JSONs to build "
                        "the table from (default: the checkout's "
                        "verification/records/identity)")
    v.add_argument("--emit-models", dest="emit_models", metavar="DIR",
                   default=None,
                   help="MAINTAINER PATH, GPU install: save the portable "
                        "models and their manifest to DIR, keeping only "
                        "models whose file bytes equal the table's model "
                        "reference; every model the shipped bundle carries, "
                        "or --lanes x --fixtures (default base)")
    v.add_argument("--all-stages", dest="all_stages", action="store_true",
                   help="without --all: on a mismatch of the pinned k-means "
                        "card, list every diverging stage rather than only "
                        "the first")
    v.add_argument("--keep", action="store_true",
                   help="keep the card this run produced even when it "
                        "matched (a mismatched card is always kept)")
    v.add_argument("--reference-name", dest="reference_name",
                   default=_verify.REFERENCE_NAME,
                   help="which reference card in reference_cards/ to compare "
                        "against (default %(default)s)")
    v.add_argument("--emit-reference", metavar="PATH", default=None,
                   help="MAINTAINER PATH. Run the fixture and write a "
                        "provenance-stamped candidate reference card to "
                        "PATH instead of comparing. Refuses on a FAST build.")
    v.add_argument("--confirm-reference", metavar="PEER_CARD", default=None,
                   help="MAINTAINER PATH, second box. Run the fixture here, "
                        "stamp a local candidate (at --emit-reference PATH "
                        "if given), and compare it against PEER_CARD with "
                        "the one comparator. Exit 0 = the pair is ready for "
                        "install-reference.")
    v.set_defaults(func=_verify_dispatch)

    i = sub.add_parser(
        "install-reference",
        help="install an agreed pair of candidate cards as the shipped "
             "reference (host-side, no GPU)",
        description=(
            "Takes the producing vendor's candidate card and the confirming "
            "vendor's, refuses anything dishonest (FILL-IN token, profile "
            "mismatch, missing provenance, differing or unknown commits, a "
            "divergent pair), installs the produced card into "
            "mojolearn/reference_cards/ with the confirmation's provenance "
            "appended, removes the placeholder, and prints the filled "
            "docs/VERIFY.md provenance block for a human to paste. "
            "DEVIATION 927; the procedure is docs/VERIFY.md, 'Regenerating "
            "the reference card'."))
    i.add_argument("produced", help="the producing vendor's candidate card")
    i.add_argument("confirmed",
                   help="the confirming vendor's candidate card")
    i.add_argument("--reference-name", dest="reference_name",
                   default=_verify.REFERENCE_NAME,
                   help="install under this name in reference_cards/ "
                        "(default %(default)s)")
    i.set_defaults(func=_verify.cmd_install_reference)

    e = sub.add_parser(
        "env",
        help="print what this process loaded, without touching the GPU",
        description=(
            "The block `verify` prints above its verdict: version, numeric "
            "mode and how it was established, the extension that would run "
            "the fixture, host, device and commit. Nothing is fitted."))
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=_verify.cmd_env)

    f = sub.add_parser(
        "check-fixture",
        help="rebuild the pinned fixture and check it against the input "
             "hashes three vendors recorded",
        description=(
            "No GPU, no extension call. Rebuilds the E1U k-means fixture in "
            "numpy and hashes it, then compares against the input.x and "
            "input.centroids values every E1U leg printed. Run this first "
            "after any edit to the fixture generator: a card comparison "
            "against different input bytes measures nothing."))
    f.add_argument("--json", action="store_true")
    f.set_defaults(func=_verify.cmd_check_fixture)

    c = sub.add_parser(
        "conformance",
        help="export, validate and diff conformance bundles "
             "(docs/CONFORMANCE.md)",
        description=(
            "The identity claim as a portable artifact. `export` packages "
            "the pinned fixture -- frozen inputs, expected stage bytes, the "
            "identity-trace card, a SHA-256 manifest -- into a bundle an "
            "external implementation can check itself against without "
            "running Mojo or Python. `validate` structurally checks a "
            "bundle, or grades an implementation-report.json against one. "
            "`diff` localizes the first diverging stage through "
            "tools/identity_trace_diff.py, the repository's one comparator. "
            "Exit codes: 0 pass, 1 fail (named), 2 could-not-judge."))
    csub = c.add_subparsers(dest="conf_command", metavar="<subcommand>")

    ce = csub.add_parser(
        "export",
        help="produce a format v1 bundle directory",
        description=(
            "Default: run the pinned fixture on this machine (needs an "
            "identical-mode build and a GPU; refuses on FAST) with raw "
            "stage dumps, and assemble the bundle. --from-card assembles "
            "host-side from an existing candidate card whose .bin dumps "
            "sit beside it; no GPU, no extension import."))
    ce.add_argument("out", help="bundle directory to create")
    ce.add_argument("--from-card", metavar="CARD", default=None,
                    help="assemble from this card (its <card>.<seq>.<tag>"
                         ".bin dumps must sit beside it) instead of "
                         "running the fixture")
    ce.add_argument("--force", action="store_true",
                    help="write into a non-empty directory")
    ce.set_defaults(func=_conformance.cmd_export)

    cv = csub.add_parser(
        "validate",
        help="structural check of a bundle, or grade an external "
             "implementation report against it",
        description=(
            "Without --report: every listed file present and SHA-256-clean, "
            "every stage's expected bytes/digest consistent with the card "
            "and the manifest; a wrong hash names the file, a missing stage "
            "names the stage. With --report: grades an external "
            "implementation-report.json; a profile mismatch refuses before "
            "any byte is compared."))
    cv.add_argument("bundle", help="bundle directory")
    cv.add_argument("--report", metavar="REPORT.json", default=None,
                    help="an external implementation's result file "
                         "(format: docs/CONFORMANCE.md section 5)")
    cv.set_defaults(func=_conformance.cmd_validate)

    cd = csub.add_parser(
        "diff",
        help="first-divergence localization through the one comparator",
        description=(
            "Synthesizes a card from --report's per-stage FNV-1a64 column "
            "(or, with --self, from the bundle's own expected/ bytes) and "
            "hands it with the bundle's card to "
            "tools/identity_trace_diff.py. Same verdict vocabulary: "
            "RESULT: IDENTICAL / DIVERGENT; FIRST DIVERGENCE names the "
            "stage."))
    cd.add_argument("bundle", help="bundle directory")
    cd.add_argument("--report", metavar="REPORT.json", default=None,
                    help="diff the bundle's card against this report")
    cd.add_argument("--self", dest="self", action="store_true",
                    help="diff the bundle's card against its own expected/ "
                         "bytes (the corruption witness)")
    cd.add_argument("--all", action="store_true",
                    help="list every diverging stage, not only the first")
    cd.set_defaults(func=_conformance.cmd_diff)

    # `python -m mojolearn conformance` bare: help, exit 2, same reasoning
    # as the top level -- no default subcommand.
    d = sub.add_parser(
        "identity",
        help="run identity checks on this box against the admitted reference table",
        description=(
            "Runs the installed identity harness under the identical tier and "
            "compares its train, inference, model and property values with the admitted "
            "reference table. Each reference retains its original vendor and "
            "source record. On a CPU-only install only applicable CPU lanes run. "
            "Needs numpy. Use --fixtures base --repeats 1 for a smaller check; "
            "--keep retains the actual local harness column."),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    d.add_argument("--check", action="store_true",
                   help="resolve the harness, the columns and the commit "
                        "witness and run nothing (exit 0 ready, 5 missing)")
    d.add_argument("--lanes", default="",
                   help="comma separated subset of the admitted table's lanes "
                        "(default: historical record scope on this box)")
    d.add_argument("--fixtures", default="",
                   help="comma separated subset of the harness's fixtures "
                        "(default: all nine)")
    d.add_argument("--repeats", type=int, default=1,
                   help="fits per cell (default %(default)s); a hash equal to "
                        "another box's is already stable, so raise it only to "
                        "classify a cell that diverged")
    d.add_argument("--vendor", default=None,
                   help="the box label written into the local column "
                        "(default: the harness's own, cpu-<model> or the "
                        "machine architecture)")
    d.add_argument("--keep", metavar="PATH", default=None,
                   help="write the local column here instead of a temporary "
                        "directory (it is always kept)")
    d.add_argument("--json", action="store_true",
                   help="emit one JSON object as the verdict instead of the "
                        "human line (the harness's own output still streams)")
    d.set_defaults(func=_identity.cmd_identity)

    from . import _verify_model
    _verify_model.add_parser(sub)
    from . import _verify_generation
    _verify_generation.add_parser(sub)
    from . import _verify_distributed_program
    _verify_distributed_program.add_parser(sub)
    from . import _verify_graph
    _verify_graph.add_parser(sub)
    from . import _verify_partitioned_program
    _verify_partitioned_program.add_parser(sub)

    c.set_defaults(func=lambda _args: (c.print_help(),
                                       _verify.EXIT_USAGE)[1])

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    # kept so `verify --all` with no numeric mode chosen can run itself again
    # under the identical tier with the same arguments
    args.argv = list(sys.argv[1:] if argv is None else argv)
    if getattr(args, "func", None) is None:
        # NO DEFAULT SUBCOMMAND. `python -m mojolearn` with no argument must
        # not quietly run the check: a bare invocation that fits on a GPU is
        # a surprise, and a bare invocation that prints a verdict nobody
        # asked for is how a green line ends up quoted out of context.
        parser.print_help()
        return _verify.EXIT_USAGE
    # NumPy absent for a command that needs it: one line, exit 4, before the thread-budget child, any fit, any
    # output file and any lane verdict (a late ImportError inside a lane would read as a failed or skipped lane).
    missing = _numpy_refusal(args)
    if missing is not None:
        print(f"mojolearn: {missing}", file=sys.stderr)
        return _verify.EXIT_CANNOT_RUN
    from ._verify_resources import run_with_budget
    try:
        resource_exit = run_with_budget(args)
    except ValueError as exc:
        parser.error(str(exc))
    if resource_exit is not None:
        return resource_exit
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

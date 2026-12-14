#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE EVIDENCE TABLE: the accumulated record of what really ran, one row per check, keyed by what decides its answer
(lane w26-evidence, 2026-12-12; tools/cpu_central.sh check <sha> affected|main|release, tools/cpu_central.sh evidence).

Andrew, 2026-12-12: "i want evidence of things WORKING in main but without REDUNDANT runs."

THE ROWS (kind, name) and their KEYS (sha256 over canonical JSON; the commit is never an input: two commits with the
same inputs have the same key):
  native <check>     every native check of the CPU column (tools/ops/native_checks_report.py testsuite_paths). Its
                     verdict key, tools/ops/native_testsuite_cache.py check_fields: its own source closure, the run-time
                     data its literals name, the member copy it is compiled from, the flags, the compiler (never the
                     check machinery: KEYS DEPEND ON CHECK INPUTS, COMPILER AND FLAGS ONLY there); a LINKED check (it
                     imports mojo_api, so its answers are the C library's) also the library key
  adapter <name>     each of the ten adapter suites replaying every conformance case: the blobs of every file it reads
                     (its own tree, its generator template, the shared value forms and ABI, the case file:
                     tools/ops/check_tiers.py ADAPTER_PATHS, TEMPLATE_ADAPTER, ALL_ADAPTERS, CASES, less
                     ADAPTER_MACHINERY, what runs them), pixi.toml and pixi.lock, and the library key
  verify cpu/<unit>  THE RELEASE TIER ONLY (lane w99-verify-release-only, below): the C runner's verify lanes of one
                     library unit (MOJOLEARN_VERIFY_UNITS): the unit's verify key
                     (tools/ops/capi_split.py verify_keys: its closure, the front's, its references, flags, toolchain),
                     the C runner's files (src/capi/tests/, tools/ops/capi_smoke.sh) and the unit keys of the units its
                     lanes reach through a seam (tools/ops/check_tiers.py THE SEAM REACH: a stack unit's edit moves its
                     callers' rows)
  verify-smoke cpu   THE AFFECTED AND MAIN TIERS, in place of the 25 rows above: THE VERIFY SMOKE, the verify lanes of
                     ONE unit (smoke_unit: the unit with the fewest lanes among those with at least one lane and at
                     least one recorded reference, else among those with a lane) with the verify command's refusals and
                     the tamper check, keyed by that unit's verify row key (its unit key, the C runner's files, its
                     reach) and the unit's name
  verify <column>    the release only: a device column's core verify as the release admitted it (cpu, metal, cuda, ptx,
                     hip; tools/release_capi.py admit), keyed by the sha256 of its evidence document
The LIBRARY KEY is the key over every library's BUILD key (the front and every unit: library_build_key, lane
w53-core-reach), so a change to any library's bytes moves every linked check and adapter; a unit-front check holds the
units' build keys only (units_build_key).

A ROW holds: verdict (passed | failed | owed: a verify unit whose lanes match but some reference is not recorded yet,
RECORD OWED in a round, AGENTS.md "RELEASE-ONLY WORK"), key, ran_sha and ran_date (the commit and day at which that
exact code last really ran), job (the box job's results tag), seconds, log (its log beside the table) and detail.

VERIFICATION IS RECORDED ONCE, AT THE RELEASE (lane w99-verify-release-only, 2026-12-14; Andrew: "do what you think is
best"; AGENTS.md "Verify once, before the release, at the very end"). Outside the release no reference is recorded for
most lanes (2,959 of 3,596 owed, 222 differing from a stale reference), so the 25 `verify cpu/<unit>` rows of every
main job came back owed: minutes of every job on rows that could verify nothing. The affected and main tiers' keys
therefore hold no `verify cpu/<unit>` row and one `verify-smoke cpu` row, which keeps verify WORKING and able to FAIL
between releases (AGENTS.md "The verify command is protected"): it passes when the C runner's verify of the smoke unit
answered (`verify units <unit>` line), refused nothing, gave one digest per lane twice (unstable is a failure), ran at
least one lane, and the tamper check ran (its line) with no failed check of the verify part (src/capi/tests/
smoke_verify.h: the verify refusals, the tamper's digest move). Owed lanes, and lanes the runner calls RECORD OWED (a
reference older than the code: bits may change between versions), do not fail it. The release tier is unchanged: every
unit's row, strict, required passed. A `verify cpu/<unit>` row a main job finds in the box's table is not in its keys,
so it is neither planned, run, refused nor written: it stays on the box for the release to overwrite.
THE SMOKE'S UNIT (audit w99a-verify-release-only): the smallest unit (fewest lanes) among those that HAVE a recorded
reference (src/core/verify_references/<unit>.json), so the smoke also takes the verify's compare-against-a-reference
path, not only the owed one; when no unit has a reference, the smallest unit with a lane. 2026-12-14: the smallest
units (nnscvi 5 lanes, formats 11, lmtok 12, lmbyte and lmcausal 25) have no reference, kernel (48 lanes, 5 references)
is the smoke. A reference that differs is still RECORD OWED (bits may change between versions), never a failure of the
smoke: nothing is recorded during development.
THE RELEASE'S VERIFY SCOPE (audit w99a-verify-release-only): the C runner and the Lean test refuse the strict word with
a unit list or `none` (src/capi/tests/smoke_verify.h smoke_verify, lean/Tests/Main.lean testVerifyScope: the strict
verify runs every lane), so the release job (tools/ops/cpu_box_checks_job.sh) runs EVERY lane strictly when the plan
runs any unit (MOJOLEARN_VERIFY_UNITS=all; `update --units all` then records every unit's row at this sha), and, when
the plan carries every unit, no lane and no strict word (`none`: nothing to record, the carried rows kept).

THE ACCUMULATION. Every run, of any tier, UPDATES ONLY THE ROWS IT REALLY RAN (`update`): a native check that ran (not
carried), an adapter that replayed every case (a scoped replay of the affected tier is not the suite; a failure is
recorded whatever its scope), the verify units its C runner ran. A row whose key is unchanged keeps its verdict, sha
and log. A run CARRIES, never reruns, every PASSED row whose stored key equals its key now (`plan`): unchanged
code gives the same answer (AGENTS.md "Every check runs once per content"). A FAILED row runs again in every run until
it passes (lane w32-tools-audit, 2026-12-12): keys hold check inputs, compiler and flags only, never the tooling
(tools/ops/native_testsuite_cache.py KEYS DEPEND ON CHECK INPUTS, COMPILER AND FLAGS ONLY), so a failure the
machinery caused (box job cpc1-0101: the forms and tools units red on the box's environment) is turned green by
fixing the machinery, never carried red until the check's own code moves. The table is overwritten in
place on the box ($CPU_CHECKS_HOME/tiers/table/: verdicts.tsv and logs/; a new box starts from the committed
docs/tests/latest/), and a copy goes into every job's results (verdict-table/), which tools/box_persist_run.sh keeps in R2:
the complete history is there, never in the tree.

THE REPOSITORY COPY, docs/tests/latest/ (verdicts.tsv, logs/, README.md), is written by `write` ONLY in the all-green
state for one sha: every row that sha has (verdict-table/keys.tsv of a job at that sha) present, of the same key and passed
(an owed verify unit is refused: only the release's keys hold verify units; a main job's hold the smoke). A red,
missing or stale-key row refuses the whole write and is named; nothing is written. So main shows only passing
evidence, each row naming the sha that proved it. The directory is deleted and written whole each time: no dated
file, no second copy. `add-columns` joins the release's admitted device columns; `gate` is THE RELEASE GATE
(tools/release_capi.py freeze-commit and publish, .github/workflows/release-provenance.yml).

    keys --sha S --out FILE [--tier T] [--names FILE] [--adapters all|a,b] [--flags F] [--timeout T] [--unit-keys-out F]
         [--unit-reach-out F]
        every row's key at S (one line each; `-` when a native key cannot be computed); the unit keys and the seam
        reach for `lib`
    plan --keys FILE --table DIR --out DIR [--native FILE] [--adapters a,b] [--units all] [--results DIR] [--all]
        the rows to really run (stale, missing or failed) and the carried ones; DIR/run-native.txt, run-adapters.txt,
        run-units.txt, run-forms.txt, carried.txt; the carried native checks' results into --results (marked
        `reused:`); prints EVIDENCE lines: the counts, the estimated wall time (and `EVIDENCE seconds N`), the
        tree-hash fallbacks
    update --table DIR --keys FILE --run RES --sha S --job TAG [--units U]   the rows RES really ran, nothing else
    last --table DIR --names FILE                     per check: the sha it last really ran at
    write --run DIR [--repo R]                        docs/tests/latest/ from a fetched job (tools/cpu_central.sh evidence)
    add-columns --sha S --column-report C=FILE ... [--repo R]   the release's admitted device columns join the table
    gate --sha S [--columns cpu,metal,cuda,ptx,hip] [--repo R]

THE RELEASE (tools/release_capi.py, `check <sha> release`) reads the same table: rows proven at an earlier sha with the
same key are carried. What still really runs at the release, once: every row with no stored verdict or a moved key,
and the cross-device verify of every unit whose key changed since its reference was recorded. The device columns'
reuse stays tools/release_changed.py's, through tools/ops/core_verify_column.sh --reuse-unchanged with the priors the
release passes (none under --record-all): this table never stands in for a device column; it only records what the
release admitted. `check <sha> release --all` carries nothing.

Parallel: the native keys are one parse of the import graph across the cores (check_sources.SourceGraph), the unit
keys' closure walks run on a thread pool (capi_split.verify_keys), the adapter keys read one `git ls-tree`; the rest
reads and writes small files. Python is a testing tool here (no product logic).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import check_tiers as CT  # noqa: E402  (the adapters' file sets, the unit keys)

FORMAT = "mojolearn.verdict-table.v2"
KEYS_FORMAT = "mojolearn.verdict-keys.v1"
KEY_SCHEMA = "mojolearn.verdict-key.v1"
COLUMNS = ("kind", "name", "verdict", "key", "ran_sha", "ran_date", "job", "seconds", "log", "detail")
TABLE = "verdicts.tsv"
#: THE ONE FIXED PLACE in the repository (AGENTS.md "Test results in the repository")
LATEST = Path("docs") / "tests" / "latest"
#: the release's device columns (tools/release_capi.py COLUMNS)
DEVICE_COLUMNS = ("cpu", "metal", "cuda", "ptx", "hip")
#: the files of the C runner, whose verify lanes the `verify cpu/<unit>` rows are
C_RUNNER = CT.ADAPTER_PATHS["c"]
#: the toolchain pin the adapters' test environments come from
TOOLCHAIN = ("pixi.toml", "pixi.lock")
#: what RUNS the adapter suites (their scheduler and the toolchain installs), in no adapter key (lane w32-tools-audit:
#: keys depend on check inputs, compiler and flags only); still selected by a change (check_tiers.ALL_ADAPTERS), and a
#: failed row always runs again, so a fix here turns a red adapter green
ADAPTER_MACHINERY = ("tools/ops/adapter_tests_job.sh", "tools/ops/adapter_toolchains.sh")
#: the largest single log the repository copy takes
MAX_BYTES = 20 * 1024 * 1024
#: a row never timed: the estimate, seconds
DEFAULT_SECONDS = {"native": 120, "adapter": 900, "verify": 60, "verify-smoke": 60}
NO_KEY = "-"
#: THE VERIFY SMOKE's row of the affected and main tiers (module note VERIFICATION IS RECORDED ONCE, AT THE RELEASE)
SMOKE = ("verify-smoke", "cpu")
#: a unit's lane count in its generated verify table (tools/ops/gen_verify_table.py: src/core/verify_table_<unit>.mojo)
_LANE_COUNT = re.compile(r"^comptime VERIFY_([A-Z0-9_]+)_LANE_COUNT = (\d+)\s*$", re.M)
_ADAPTER_LINE = re.compile(r"^- ([a-z]+): (green|red|skipped)\b(.*)$", re.M)
_C_VERIFY = re.compile(r"capi_smoke: verify (\d+) lanes: (\d+) matched, (\d+) differ, (\d+) owed, (\d+) refused")
#: the C runner's line when it ran named units (MOJOLEARN_VERIFY_UNITS a list: the smoke's unit, or the units a run
#: names; src/capi/tests/smoke_verify.h), the units first. Box job cpc1-0011 (2026-12-14): only the whole-run line above
#: was read, so a green main job recorded no verify row and `write` refused all 25 as missing
_C_VERIFY_UNITS = re.compile(r"capi_smoke: verify units (\S+): exit -?\d+, (\d+) matched, (\d+) differ, (\d+) owed, "
                             r"(\d+) refused, (\d+) unstable")
#: the C runner's tamper line (smoke_verify.h verify_tamper: printed after its checks, whatever they found)
_C_TAMPER = re.compile(r"capi_smoke: verify tamper \S+ outcome (\S+) \(untampered (\S+)\)")
#: lane w101-verify-c-path: the C runner's replay of the lanes through the C functions (smoke_verify.h THE C PATH); a
#: lane whose digest through C differs from the core's fails the smoke in every mode
_C_VERIFY_C_PATH = re.compile(r"capi_smoke: verify C path: (\d+) lanes equal, (\d+) differ, (\d+) not replayable")
#: a failed check of the verify part (capi_smoke.c CHECK: `capi_smoke: FAIL <file>:<line>: `, to the log's stderr):
#: the verify refusals, the twice-run and the tamper's digest move are all checks of smoke_verify.h
_C_VERIFY_FAIL = re.compile(r"capi_smoke: FAIL \S*smoke_verify\.h:\d+")
#: the C runner's own word that the lanes differing from a reference are RECORD OWED (a round, not the strict release
#: verify: bits may change between versions, the reference is recorded at the release); without it a differ is a failure
_C_RECORD_OWED = re.compile(r"^capi_smoke: verify RECORD OWED: ", re.M)
_SECONDS = re.compile(r"\b(\d+)s\b")
#: a line naming a credential is dropped whole (an environment variable naming a secret, an HTTP credential header, a
#: presigned URL's signature, an AWS-style key id, a private key block, a JSON credential field). Narrow on purpose: a
#: log line about a tokenizer or a table's "key" stays
_SECRET = re.compile(
    r"\b[A-Z0-9_]*(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|PRIVATE_KEY|R2_KEY)[A-Z0-9_]*="
    r"|(?i:authorization:\s|bearer\s+[A-Za-z0-9._~+/-]{12,}|x-amz-(credential|signature|security-token)"
    r"|[?&](signature|x-amz-signature|sig)=|\"(access_key_id|secret_access_key|session_token|token)\"\s*:)"
    r"|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY")
#: a box's worktree path of a run (`/root/cpu-checks/wt/<tag>/`): made repository-relative
_BOX_PATH = re.compile(r"/root/cpu-checks/wt/[^/\s'\"]+/")


def key_of(fields) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _cell(text, limit: int | None = None) -> str:
    text = " ".join(str(text if text is not None else "").split())
    return text[:limit] if limit else text


def clean_text(text: str) -> tuple[str, int]:
    """(the text with every credential line dropped and box worktree paths made repository-relative, lines dropped)."""
    out, dropped = [], 0
    for line in text.splitlines():
        if _SECRET.search(line):
            dropped += 1
            continue
        out.append(_BOX_PATH.sub("", line))
    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), dropped


# ---- the table ------------------------------------------------------------------------------------------------------

def read_table(directory) -> tuple[dict, dict]:
    """({format, sha, ...} of line 1, {(kind, name): row}) of DIRECTORY/verdicts.tsv; ({}, {}) when absent. A table of
    another format carries no row (its keys are not these keys)."""
    path = Path(directory) / TABLE
    if not path.is_file():
        return {}, {}
    lines = path.read_text(errors="replace").splitlines()
    words = lines[0].lstrip("# ").split() if lines else []
    head = {"format": words[0] if words else ""}
    head.update(dict(zip(words[1::2], words[2::2])))
    if head["format"] != FORMAT:
        return head, {}
    rows = {}
    for line in lines[2:]:
        cells = line.split("\t")
        if len(cells) == len(COLUMNS):
            row = dict(zip(COLUMNS, cells))
            rows[(row["kind"], row["name"])] = row
    return head, rows


def write_table(directory, rows: dict, **head) -> Path:
    """DIRECTORY/verdicts.tsv, rows sorted, written whole (a temporary file renamed over it)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    words = " ".join(f"{k} {v}" for k, v in head.items())
    body = ["\t".join(_cell(row.get(c), 240 if c == "detail" else None) for c in COLUMNS)
            for _, row in sorted(rows.items())]
    tmp = directory / f".{TABLE}.{os.getpid()}.part"
    tmp.write_text("\n".join([f"# {FORMAT} {words}".rstrip(), "\t".join(COLUMNS)] + body) + "\n")
    os.replace(tmp, directory / TABLE)
    return directory / TABLE


# ---- the keys -------------------------------------------------------------------------------------------------------

def tree_blobs(repo: Path, sha: str = "HEAD") -> dict[str, str]:
    """{path: blob id} of every file of the commit (one `git ls-tree`: git has hashed them already)."""
    out = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "-z", sha], check=True, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE).stdout.decode(errors="replace")
    blobs = {}
    for entry in out.split("\0"):
        meta, _, path = entry.partition("\t")
        parts = meta.split()
        if path and len(parts) == 3 and parts[1] == "blob":
            blobs[path] = parts[2]
    return blobs


def adapter_reads(adapter: str, path: str) -> bool:
    """A file whose change can change ADAPTER's suite: its own files, its generator template (another adapter's
    template is not its input), what every adapter reads, the case file, the toolchain pin."""
    name = Path(path).name
    if path in ADAPTER_MACHINERY:
        return False
    if path.startswith("tools/ops/adapter_templates/") and name in CT.TEMPLATE_ADAPTER:
        return CT.TEMPLATE_ADAPTER[name] == adapter
    return (CT._under(path, CT.ADAPTER_PATHS[adapter]) or CT._under(path, CT.ALL_ADAPTERS)
            or CT._under(path, CT.CASES) or path in TOOLCHAIN)


def adapter_key(blobs: dict, adapter: str, library: str) -> str:
    files = {p: b for p, b in blobs.items() if adapter_reads(adapter, p)}
    return key_of({"schema": KEY_SCHEMA, "kind": "adapter", "adapter": adapter, "files": files, "library": library})


def library_key(units: dict) -> str:
    return key_of({"schema": KEY_SCHEMA, "kind": "library", "units": units})


# THE LIBRARY'S BYTES, NOT THE VERIFY'S INPUTS (lane w53-core-reach, 2026-12-13). A linked check and an adapter run the
# built C library, a unit-front check runs its own program beside the built UNITS: what decides their answers is those
# libraries' bytes, whose inputs are the LIBRARY BUILD KEYS (tools/ops/core_reach.py library_build_keys: each library's
# own closure, a unit's seam, flags, toolchain, byte-changing build steps). The verify keys (library_key above) also
# hold the front's whole closure in every unit, the verify references, tables and reached units, so an edit of a verify
# reference or of any front file re-ran every unit-front check and adapter. Used when the caller has the build keys
# (cmd_keys); library_key stays the form without them.
def library_build_key(build: dict) -> str:
    """The key of the whole built library (the front and every unit): linked checks and adapters."""
    return key_of({"schema": KEY_SCHEMA, "kind": "library-build", "libraries": build})


def units_build_key(build: dict) -> str:
    """The key of the built UNITS (the front left out: a unit-front check compiles its own front code, its program
    stands in the front's place in its run directory and never loads the front library)."""
    return key_of({"schema": KEY_SCHEMA, "kind": "units-build", "units": {u: k for u, k in build.items() if u != "front"}})


def verify_key(blobs: dict, unit_key: str, reached: dict | None = None) -> str:
    """A unit's verify row key: its unit key, the C runner's files and, when it reaches any, the unit keys of the
    units its lanes reach through a seam (REACHED {unit: key}; check_tiers.py THE SEAM REACH): a stack unit's edit then
    moves the rows of the units whose lanes run its code. A unit that reaches none keeps the key it had before."""
    runner = {p: b for p, b in blobs.items() if CT._under(p, C_RUNNER)}
    fields = {"schema": KEY_SCHEMA, "kind": "verify", "column": "cpu", "unit": unit_key, "runner": runner}
    if reached:
        fields["reach"] = dict(sorted(reached.items()))
    return key_of(fields)


def lane_counts(repo: Path, units) -> dict[str, int]:
    """{unit: its verify lane count} for each of UNITS with a generated verify table (src/core/verify_table_<unit>.mojo
    `comptime VERIFY_<UNIT>_LANE_COUNT = N`); a unit with no table (a stack unit) is absent."""
    out = {}
    for u in units:
        path = Path(repo) / "src" / "core" / f"verify_table_{u}.mojo"
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        counts = {name: int(n) for name, n in _LANE_COUNT.findall(text)}
        if u.upper() in counts:
            out[u] = counts[u.upper()]
    return out


def reference_counts(repo: Path, units) -> dict[str, int]:
    """{unit: its recorded references} for each of UNITS with a references file (src/core/verify_references/<unit>.json
    `lanes`: one digest per lane, tools/ops/gen_verify_table.py --record); a unit with no readable file is absent."""
    out = {}
    for u in units:
        path = Path(repo) / "src" / "core" / "verify_references" / f"{u}.json"
        try:
            lanes = json.loads(path.read_text(errors="replace")).get("lanes")
        except (OSError, ValueError, AttributeError):
            continue
        out[u] = sum(1 for v in lanes.values() if v) if isinstance(lanes, dict) else 0
    return out


def smoke_unit(repo: Path, units) -> tuple[str, int] | None:
    """THE VERIFY SMOKE's unit, by rule (module note THE SMOKE'S UNIT): (the unit with the fewest verify lanes among
    those with at least one lane and at least one recorded reference, else among those with a lane; its lane count),
    the first by name on a tie; None when no unit has a lane. (2026-12-14: kernel, 48 lanes, 5 references; the smaller
    nnscvi, formats, lmtok, lmbyte and lmcausal have none.)"""
    counts = {u: n for u, n in lane_counts(repo, units).items() if n > 0}
    if not counts:
        return None
    refs = reference_counts(repo, counts)
    pool = [u for u in counts if refs.get(u, 0) > 0] or list(counts)
    u = min(sorted(pool), key=lambda x: counts[x])
    return u, counts[u]


def smoke_key(blobs: dict, unit: str, unit_key: str, reached: dict | None = None) -> str:
    """The `verify-smoke cpu` row's key: the smoke unit's name and its verify row key (verify_key: the unit key, the C
    runner's files, the unit keys of its reach), so it moves when they do, or when another unit becomes the smoke's."""
    return key_of({"schema": KEY_SCHEMA, "kind": "verify-smoke", "column": "cpu", "unit": unit,
                   "verify": verify_key(blobs, unit_key, reached)})


def compute_keys(repo: Path, sha: str, names: list[str], flags: list[str], timeout: str = "900",
                 adapters=CT.ADAPTERS, units: dict | None = None, environ=None,
                 build: dict | None = None, check_tree: Path | None = None,
                 reach: dict | None = None, tier: str = "release") -> list[tuple[str, str, str, str]]:
    """[(kind, name, key, note)] of every row at SHA: each named native check (NO_KEY when its key cannot be computed:
    a checkout without a compiler, or a fault named in the environment), each adapter, and for the `release` TIER each
    unit's verify, for any other tier the one `verify-smoke cpu` row (module note VERIFICATION IS RECORDED ONCE, AT THE
    RELEASE; NO_KEY when no unit has a lane, its note naming the smoke's unit and lane count otherwise). NOTE names
    a tree-hash fallback (an import the walker could not resolve) or why a key is missing. BUILD: the library build
    keys (library_build_key); without them the library is keyed by the verify keys (library_key). CHECK_TREE: the check
    tree a unit-front check's source is read in (native_testsuite_cache.check_fields). REACH: {unit: the units its
    lanes reach} (check_tiers.unit_reach), whose unit keys join that unit's verify key."""
    import native_testsuite_cache as ntc
    units = units if units is not None else CT.unit_keys(repo, "host", "identical")
    library = library_build_key(build) if build else library_key(units)
    front_units = units_build_key(build) if build else library
    keyed = {n: f for n, f in ntc.check_fields(repo, "cpu", names, flags, timeout, environ, library=library,
                                               units=front_units, check_tree=check_tree)}
    out = []
    for n in names:
        if n in keyed:
            unresolved = keyed[n].get("unresolved") or []
            note = ("tree-hash fallback: " + "; ".join(unresolved[:3])) if unresolved else ""
            out.append(("native", n, ntc.key_of(keyed[n]), note))
        else:
            out.append(("native", n, NO_KEY, "no key: no compiler in the checkout, a fault in the environment or not "
                                             "a check"))
    blobs = tree_blobs(repo, sha)
    out += [("adapter", a, adapter_key(blobs, a, library), "") for a in adapters]
    reach = reach or {}

    def reached(u):
        return {v: units[v] for v in reach.get(u, ()) if v in units}
    if tier == "release":
        out += [("verify", f"cpu/{u}", verify_key(blobs, k, reached(u)), "") for u, k in sorted(units.items())]
        return out
    smoke = smoke_unit(repo, units)
    if smoke is None:
        out.append((*SMOKE, NO_KEY, "no key: no unit of the library has a verify lane (src/core/verify_table_*.mojo)"))
    else:
        u, n = smoke
        out.append((*SMOKE, smoke_key(blobs, u, units[u], reached(u)), smoke_note(u, n)))
    return out


#: the smoke row's note in a keys file: its unit and lane count (smoke_of reads the unit back)
_SMOKE_NOTE = re.compile(r"^smoke unit (\S+) \((\d+) lanes\)")


def smoke_note(unit: str, lanes: int) -> str:
    return f"smoke unit {unit} ({lanes} lanes)"


def smoke_of(notes: dict) -> str:
    """The smoke's unit named by a keys file's notes (read_keys), "" when it has no smoke row (a release keys file)."""
    m = _SMOKE_NOTE.match(notes.get(SMOKE, ""))
    return m.group(1) if m else ""


def write_keys(path: Path, sha: str, tier: str, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {KEYS_FORMAT} sha {sha} tier {tier}\n" + "".join("\t".join(r) + "\n" for r in rows))


def read_keys(path: Path) -> tuple[dict, dict, dict]:
    """({sha, tier}, {(kind, name): key}, {(kind, name): note}) of a keys file; empties when absent."""
    path = Path(path)
    if not path.is_file():
        return {}, {}, {}
    lines = path.read_text(errors="replace").splitlines()
    words = lines[0].lstrip("# ").split() if lines else []
    head = dict(zip(words[1::2], words[2::2])) if words and words[0] == KEYS_FORMAT else {}
    keys, notes = {}, {}
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) >= 3:
            keys[(cells[0], cells[1])] = cells[2]
            notes[(cells[0], cells[1])] = cells[3] if len(cells) > 3 else ""
    return head, keys, notes


def fallbacks(notes: dict) -> list[str]:
    return [f"{k} {n}: {v[len('tree-hash fallback: '):]}" for (k, n), v in sorted(notes.items())
            if v.startswith("tree-hash fallback: ")]


# ---- the plan: what really runs, what is carried --------------------------------------------------------------------

def plan(keys: dict, rows: dict, table: Path, native=None, adapters=None, units: bool = False,
         everything: bool = False, smoke: str = "") -> tuple[dict, list, dict]:
    """({"native": [...], "adapter": [...], "verify": [units]}, carried rows, {stale, missing, failed, for_verify}) over
    the rows KEYS has, restricted to the NATIVE checks and ADAPTERS given (None: every keyed one) and to the verify units
    when UNITS. A row is carried when its stored key equals its key now and it PASSED (and, for a native check, its
    result text is beside the table: the reused result is written from it); otherwise it runs. EVERYTHING carries
    nothing (`release --all`). An OWED verify unit is never carried (lane w46-plan): only a release keys file holds
    verify units (compute_keys), and the release's writer and gate refuse an owed row (`complete`, `release_gate`), so
    it runs under the release's strict verify. (Lane w99-verify-release-only removed the main tier's carry of an owed
    unit, and the `strict` switch that turned it off for the release: a main keys file holds no verify unit.) Any
    verdict other than passed (owed, a blank or unknown cell) runs.
    A verify unit to run makes the C runner run (its log is the verify's): then the C runner is not carried.
    THE VERIFY SMOKE (the `verify-smoke cpu` row of an affected or main keys file; SMOKE: its unit, smoke_of) is
    considered in every tier whose keys hold it: run, it is its unit in the verify list (the C runner's
    MOJOLEARN_VERIFY_UNITS), carried like any passed row."""
    run = {"native": [], "adapter": [], "verify": []}
    carried, stale, missing, failed, for_verify = [], 0, 0, 0, 0
    for (kind, name), key in sorted(keys.items()):
        if kind == "native" and native is not None and name not in native:
            continue
        if kind == "adapter" and adapters is not None and name not in adapters:
            continue
        if kind == "verify" and not units:
            continue
        if (kind, name) == SMOKE and not smoke:
            continue   # no unit has a lane (its key is NO_KEY): nothing to run; `write` names the row
        row = rows.get((kind, name))
        # a FAILED row always runs again (module note THE ACCUMULATION): its key holds no tooling, so a fix to the
        # machinery that made it fail (an environment, a runner, a box) must be able to turn it green
        good = row is not None and row["verdict"] == "passed"
        usable = (good and key != NO_KEY and row["key"] == key
                  and (kind != "native" or (table / "logs" / "native" / f"{name}.txt").is_file()))
        if usable and not everything:
            carried.append(row)
            continue
        if row is None or key == NO_KEY:
            missing += 1
        elif row["key"] == key and row["verdict"] == "failed" and not everything:
            failed += 1
        else:
            stale += 1
        if (kind, name) == SMOKE:
            run["verify"].append(smoke)
        else:
            run[kind].append(name.split("/", 1)[1] if kind == "verify" else name)
    # a considered check with no line in KEYS is missing, never silently dropped
    for name in sorted(set(native or ()) - {n for k, n in keys if k == "native"}):
        run["native"].append(name)
        missing += 1
    if run["verify"] and "c" not in run["adapter"]:
        run["adapter"].append("c")
        carried = [r for r in carried if (r["kind"], r["name"]) != ("adapter", "c")]
        for_verify = 1
    run["adapter"].sort(key=lambda a: CT.ADAPTERS.index(a) if a in CT.ADAPTERS else len(CT.ADAPTERS))
    return run, carried, {"stale": stale, "missing": missing, "failed": failed, "for_verify": for_verify}


def reused_result(text: str, row: dict) -> str:
    """A carried check's result file: its stored result with a `reused: <sha> <date>` line after `check:`
    (tools/ops/native_checks_report.py parse_result reads it; rc and counts stay the stored run's)."""
    lines = [ln for ln in text.splitlines() if not ln.startswith("reused:")]
    at = 1 if lines and lines[0].startswith("check:") else 0
    return "\n".join(lines[:at] + [f"reused: {row['ran_sha']} {row['ran_date']}"] + lines[at:]) + "\n"


def estimate(run: dict, rows: dict, cores: int) -> int:
    """Seconds: the native checks' compiles (native_testsuite_groups.DEFAULT_CHECK_SECONDS a check, the planner's own
    default) and their last run times, both spread over the cores, plus the slowest adapter (they run side by side); a
    row never timed counts DEFAULT_SECONDS. The library build is not in it. (Lane w32-tools-audit: the compiles were
    left out, so a full re-key read "about 30 min" for a job that compiled for hours.)"""
    import native_testsuite_groups as ntg

    def secs(kind, name):
        row = rows.get((kind, name))
        try:
            return int(row["seconds"]) if row and row["seconds"] else DEFAULT_SECONDS[kind]
        except ValueError:
            return DEFAULT_SECONDS[kind]
    native = (sum(secs("native", n) for n in run["native"]) + ntg.DEFAULT_CHECK_SECONDS * len(run["native"])) \
        / max(1, cores)
    adapter = max([secs("adapter", a) for a in run["adapter"]] or [0])
    return int(native + adapter)


def cmd_plan(a) -> int:
    table, out = Path(a.table), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _, keys, notes = read_keys(Path(a.keys))
    _, rows = read_table(table)
    native = None
    if a.native:
        native = {ln.strip() for ln in Path(a.native).read_text().splitlines() if ln.strip()} \
            if Path(a.native).is_file() else set()
    adapters = None if a.adapters in ("", "all") else {x for x in a.adapters.split(",") if x}
    if a.adapters == "":
        adapters = set()
    run, carried, counts = plan(keys, rows, table, native, adapters, a.units == "all", a.all, smoke=smoke_of(notes))
    if a.results:
        results = Path(a.results)
        results.mkdir(parents=True, exist_ok=True)
        for row in carried:
            if row["kind"] == "native":
                text = (table / "logs" / "native" / f"{row['name']}.txt").read_text(errors="replace")
                (results / f"{row['name']}.txt").write_text(reused_result(text, row))
    (out / "run-native.txt").write_text("".join(n + "\n" for n in run["native"]))
    (out / "run-adapters.txt").write_text(",".join(run["adapter"]) + "\n")
    (out / "run-units.txt").write_text((",".join(run["verify"]) or "none") + "\n")
    (out / "run-forms.txt").write_text(",".join(x for x in run["adapter"] if x in CT.FORMS_ADAPTERS) + "\n")
    (out / "carried.txt").write_text("".join(f"CARRIED {r['kind']} {r['name']} {r['verdict']} at {r['ran_sha'][:10]}\n"
                                             for r in carried))
    n_run = sum(len(v) for v in run.values())
    cores = a.cores or os.cpu_count() or 1
    falls = fallbacks(notes)
    why = f"{counts['stale']} stale, {counts['missing']} missing, {counts['failed']} failed before" + (
        f", {counts['for_verify']} for the verify lanes" if counts["for_verify"] else "")
    secs = estimate(run, rows, cores)
    lines = [f"EVIDENCE PLAN: {n_run} rows really run ({why}), {len(carried)} carried; estimated wall time about "
             f"{max(1, round(secs / 60))} min on {cores} cores (the native compiles included, the library build not)",
             f"EVIDENCE run: {len(run['native'])} native checks, adapters {','.join(run['adapter']) or 'none'}, verify "
             f"units {','.join(run['verify']) or 'none'}"
             + (f" (the verify smoke, unit {smoke_of(notes)}; the per-unit verify is the release's)"
                if SMOKE in keys else ""),
             f"EVIDENCE tree-hash fallbacks: {len(falls)}" + (f" ({'; '.join(falls[:5])})" if falls else ""),
             # the machine-readable estimate the job sets its own wall-clock cap from (tools/ops/cpu_box_checks_job.sh
             # THE CAP FROM THE PLAN)
             f"EVIDENCE seconds {secs}"]
    (out / "plan.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


# ---- the update: only what really ran -------------------------------------------------------------------------------

def _copy_log(src: Path | None, table: Path, rel: str) -> str:
    """SRC into TABLE/REL (the table's own copy, kept until the row runs again); REL, or "" without a source."""
    if src is None or not src.is_file():
        return ""
    dst = table / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return rel


#: the line the table's copy of a native result carries: the sha256 of the check's own file when it ran (CASE COUNTS)
OWN_LINE = "own_sha256:"


def executed_cases(result: dict | None) -> int | None:
    """The cases a result really ran (its TestSuite summary's tests run less skipped), None when it printed none."""
    if not result or result.get("cases") is None:
        return None
    return result["cases"] - (result.get("skipped") or 0)


def bincache_sha(path: Path) -> str:
    """The sha256 of a file (bincache.sha256_file: one implementation), "" when it cannot be read."""
    import bincache
    try:
        return bincache.sha256_file(path)
    except OSError:
        return ""


def own_sha(text: str) -> str:
    return next((ln.split(":", 1)[1].strip() for ln in text.splitlines() if ln.startswith(OWN_LINE)), "")


def with_own(text: str, sha: str) -> str:
    """A result's text with its OWN_LINE (after `check:`), the old one dropped."""
    lines = [ln for ln in text.splitlines() if not ln.startswith(OWN_LINE)]
    at = 1 if lines and lines[0].startswith("check:") else 0
    return "\n".join(lines[:at] + ([f"{OWN_LINE} {sha}"] if sha else []) + lines[at:]) + "\n"


def ran_rows(keys: dict, run: Path, table: Path, sha: str, job: str, units: str, repo: Path | None = None,
             smoke: str = "") -> dict:
    """{(kind, name): row} of every row RUN really ran (the module note THE ACCUMULATION), their logs copied beside
    TABLE.
    CASE COUNTS (lane w46-plan, 2026-12-13): a native check that passed while really running FEWER cases (its summary's
    tests run less skipped) than its stored passed result, with its own file unchanged (the table's copy of each result
    carries OWN_LINE, the sha256 of the check's file under REPO), is FAILED: a check whose code did not move cannot
    lose cases on its own (a refusal turned skip, a device path that stopped running), and a passed row must not hide
    it. The stored result is then kept as the reference, so the row stays red until the count returns or the check's
    own file changes (a case removed on purpose: the new count is then taken, named in the row's detail)."""
    import native_checks_report as ncr
    date = time.strftime("%Y-%m-%d", time.gmtime())
    out = {}
    _, before = read_table(table)
    try:   # (a name in two directories is refused by the discovery: no own-file shas, every drop then only named)
        paths = {n: p for n, (p, _cols) in ncr.testsuite_paths(Path(repo)).items()} if repo is not None else {}
    except ValueError:
        paths = {}

    def row(kind, name, verdict, seconds, log, detail):
        out[(kind, name)] = dict(kind=kind, name=name, verdict=verdict, key=keys[(kind, name)], ran_sha=sha,
                                 ran_date=date, job=job, seconds=str(seconds or ""), log=log, detail=detail)
    native = run / "native"
    for r in (ncr.read_results(native) if native.is_dir() else []):
        name = r["task"]
        if r.get("reused") or keys.get(("native", name), NO_KEY) == NO_KEY:
            continue
        if ncr.disk_full(r):
            # the machine's full disk stopped it (native_checks_report.disk_full): no verdict of the check, no row; its
            # stored row (or none) stays as it was, so the next job runs it
            continue
        log = next((p for p in (native / "logs" / f"{name}.log", native / "logs" / f"build-ts-{name}.log")
                    if p.is_file()), None)
        # CASE COUNTS (docstring): this run's count against the stored passed result's, with the check's own file
        stored = table / "logs" / "native" / f"{name}.txt"
        old_text = stored.read_text(errors="replace") if stored.is_file() else ""
        old = ncr.parse_result(stored) if old_text else None
        own = bincache_sha(Path(repo) / paths[name]) if name in paths else ""
        now_n, old_n = executed_cases(r), executed_cases(old)
        dropped = (r["rc"] == 0 and old is not None and old["rc"] == 0 and now_n is not None and old_n is not None
                   and now_n < old_n)
        verdict, detail = ("passed" if r["rc"] == 0 else "failed"), r.get("first_error") or ""
        if dropped and own and own_sha(old_text) == own:
            prior = before.get(("native", name), {}).get("ran_sha", "")[:10] or "the stored run"
            verdict = "failed"
            detail = (f"CASES DROPPED: ran {now_n} cases, {old_n} at {prior}, its own file unchanged (the stored result "
                      "is kept as the reference)")
        else:
            if dropped:
                detail = f"ran {now_n} cases, {old_n} before: its own file changed, the new count is the reference"
            src = native / "results" / f"{name}.txt"
            # a failure keeps a stored PASSED result as the reference (a red run between two green ones must not
            # reset the count); otherwise this run's result is stored
            if src.is_file() and (r["rc"] == 0 or old is None or old["rc"] != 0):
                stored.parent.mkdir(parents=True, exist_ok=True)
                stored.write_text(with_own(src.read_text(errors="replace"), own))
        row("native", name, verdict, r.get("seconds"), _copy_log(log, table, f"logs/native/{name}.log"), detail)
    summary = run / "adapters" / "SUMMARY.md"
    c_ran = False
    for name, word, rest in _ADAPTER_LINE.findall(summary.read_text(errors="replace") if summary.is_file() else ""):
        if word == "skipped" or ("adapter", name) not in keys:
            continue
        c_ran = c_ran or name == "c"
        if word == "green" and not re.search(r"\bcases all\b", rest):
            continue   # a scoped replay (the affected tier) is not the suite; a failure is evidence at any scope
        secs = _SECONDS.search(rest)
        row("adapter", name, "passed" if word == "green" else "failed", secs.group(1) if secs else "",
            _copy_log(run / "adapters" / "logs" / f"{name}.log", table, f"logs/adapter/{name}.log"), rest.strip(" :"))
    c_log = run / "adapters" / "logs" / "c.log"
    c_text = c_log.read_text(errors="replace") if c_ran and c_log.is_file() else ""
    m, mu = _C_VERIFY.search(c_text), _C_VERIFY_UNITS.search(c_text)
    if m or mu:
        if m:
            lanes, matched, differ, owed, refused = (int(x) for x in m.groups())
            unstable = 0
        else:
            matched, differ, owed, refused, unstable = (int(x) for x in mu.groups()[1:])
            lanes = matched + differ + owed + refused + unstable
        known = sorted(n.split("/", 1)[1] for k, n in keys if k == "verify")
        ran = known if units == "all" else [u for u in units.split(",") if u in known]
        record_owed = bool(differ and _C_RECORD_OWED.search(c_text))   # the runner said so: a round, not strict
        c_path = _C_VERIFY_C_PATH.search(c_text)   # lane w101-verify-c-path: a C-path differ fails in every mode
        verdict = ("failed" if refused or unstable or lanes == 0 or (differ and not record_owed)
                   or (c_path and int(c_path.group(2))) else "owed" if owed or differ else "passed")
        log = _copy_log(c_log, table, f"logs/verify/cpu.{job}.log") if ran else ""
        for u in ran:
            row("verify", f"cpu/{u}", verdict, "", log,
                f"{lanes} lanes of units {units}: {matched} matched, {differ} differ, {owed} owed, {refused} refused")
        # THE VERIFY SMOKE (module note VERIFICATION IS RECORDED ONCE, AT THE RELEASE): its row when the C runner ran
        # exactly the smoke's unit. Owed and RECORD OWED lanes do not fail it; a refusal, an unstable lane, no lane, a
        # differ the runner did not call RECORD OWED, no tamper line, a failed check of the verify part or a lane whose
        # digest through the C functions differs from the core's (`_C_VERIFY_C_PATH`) do
        if SMOKE in keys and smoke and mu and mu.group(1) == smoke:
            tamper = _C_TAMPER.search(c_text)
            checks = len(_C_VERIFY_FAIL.findall(c_text))
            ok = not (refused or unstable or lanes == 0 or (differ and not record_owed) or tamper is None or checks
                      or (c_path and int(c_path.group(2))))
            row(*SMOKE, "passed" if ok else "failed", "",
                _copy_log(c_log, table, f"logs/verify/smoke.{job}.log"),
                f"unit {smoke}: {lanes} lanes: {matched} matched, {differ} differ"
                + (" (RECORD OWED)" if differ and record_owed else "")
                + f", {owed} owed, {refused} refused, {unstable} unstable; tamper "
                + (f"{tamper.group(1)} (untampered {tamper.group(2)})" if tamper else "not run")
                + (f"; {checks} failed checks of the verify part" if checks else "")
                + (f"; C path {c_path.group(1)} equal, {c_path.group(2)} differ, {c_path.group(3)} not replayable"
                   if c_path else ""))
    return out


def update(table: Path, keys: dict, run: Path, sha: str, job: str, units: str = "none",
           repo: Path | None = None, smoke: str = "") -> tuple[int, int]:
    """Merge the rows RUN really ran into TABLE (every other row kept as it is); the logs no row names any more are
    deleted. (rows updated, rows in the table). REPO: the checkout the run is of (ran_rows CASE COUNTS). SMOKE: the
    verify smoke's unit (smoke_of the keys file's notes; ran_rows)."""
    _, rows = read_table(table)
    new = ran_rows(keys, run, table, sha, job, units, repo, smoke)
    rows.update(new)
    write_table(table, rows, sha=sha, job=job)
    named = {r["log"] for r in rows.values() if r.get("log")} | {f"logs/native/{r['name']}.txt" for r in rows.values()
                                                                if r["kind"] == "native"}
    for path in (table / "logs").rglob("*") if (table / "logs").is_dir() else []:
        if path.is_file() and str(path.relative_to(table)) not in named:
            path.unlink()
    return len(new), len(rows)


def cmd_update(a) -> int:
    _, keys, notes = read_keys(Path(a.keys))
    if not keys:
        print(f"verdict_table update: no keys in {a.keys}: the table is not updated")
        return 1
    n, total = update(Path(a.table), keys, Path(a.run), a.sha, a.job, a.units, Path(a.repo).resolve(),
                      smoke_of(notes))
    print(f"verdict_table update: {n} rows really ran at {a.sha[:10]} ({a.job}); {total} rows in {a.table}")
    return 0


def cmd_last(a) -> int:
    _, rows = read_table(Path(a.table))
    names = [ln.strip() for ln in Path(a.names).read_text().splitlines() if ln.strip()] if Path(a.names).is_file() else []
    never = 0
    for n in names:
        row = rows.get(("native", n))
        if row:
            print(f"LAST {n}: last really ran at {row['ran_sha'][:10]} ({row['ran_date']}, {row['verdict']})")
        else:
            never += 1
            print(f"LAST {n}: no recorded run")
    print(f"verdict_table last: {len(names)} checks not run in this job; {never} with no recorded run")
    return 0


# ---- the repository copy ---------------------------------------------------------------------------------------------

def find_evidence(run: Path) -> Path | None:
    """The verdict-table/ directory of a fetched job (the one holding keys.tsv and table/), shallowest first."""
    hits = sorted((p.parent for p in Path(run).rglob("keys.tsv") if (p.parent / "table" / TABLE).is_file()),
                  key=lambda p: len(p.parts))
    return hits[0] if hits else None


def complete(keys: dict, rows: dict) -> tuple[dict, list[str]]:
    """({(kind, name): row} of every row KEYS has, each present, of the same key and passed, [one line per row that is
    not]). An owed verify unit is refused: only a release keys file holds verify units, and the release verifies every
    one (lane w99-verify-release-only removed the main tier's owed allowance with the main tier's unit rows)."""
    out, problems = {}, []
    for (kind, name), key in sorted(keys.items()):
        row = rows.get((kind, name))
        if key == NO_KEY:
            problems.append(f"{kind} {name}: no key at this commit (its inputs could not be read)")
        elif row is None:
            problems.append(f"{kind} {name}: missing (no recorded run)")
        elif row["key"] != key:
            problems.append(f"{kind} {name}: stale (its last run, at {row['ran_sha'][:10]}, was of other code)")
        elif row["verdict"] == "passed":
            out[(kind, name)] = row
        else:
            problems.append(f"{kind} {name}: {row['verdict']} at {row['ran_sha'][:10]} ({row['detail'][:120]})")
    return out, problems


def not_planned(repo: Path) -> dict[str, str]:
    """{check: its marked columns} of the checks no runner plans (native_checks_report.other_columns: marked `apple`
    only): shown under the table, never a row (never passed, never failed)."""
    import native_checks_report as ncr
    return ncr.other_columns(ncr.load_checks(Path(repo)), "cpu")


def readme(sha: str, tier: str, rows: dict, elsewhere: dict[str, str] | None = None) -> str:
    """docs/tests/latest/README.md, in the reader's voice. ELSEWHERE (not_planned): the checks no runner plans, listed
    as not run on any column so the table never hides them (lane w50-tools; the w48-finish Apple-column rows reached
    SUMMARY.md only)."""
    elsewhere = elsewhere or {}
    count = {k: sum(1 for r in rows.values() if r["kind"] == k) for k in ("native", "adapter", "verify")}
    shas = sorted({r["ran_sha"] for r in rows.values()})
    smoke = rows.get(SMOKE)
    if tier == "release":
        verify = [f"- {count['verify']} verify rows"]
    else:
        # VERIFICATION IS RECORDED ONCE, AT THE RELEASE (module note): said in words, the smoke named
        unit = re.match(r"unit (\S+):", smoke["detail"]) if smoke else None
        verify = [
            "- verification is recorded once, at the release: the release's table holds one verify row per library",
            "  unit, each passed against its recorded reference. Between releases this table holds the verify smoke",
            f"  (`verify-smoke cpu`): the verify lanes of one unit ({'`' + unit.group(1) + '`' if unit else 'the unit'}"
            ": the smallest unit with a recorded reference, or with a lane when none has one), the verify command's",
            "  refusals and",
            "  the tamper check (a lane with one input value moved must differ), so the verify command is shown to",
            "  work and to be able to fail" + (f" ({smoke['detail']})" if smoke else "")]
    return "\n".join([
        "# Test evidence", "",
        f"This directory shows that commit `{sha}` passes Mojolearn's tests. Every row of `verdicts.tsv` passed for",
        "the exact code of that commit; the table is written only when every row passes, and it replaces this directory",
        "whole (older tables are not kept here).", "",
        f"- {count['native']} native checks, {count['adapter']} language adapters replaying every conformance case"]
        + verify + [
        f"- written for: the {'release' if tier == 'release' else 'merge to main'} of `{sha}`",
        f"- the rows were proven at {len(shas)} commit{'s' if len(shas) != 1 else ''}", "",
        "## How to read a row", "",
        "`kind` and `name` say what ran: a native check, an adapter suite, the verify smoke (`verify-smoke cpu`), or",
        "at a release the verify lanes of one library unit (`cpu/<unit>`) and each device column. `verdict` is its",
        "result. `key` is a fingerprint of",
        "everything that decides the answer: the check's sources and data, the compiler and its flags, the library",
        "units it calls. A row's sha is the commit at which that exact code last ran. When a later commit leaves a",
        "row's inputs unchanged, its key is unchanged and the earlier run still holds, so it is not run again.",
        "`ran_date`, `job` and `seconds` say when, in which run and how long; `log` is its full log in `logs/`;",
        "`detail` is the first error, the cases replayed or the lane counts.", "",
        "## How to reproduce one check", "",
        "Check out the row's commit (`ran_sha`), then:", "",
        "- a native check: `tools/cpu_central.sh check <ran_sha> native --filter <name>`",
        "- an adapter: `AT_ADAPTERS=<name> AT_LIB_DIR=<built library> MOJOLEARN_RESULTS_DIR=out "
        "bash tools/ops/adapter_tests_job.sh`",
        "- a commit's whole table: `tools/cpu_central.sh check <sha> main`, then `tools/cpu_central.sh evidence <id>`",
        ""] + ([
        "## Not run on any column", "",
        f"{len(elsewhere)} checks are marked only for a column no runner plans yet; they are no row of the table "
        "(neither passed nor failed):", ""] + [f"- `{n}` (marked `{marks}`)" for n, marks in elsewhere.items()] + [""]
        if elsewhere else [])) + "\n"


def write_latest(repo: Path, run: Path, column_reports: dict | None = None) -> tuple[int, str]:
    """docs/tests/latest/ from a fetched job (module note THE REPOSITORY COPY): (0, what was written) or (1, why
    nothing was written)."""
    repo = Path(repo).resolve()
    ev = find_evidence(Path(run))
    if ev is None:
        return 1, f"REFUSED: {run} holds no verdict-table/ (keys.tsv and table/verdicts.tsv of a tier job)"
    head, keys, _ = read_keys(ev / "keys.tsv")
    sha, tier = head.get("sha", ""), head.get("tier", "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or not keys:
        return 1, f"REFUSED: {ev / 'keys.tsv'} names no full sha or no row"
    if tier not in ("main", "release"):
        return 1, (f"REFUSED: a {tier or '?'} job: the repository copy is written from a `main` or `release` job (it "
                   "checks every row; an affected job checks only what the change reaches)")
    _, rows = read_table(ev / "table")
    out, problems = complete(keys, rows)
    if problems:
        return 1, (f"REFUSED: {len(problems)} rows of {sha[:12]} are not green (nothing written): "
                   + "; ".join(problems[:30]) + (f"; and {len(problems) - 30} more" if len(problems) > 30 else ""))
    for row in out.values():
        src = ev / "table" / row["log"] if row["log"] else None
        if src is not None and src.is_file() and src.stat().st_size > MAX_BYTES:
            return 1, f"REFUSED: {row['log']} is {src.stat().st_size} bytes, over 20 MB: nothing written"
    dest = repo / LATEST
    shutil.rmtree(dest, ignore_errors=True)
    dropped = 0
    for row in out.values():
        for rel in [row["log"]] + ([f"logs/native/{row['name']}.txt"] if row["kind"] == "native" else []):
            src = ev / "table" / rel if rel else None
            if src is None or not src.is_file():
                continue
            text, n = clean_text(src.read_text(errors="replace"))
            dropped += n
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_text(text)
    write_table(dest, out, sha=sha, tier=tier)
    (dest / "README.md").write_text(readme(sha, tier, out, not_planned(repo)))
    rc, line = (0, "")
    if column_reports:
        rc, line = add_columns(repo, column_reports, sha)
    return rc, (f"{LATEST} rewritten for {sha[:12]} ({tier}): {len(out)} rows, all green, proven at "
                f"{len({r['ran_sha'] for r in out.values()})} commits; {dropped} credential lines dropped"
                + (f"; {line}" if line else ""))


def column_row(column: str, path: Path, sha: str) -> dict:
    """The `verify <column>` row of a device column's core verify evidence document (passed only with exit 0 and
    every cell MATCHED or NOT_ON_COLUMN)."""
    date = time.strftime("%Y-%m-%d", time.gmtime())
    base = dict(kind="verify", name=column, ran_sha=sha, ran_date=date, job="release", seconds="", log="")
    try:
        data = Path(path).read_bytes()
        doc = json.loads(data)
    except (OSError, ValueError) as e:
        return dict(base, verdict="failed", key=NO_KEY, detail=f"no evidence document ({e})")
    cells = doc.get("cells") or []
    bad = sorted({str(c.get("outcome")) for c in cells} - {"MATCHED", "NOT_ON_COLUMN"})
    ok = doc.get("exit") == 0 and bool(cells) and not bad
    return dict(base, verdict="passed" if ok else "failed", key=hashlib.sha256(data).hexdigest(),
                detail=f"{len(cells)} lanes, exit {doc.get('exit')}" + (f"; outcomes {', '.join(bad)}" if bad else ""))


def add_columns(repo: Path, reports: dict, sha: str) -> tuple[int, str]:
    """The release's admitted device columns join docs/tests/latest/verdicts.tsv of exactly SHA (its other rows and
    logs kept); README.md rewritten."""
    dest = Path(repo) / LATEST
    head, rows = read_table(dest)
    if head.get("sha") != sha:
        return 1, f"REFUSED: {dest / TABLE} is of {head.get('sha', 'nothing')[:12]}, not {sha[:12]}"
    for column, path in sorted(reports.items()):
        rows[("verify", column)] = column_row(column, Path(path), sha)
    write_table(dest, rows, sha=sha, tier="release")
    (dest / "README.md").write_text(readme(sha, "release", rows, not_planned(repo)))
    bad = [c for c in reports if rows[("verify", c)]["verdict"] != "passed"]
    return 0, f"device columns {','.join(sorted(reports))} joined ({len(bad)} not passed{': ' + ','.join(bad) if bad else ''})"


def cmd_write(a) -> int:
    rc, line = write_latest(Path(a.repo), Path(a.run))
    print(f"verdict_table write: {line}")
    return rc


def cmd_add_columns(a) -> int:
    rc, line = add_columns(Path(a.repo), dict(x.split("=", 1) for x in a.column_report), a.sha)
    print(f"verdict_table add-columns: {line}")
    return rc


# ---- THE RELEASE GATE ------------------------------------------------------------------------------------------------

def unit_names(repo: Path) -> list[str]:
    """The library units (tools/ops/capi_units.json), each with its `verify cpu/<unit>` row."""
    path = Path(repo) / "tools" / "ops" / "capi_units.json"
    try:
        return sorted(u["unit"] for u in json.loads(path.read_text())["units"])
    except (OSError, ValueError, KeyError, TypeError):
        return []


def release_gate(repo: Path, sha: str, columns=("cpu",)) -> tuple[bool, list[str]]:
    """(ok, what is missing or failed) of docs/tests/latest/verdicts.tsv for EXACTLY SHA. Its writer checked every
    row's key against SHA; the gate wants every native check of the CPU column at the checkout passed, all ten
    adapters passed with every case, every unit's `verify cpu/<unit>` passed (never owed) when `cpu` is named, and each
    other named column's `verify <column>` passed and admitted at SHA. No waiver."""
    import native_checks_report as ncr
    head, rows = read_table(Path(repo) / LATEST)
    redo = (f"tools/cpu_central.sh check {sha} release (or main), then tools/cpu_central.sh evidence <id> "
            "(tools/release_capi.py does both)")
    if not head:
        return False, [f"no evidence table ({LATEST}/{TABLE}): {redo}"]
    if head.get("format") != FORMAT:
        return False, [f"{LATEST}/{TABLE} is not an evidence table of {FORMAT} ({head.get('format')}): {redo}"]
    if head.get("sha") != sha:
        return False, [f"the evidence table is of {head.get('sha', '?')[:12]}, not {sha[:12]}: {redo}"]
    problems = []

    def need(kind, name, ok=None, why=""):
        row = rows.get((kind, name))
        if row is None:
            problems.append(f"{kind} {name}: no verdict in the evidence table")
        elif row["verdict"] != "passed":
            problems.append(f"{kind} {name}: {row['verdict']} ({row['detail'] or row['ran_sha'][:10]})")
        elif ok is not None and not ok(row):
            problems.append(f"{kind} {name}: {why} ({row['detail']})")
    for n in sorted(n for n, (_, cols) in ncr.testsuite_paths(Path(repo)).items() if cols[ncr.COLUMNS.index("cpu")]):
        need("native", n)
    # a marked check outside the discovered directories is in no table: it never ran (check_tiers.undiscovered)
    problems += [f"native {p}: a check file no tier plans (never run)" for p in CT.undiscovered(Path(repo))]
    for x in CT.ADAPTERS:
        need("adapter", x, lambda r: re.search(r"\bcases all\b", r["detail"]) is not None,
             "passed without every conformance case replayed")
    for c in columns:
        if c == "cpu":
            units = unit_names(repo)
            if not units:
                problems.append("verify cpu: no unit list (tools/ops/capi_units.json)")
            for u in units:
                need("verify", f"cpu/{u}")
            if ("verify", "cpu") in rows:
                need("verify", "cpu", lambda r: r["ran_sha"] == sha, "admitted at another commit")
        else:
            need("verify", c, lambda r: r["ran_sha"] == sha, "admitted at another commit")
    return not problems, problems


def cmd_gate(a) -> int:
    columns = tuple(c for c in a.columns.split(",") if c)
    ok, problems = release_gate(Path(a.repo).resolve(), a.sha, columns)
    for line in problems:
        print(f"GATE {line}")
    print(f"verdict_table gate: {a.sha[:12]} {'PASSED' if ok else 'REFUSED (%d)' % len(problems)}: native checks, the "
          f"ten adapters, verify {','.join(columns)}")
    return 0 if ok else 1


def cmd_keys(a) -> int:
    repo = Path(a.repo).resolve()
    names = [ln.strip() for ln in Path(a.names).read_text().splitlines() if ln.strip()] \
        if a.names and Path(a.names).is_file() else []
    adapters = CT.ADAPTERS if a.adapters == "all" else tuple(x for x in a.adapters.split(",") if x)
    facts = CT.unit_facts(repo, "host", "identical")
    units = {u: v["key"] for u, v in facts.items()}
    if a.unit_keys_out:
        Path(a.unit_keys_out).write_text(json.dumps(units, sort_keys=True, indent=1))
    # the library build keys (library_build_key) and the check tree the unit-front checks compile against, staged once
    # here (seconds: tools/ops/check_overlay.py stage_tree), so their verdicts hold their programs' sources (lane
    # w53-core-reach); the build keys' staging also gives the closures THE SEAM REACH reads (check_tiers.unit_reach)
    import capi_split
    import check_overlay
    import tempfile
    m = capi_split.load_map()
    closures = None
    try:
        build, closures = CT.library_facts(m, "host", "identical")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"verdict_table keys: WARNING: no library build keys ({exc}): the library key is the verify keys', and "
              "every unit reaches every unit")
        build = None
    reach = CT.unit_reach(m, units, closures, {u: v.get("reaches") or [] for u, v in facts.items()})
    if a.unit_reach_out:
        Path(a.unit_reach_out).write_text(json.dumps(reach, sort_keys=True, indent=1))
    with tempfile.TemporaryDirectory(prefix="verdict_check_tree_") as tmp:
        tree = check_overlay.stage_tree(Path(tmp) / "tree")
        rows = compute_keys(repo, a.sha, names, a.flags.split(), a.timeout, adapters, units, build=build,
                            check_tree=tree, reach=reach, tier=a.tier)
    write_keys(Path(a.out), a.sha, a.tier, rows)
    falls = [r for r in rows if r[3].startswith("tree-hash fallback")]
    smoke = next((r[3] for r in rows if (r[0], r[1]) == SMOKE), "")
    print(f"verdict_table keys at {a.sha[:10]}: {len(rows)} rows ({sum(r[0] == 'native' for r in rows)} native, "
          f"{sum(r[2] == NO_KEY for r in rows)} without a key), {len(units)} units "
          f"({sum(bool(v) for v in reach.values())} reaching others, "
          f"{sum(len(v) for v in reach.values())} reach edges"
          f"{'' if closures is not None else ', by no closure: every unit reaches every unit'}); "
          f"tree-hash fallbacks: {len(falls)}; verify: "
          + (f"the per-unit rows of {len(units)} units (the release)" if a.tier == "release"
             else f"the verify smoke ({smoke or 'no key'})"))
    for r in falls:
        print(f"  FALLBACK {r[0]} {r[1]}: {r[3]}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", default=".")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("keys")
    s.add_argument("--sha", required=True)
    s.add_argument("--tier", default="affected", choices=("affected", "main", "release"))
    s.add_argument("--names", default="", help="the native checks, one a line")
    s.add_argument("--adapters", default="all")
    s.add_argument("--flags", default="")
    s.add_argument("--timeout", default="900")
    s.add_argument("--unit-keys-out", default="", help="write the unit keys here (check_tiers.py lib --unit-keys)")
    s.add_argument("--unit-reach-out", default="",
                   help="write the seam reach here (check_tiers.py lib --unit-reach)")
    s.add_argument("--out", required=True)
    s = sub.add_parser("plan")
    s.add_argument("--keys", required=True)
    s.add_argument("--table", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--native", default="", help="the native checks this tier considers, one a line")
    s.add_argument("--adapters", default="all", help="the adapters this tier considers (comma list; all)")
    s.add_argument("--units", default="", help="all: the verify units are considered (main, release)")
    s.add_argument("--results", default="", help="write the carried native checks' results here")
    s.add_argument("--cores", type=int, default=0)
    s.add_argument("--all", action="store_true", help="carry nothing (check <sha> release --all)")
    s = sub.add_parser("update")
    s.add_argument("--table", required=True)
    s.add_argument("--keys", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--sha", required=True)
    s.add_argument("--job", required=True)
    s.add_argument("--units", default="none", help="the verify units the C runner ran (all | none | a comma list)")
    s = sub.add_parser("last")
    s.add_argument("--table", required=True)
    s.add_argument("--names", required=True)
    s = sub.add_parser("write")
    s.add_argument("--run", required=True)
    s = sub.add_parser("add-columns")
    s.add_argument("--sha", required=True)
    s.add_argument("--column-report", action="append", default=[], metavar="COLUMN=FILE")
    s = sub.add_parser("gate")
    s.add_argument("--sha", required=True)
    s.add_argument("--columns", default="cpu")
    a = p.parse_args(argv)
    return {"keys": cmd_keys, "plan": cmd_plan, "update": cmd_update, "last": cmd_last, "write": cmd_write,
            "add-columns": cmd_add_columns, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())

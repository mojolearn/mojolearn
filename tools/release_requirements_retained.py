#!/usr/bin/env python3
"""Evidence that already exists, admitted into the release requirements ledger.

Owner order (Andrew, 2026-10-31): work verified once is reused automatically
and publishing never needs a waiver for verified work. This module admits
retained producers that never wrote the ledger. (The ``identity-table-admission``
producer, the old identity table's column records read through the deleted
tools/release_identity_evidence.py, went with the old Python verify; at
838ad63a2e. The core verify's columns are admitted by
tools/ops/core_verify_admit.py.)

* :func:`admit_existing_evidence` runs the admissions automatically for a
  release: it prepares each retained report once (``prepare``), keeps it under
  the release directory, and appends its attempts to the ledger. In read-only
  mode (``release.py --status``) the attempts are evaluated in memory and the
  ledger is not written.

No product code is imported or executed and nothing is compiled.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import subprocess
import tempfile

import release_evidence as evidence
from release_ledger_admission import digest

TOOL = "tools/release_requirements_retained.py"


#: No adapter of its own any more: the identity-table-admission adapter (the old verify table's column records,
#: read through tools/release_identity_evidence.py and bindings/mojolearn/_verify_reference.py) is deleted with
#: the old Python verify (at 838ad63a2e). The core verify's columns are admitted by tools/ops/core_verify_admit.py.
ADAPTERS = {}


# ------------------------------------------------------------ automatic admission
def _prepare_once(name, root, document, producer, key, out_root, search, log_dir, say, reports, notes, label):
    from release_ledger_admission import prepare
    # The reconstruction depends on the ledger's qualification configuration
    # and version, so they key the report too: a corrected configuration
    # (e.g. a derived optional-file contract) prepares a new one.
    configuration = document.get("configuration", {})
    context = dict(version=document.get("version"),
                   configuration={k: configuration.get(k) for k in ("release_modes", "build_flags", "dependency_context")})
    from release_ledger_admission import adapter_code_digest
    folder = f"{name}-{digest([producer, key, context, adapter_code_digest(name)])[:16]}"
    kept = [d / folder for d in search + [out_root] if (d / folder / "reconciliation.json").is_file()]
    if kept:
        reports.append(kept[0] / "report.json")
        return
    out = out_root / folder
    if out.exists():
        # An earlier attempt admitted nothing; keep its review and try again.
        out.rename(out.with_name(folder + ".refused-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")))
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        review = prepare(name, root, None, out, producer, log_dir, document=document)
        say(f"  ledger evidence: {label}: {len(review['admitted'])} unit(s) admissible, "
            f"{len(review['refused'])} refused (review {out / 'review.json'})")
        reports.append(out / "report.json")
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        notes.append(f"{label}: {error}")


def retained_reports(root, document, revision, out_root, *, prepared=None, producers=(), log_dir=None,
                     say=print):
    """Prepare (once) every retained-producer report this source's evidence supports.

    ``document`` is the ledger document (with the current manifest applied).
    Returns (report paths, notes). A report directory is keyed by its producer
    inputs; an existing complete one (under ``prepared`` or ``out_root``) is
    reused, never rewritten.
    """
    root, out_root = Path(root).resolve(), Path(out_root)
    search = [Path(prepared)] if prepared is not None else []
    reports, notes = [], []
    # The retained producers the release names (adapter, {key: path}); each
    # existing artifact's bytes key its report, so a changed artifact is re-read.
    # (The old identity table admissions under bench/results/reference_admissions are no longer admitted: their
    # adapter went with the old Python verify, at 838ad63a2e.)
    for name, producer in producers:
        paths = {k: Path(v) for k, v in producer.items()}
        if not all(p.exists() for p in paths.values()):
            continue
        key = {k: evidence.sha256(p) for k, p in paths.items() if p.is_file()}
        _prepare_once(name, root, document, {k: str(p) for k, p in paths.items()}, key, out_root, search,
                      log_dir, say, reports, notes, name)
    return reports, notes


def retained_attempts(report_paths, notes=None):
    """The attempts of every prepared report that still re-derives from its producer artifacts. A report that
    no longer does (prepared by other adapter code, or evidence changed) contributes nothing and is noted;
    the current code prepares its own report under its own key."""
    from release_ledger_admission import attempts_from
    attempts = []
    for path in report_paths:
        try:
            _, found = attempts_from(path)
        except (ValueError, OSError, KeyError) as error:
            if notes is not None:
                notes.append(f"{Path(path).parent.name}: not reused: {error}")
            continue
        attempts += found
    return attempts


def with_attempts(document, attempts):
    """A copy of the ledger document with retained attempts it lacks appended (requirements present only).

    Shallow: historical records are immutable (release_requirements_storage) and only appended to, so
    the copy shares them; an unchanged record is then written back by reference, never re-serialized."""
    doc = dict(document)
    doc["attempts"] = list(document.get("attempts", []))
    known = {a["id"] for a in doc.get("attempts", [])}
    for attempt in attempts:
        if attempt["requirement"] in doc.get("requirements", {}) and attempt["id"] not in known:
            doc.setdefault("attempts", []).append(attempt)
            known.add(attempt["id"])
    return doc


def admit_existing_evidence(root, ledger, revision, out_root, *, producers=(), log_dir=None, say=print):
    """Admit the evidence that already exists into a synchronized ledger; returns (attempts, notes).

    The reports are kept under ``out_root`` and their attempts appended to the
    ledger (each once; admission ids are content addresses).
    """
    if not Path(ledger.path).exists():
        return [], ["no ledger yet"]
    reports, notes = retained_reports(root, ledger.read(), revision, out_root, producers=producers,
                                      log_dir=log_dir, say=say)
    attempts = retained_attempts(reports, notes)
    if attempts:
        with ledger.edit() as doc:
            doc["attempts"] = with_attempts(doc, attempts)["attempts"]
    return attempts, notes


def scratch_root():
    return tempfile.TemporaryDirectory(prefix="mojolearn-ledger-evidence-")

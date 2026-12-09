"""Typed producer receipts for the release requirements ledger.

A log's existence and a caller-supplied 1/1 count never establish execution.
Receipts bind the actual producer, required coverage and begun input closure.
Historical evidence needs explicit provenance admission; this module never
attaches a current fingerprint to an older report merely because it says PASS.
"""
import hashlib
import json
from pathlib import Path
from collections import Counter
import release_evidence

SCHEMA = "mojolearn.release-requirement-receipt.v1"
PROVENANCE_SCHEMA = "mojolearn.release-producer-inputs.v1"
# "multi" (the multi-gpu-<vendor> rows) left with multi-GPU verification (owner, 2026-10-31).
# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by b5f27e18a6; code recoverable at b5f27e18a6^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch
KINDS = {"source", "compile", "runtime", "identity", "adapters", "performance", "candidate", "published"}
# The candidate gate's producers (the old release gate's box runner, its component and incremental reuse, their
# profiles) are deleted with that gate (lane verify-in-core round 3, sub-lane T3, 2026-12-08): the release runs the core
# verify's columns, admitted by tools/ops/core_verify_admit.py outside this ledger. A candidate receipt is left
# unqualified here ("unsupported actual producer").
SOURCE_COVERAGE = ("zero prohibited source paths",)
SOURCE_SCOPE = "all public and returned endpoints; static connections only, no product imports or execution"


def sha256(path):
    return release_evidence.sha256(path)


def _count(value):
    return type(value) is int and value >= 0


def _producer_stamp(requirement_id, wanted, report_path, provenance):
    """Retained controller inputs, bound to the original report bytes."""
    path = Path(report_path).resolve().parent / "producer-inputs.json"
    try:
        actual = json.loads(release_evidence.read_text(path))
    except (OSError, ValueError) as error:
        raise ValueError("producer input provenance evidence is unavailable") from error
    if actual != provenance or not isinstance(actual, dict) or actual.get("schema") != PROVENANCE_SCHEMA:
        raise ValueError("retained producer input provenance differs")
    expected = dict(requirement_id=requirement_id, kind=wanted.get("kind"),
                    source_revision=wanted.get("source_revision"), input_fingerprint=wanted.get("fingerprint"),
                    report_sha256=sha256(report_path))
    if any(not value or actual.get(key) != value for key, value in expected.items()):
        raise ValueError("retained producer inputs do not identify the begun source/input closure/report")
    if not isinstance(actual.get("run_id"), str) or not actual["run_id"]:
        raise ValueError("producer input provenance has no actual run identity")
    inputs = wanted.get("inputs")
    if (not isinstance(inputs, dict) or hashlib.sha256(json.dumps(inputs, sort_keys=True,
            separators=(",", ":")).encode()).hexdigest() != wanted.get("fingerprint")):
        raise ValueError("producer admission requires the begun input closure, matching its fingerprint")
    return path, sha256(path)


def _source_payload(requirement_id, wanted, report_path, provenance):
    """Parse the full endpoint gate, never its historical selected-method TSV."""
    report_path = Path(report_path).resolve()
    report = json.loads(release_evidence.read_text(report_path))
    if (requirement_id != "runtime-source" or wanted.get("kind") != "source"
            or wanted.get("coverage") != list(SOURCE_COVERAGE)):
        raise ValueError("full endpoint source gate has another requirement/coverage contract")
    if not isinstance(report, dict) or report.get("schema") != 2 or report.get("scope") != SOURCE_SCOPE:
        raise ValueError("source producer requires the full endpoint gate schema2")
    rows, summary, gate = report.get("endpoints"), report.get("summary"), report.get("gate")
    if not isinstance(rows, list) or not rows or not isinstance(summary, dict) or not isinstance(gate, dict):
        raise ValueError("full endpoint gate lacks endpoint/summary/gate records")
    if (gate.get("status") != "source-classification-passed" or gate.get("prohibited_or_unresolved") != 0
            or gate.get("problems") != [] or gate.get("runtime_proof_required") is not True):
        raise ValueError("full endpoint source classification did not pass; runtime proof remains separate")
    allowed = {"native_boundary", "allowed_tag_metadata", "refusal_only"}
    names = []
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("endpoint"), str) or not row["endpoint"]
                or not isinstance(row.get("kind"), str) or row.get("runtime_status") not in allowed):
            raise ValueError("full endpoint gate has prohibited/unresolved/malformed endpoint rows")
        if row["runtime_status"] == "allowed_tag_metadata" and row.get("method") != "__sklearn_tags__":
            raise ValueError("source metadata exception is only sklearn tag metadata")
        if not isinstance(row.get("static_verdict"), str) or not isinstance(row.get("native_entries"), list):
            raise ValueError("full endpoint gate lacks source classification/connection metadata")
        names.append(row["endpoint"])
    if (len(names) != len(set(names)) or summary.get("endpoints") != len(rows)
            or summary.get("by_kind") != dict(Counter(row["kind"] for row in rows))
            or summary.get("by_status") != dict(Counter(row["runtime_status"] for row in rows))):
        raise ValueError("full endpoint source coverage differs from its actual rows")
    proof_path, proof_hash = _producer_stamp(requirement_id, wanted, report_path, provenance)
    report_ref = dict(path=str(report_path), sha256=sha256(report_path))
    proof_ref = dict(path=str(proof_path), sha256=proof_hash)
    return dict(schema=SCHEMA, requirement_id=requirement_id, kind="source",
                source_revision=provenance["source_revision"], input_fingerprint=provenance["input_fingerprint"],
                producer=dict(tool="tools/public_runtime_inventory.py", report_type="source"),
                producer_provenance=dict(provenance), producer_report=report_ref, producer_provenance_report=proof_ref,
                status="passed", exit_code=0, evidence=[report_ref, proof_ref],
                coverage=[dict(id=SOURCE_COVERAGE[0], status="passed", exit_code=0,
                               expected=len(rows), completed=len(rows), failed=0, skipped=0)])


def validate_producer_receipt(requirement_id, wanted, receipt):
    """Re-read recognized producer records and derive the result independently.

    Unsupported producers stay unqualified until their real report adapter is
    implemented. No arbitrary tool name, report-type label or caller count can
    substitute for an actual parsed producer record.
    """
    producer = receipt.get("producer", {})
    pair = (wanted.get("kind"), producer.get("tool") if isinstance(producer, dict) else None)
    supported = {("source", "tools/public_runtime_inventory.py"),
                 ("compile", "tools/linux_surface_qualification.sh"),
                 ("runtime", "tools/release_public_runtime_evidence.py")}
    # The identity producer (tools/record_identity_column.sh, read through tools/release_identity_evidence.py) was
    # the old Python verify's recorder (deleted; at 838ad63a2e); the core verify's columns are admitted by
    # tools/ops/core_verify_admit.py, outside this ledger's producer adapters.
    import release_ledger_admission as admission
    retained = pair in admission.tools()
    if pair not in supported and not retained:
        return ["unsupported actual producer for this requirement; complete-provenance requires a producer report adapter"]
    try:
        report_ref = receipt["producer_report"]
        proof_ref = receipt["producer_provenance_report"]
        for ref in (report_ref, proof_ref):
            if not isinstance(ref, dict) or ref not in receipt["evidence"] or sha256(ref["path"]) != ref["sha256"]:
                raise ValueError("producer report/provenance evidence digest differs or was not retained")
        report_path = Path(report_ref["path"]).resolve()
        proof_name = ("reconciliation.json" if pair[0] == "runtime" or retained else "producer-inputs.json")
        if Path(proof_ref["path"]).resolve() != report_path.parent / proof_name:
            raise ValueError("producer provenance evidence does not belong to this retained report")
        provenance = receipt["producer_provenance"]
        if retained:
            actual = admission.producer_payload(requirement_id, wanted, report_path, provenance)
        elif pair[0] == "compile":
            from release_compile_evidence import producer_payload
            actual = producer_payload(requirement_id, wanted, report_path, provenance)
        elif pair[0] == "runtime":
            from release_public_runtime_evidence import producer_payload
            actual = producer_payload(requirement_id, wanted, report_path, provenance)
        else:
            actual = _source_payload(requirement_id, wanted, report_path, provenance)
        fields = ("requirement_id", "kind", "source_revision", "input_fingerprint", "producer", "producer_provenance",
                  "producer_report", "producer_provenance_report", "status", "exit_code", "coverage",
                  "measured_pairs", "autograd_artifacts", "evidence", "runtime_qualification", "execution_count",
                  "identity_detail")
        if any(receipt.get(key) != actual.get(key) for key in fields):
            raise ValueError("receipt outcome/coverage differs from the retained actual producer report")
        return []
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return ["actual producer evidence requires provenance reconciliation: " + str(error)]


def validate_receipt(requirement_id, wanted, receipt, *, require_pass=True):
    """Return integrity/coverage errors against the original execution manifest.

    Validate an old attempt against its retained execution manifest, not a later
    commit label. The ledger can then reuse its unchanged input fingerprint.
    Failed attempts may be retained with require_pass=False; they never acquire
    passed status through this function.
    """
    errors = []
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA:
        return ["not a structured release requirement producer receipt"]
    kind = wanted.get("kind")
    if kind not in KINDS:
        errors.append("requirement kind is missing or unsupported")
    for key, value in (("requirement_id", requirement_id), ("kind", kind),
                       ("source_revision", wanted.get("source_revision")),
                       ("input_fingerprint", wanted.get("fingerprint"))):
        if not isinstance(value, str) or not value or receipt.get(key) != value:
            errors.append("producer " + key + " differs from the begun requirement")
    producer = receipt.get("producer")
    report_type = "source" if kind == "source" else "build" if kind == "compile" else "execution"
    if (not isinstance(producer, dict) or not isinstance(producer.get("tool"), str)
            or not producer["tool"] or producer.get("report_type") != report_type):
        errors.append("requirement needs a " + report_type + " producer; source-only reports do not prove execution")
    required = wanted.get("coverage")
    if (not isinstance(required, list) or not required
            or any(not isinstance(item, str) or not item for item in required)
            or len(set(required)) != len(required)):
        errors.append("requirement needs distinct required coverage IDs")
        required = []
    complete_pass = require_pass or receipt.get("status") == "passed"
    rows = receipt.get("coverage")
    if not isinstance(rows, list):
        errors.append("receipt needs per-ID coverage results")
        rows = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            errors.append("invalid coverage row")
            continue
        name = row["id"]
        if name in seen:
            errors.append("duplicate coverage ID: " + name)
        seen.add(name)
        if name not in required:
            errors.append("undeclared coverage ID: " + name)
        values = [row.get(k) for k in ("expected", "completed", "failed", "skipped")]
        if not all(_count(value) for value in values):
            errors.append(name + ": coverage counts must be nonnegative integers")
            continue
        expected, completed, failed, skipped = values
        if completed > expected or failed + skipped > expected:
            errors.append(name + ": inconsistent coverage counts")
        if row.get("status") not in ("passed", "failed") or type(row.get("exit_code")) is not int:
            errors.append(name + ": invalid status or exit code")
        if complete_pass and (row.get("status") != "passed" or row.get("exit_code") != 0
                             or expected < 1 or completed != expected or failed or skipped):
            errors.append(name + ": required execution/coverage did not completely pass")
    errors += ["missing required coverage ID: " + name for name in required if name not in seen]
    if receipt.get("status") not in ("passed", "failed") or type(receipt.get("exit_code")) is not int:
        errors.append("receipt needs its producer status and integer exit code")
    if require_pass and (receipt.get("status") != "passed" or receipt.get("exit_code") != 0):
        errors.append("producer did not pass with exit zero")
    evidence = receipt.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        errors.append("receipt has no retained producer evidence")
    else:
        for item in evidence:
            try:
                if not isinstance(item, dict) or sha256(item["path"]) != item["sha256"]:
                    errors.append("producer evidence digest differs")
            except (OSError, KeyError, TypeError, ValueError):
                errors.append("producer evidence is unavailable")
    errors += validate_producer_receipt(requirement_id, wanted, receipt)
    return errors


def coverage_summary(receipt):
    """Counts from validated coverage rows, never a fixed stage count."""
    return {key: sum(row[key] for row in receipt["coverage"])
            for key in ("expected", "completed", "failed", "skipped")}


def source_gate_receipt(requirement_id, wanted, report_path, provenance):
    """Admit full endpoint source evidence, without making a runtime claim."""
    receipt = _source_payload(requirement_id, wanted, report_path, provenance)
    errors = validate_receipt(requirement_id, wanted, receipt)
    if errors:
        raise ValueError("; ".join(errors))
    return receipt

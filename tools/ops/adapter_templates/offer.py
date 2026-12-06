# SPDX-License-Identifier: Apache-2.0
"""WHAT AN ADAPTER OFFERS IN THIS PASS (spec docs/plans/SCHEMA_READER_SPEC.md 3.2 step 5; lane SCHEMA-GEN).

Shared by every template so the languages offer the same set: an estimator the C path does not serve (estimator
`c_pending`, or a family with no core route) is not offered; a method is not offered when it is `c_pending`
(C24 / C27), takes a scalar argument (steps / h / start / end: C23, Q4 open), takes no X (a y-only forecaster fit),
or takes an input the runtimes have no form for yet (classes, exog, lengths, a rank-3 X). Each generated file lists
what it leaves out, with the reason, in its header. No estimator, parameter or method name is written here: the
rules read the manifest only.
"""

# inputs a runtime passes: X (rank 2), y, sample_weight
RUNTIME_INPUTS = {"X", "y", "sample_weight"}


def method_reason(m):
    """Why the method is not offered in this pass, or None (offered)."""
    if m.get("c_pending"):
        return "C path: %s" % m["c_pending"]
    outputs = m.get("outputs", [])
    if len(outputs) > 1 or any(o["kind"] == "data" for o in outputs):
        # pass 3 (docs/plans/C_LIBRARY_PASS3_SPEC.md 2.6): several outputs and data-sized ones are read through
        # mojolearn_member_call_named and RESULT handles (ABI 9, lane W1); the runtimes gain them with it
        return "gives %s: the runtime reads several or data-sized outputs with ABI 9 (spec 2.6)" % ", ".join(
            o["name"] for o in outputs)
    names = [i["name"] for i in m["inputs"]]
    if any(i.get("scalar") for i in m["inputs"]):
        return "takes a scalar argument (%s): its C encoding is open (spec C23, Q4)" % ", ".join(
            i["name"] for i in m["inputs"] if i.get("scalar"))
    if "X" not in names:
        return "takes no X (a y-only call): not offered in this pass (spec 3.2)"
    other = [n for n in names if n not in RUNTIME_INPUTS]
    if other:
        return "takes %s: the runtime has no form for it in this pass" % ", ".join(other)
    x = next(i for i in m["inputs"] if i["name"] == "X")
    if x["shape"] and x["shape"].count(",") != 1:
        return "takes X of shape %s: the runtime passes a matrix only in this pass" % x["shape"]
    return None


def estimator_reason(e):
    """Why the estimator is not offered in this pass, or None (offered)."""
    if e.get("c_pending"):
        return "C path: %s" % e["c_pending"]
    if e.get("alias_of"):
        # spec C9 / Q3 (SCHEMA-GEN by reading: the Host* classes are published in the private module
        # mojolearn._classical_host, bindings/mojolearn/_host_common.py:335): a private Python twin is no public
        # name of another language either; the C library serves it by name (lane AUDIT-GEN)
        return "an alias of %s (a private Python twin, spec C9 / Q3): reached by name through the C library only" % (
            e["alias_of"])
    if not e.get("routed", True):
        return "its family has no core route yet"
    if e.get("role") in ("spec", "splitter"):
        # pass 3 (docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1): a SPEC value has no fit; it is made by name and passed to
        # another estimator's ESTIMATOR parameter, so its constructor is offered
        return None
    fit = next((m for m in e["methods"] if m["name"] == "fit"), None)
    if fit is None:
        return "no fit method"
    reason = method_reason(fit)
    if reason:
        return "fit %s" % reason
    return None


def offered(manifest):
    """(offered estimators, [(estimator, None or method, reason)] left out), in manifest order; an offered
    estimator's dict carries `offered_methods` (the methods offered, in order)."""
    out, left = [], []
    for e in manifest["estimators"]:
        reason = estimator_reason(e)
        if reason:
            left.append((e["name"], None, reason))
            continue
        methods = []
        for m in e["methods"]:
            why = method_reason(m)
            if why:
                left.append((e["name"], m["name"], why))
            else:
                methods.append(m)
        out.append(dict(e, offered_methods=methods))
    return out, left


def header_lines(left, prefix):
    """The generated file's header list of what is not offered, one line each, behind `prefix` (the comment mark)."""
    if not left:
        return []
    lines = ["%s NOT OFFERED IN THIS PASS (tools/ops/adapter_templates/offer.py; the manifest lists them):" % prefix]
    for est, method, reason in left:
        lines.append("%s   %s%s: %s" % (prefix, est, "." + method if method else "", reason.replace("\n", " ")))
    return lines

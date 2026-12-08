# SPDX-License-Identifier: Apache-2.0
# release-only fault driver (no native-check marker: a round never runs it; it compares lanes with their references)
"""The fault arms' driver of the core verify lanes (lane coverage, 2026-12-08): each test runs named core verify lanes
(core/core_verify.mojo `verify_outcomes`, the lane's one call on this library's column) and requires MATCHED, the
lane's digest equal to its recorded reference (core/verify_references.json). A fault arm of
tools/identity_lanes/native_faults.checks (block "coverage-c") changes one arithmetic or order step of a body a lane
runs; its lane then reads DIFFERS and the test fails, which is how the arm is proven caught by the verify lane itself.

RELEASE ONLY (AGENTS.md part 1, "RELEASE-ONLY WORK"): comparing lanes with their references happens once, at the
release, on the CPU column the references were recorded from. This file therefore carries no `# native-check:` marker
(tools/ops/native_testsuite.sh never builds it in a round); tools/algos_lane_check.py --native-faults builds and runs it
for its rows. Light: each lane is one call on its conformance fixture (a few values). Serial by nature: a handful of
one-call lanes, each a few microseconds; the lane order is the tests' order.
"""
from std.testing import TestSuite
from core.core_verify import verify_lane_find, verify_outcomes
from core.verify_types import VERIFY_OUTCOME_MATCHED
from checks.native_tests.testsuite_cases import require as _require


def _matched(name: String) raises:
    """Lane `name` runs once (no tamper) and matches its recorded reference."""
    var outcomes = verify_outcomes(verify_lane_find(name), 0)
    _require(len(outcomes) >= 1, name + ": the lane gave no outcome")
    ref o = outcomes[0]
    _require(o.outcome == VERIFY_OUTCOME_MATCHED, name + ": outcome " + String(o.outcome) + " (0 MATCHED), digest "
             + o.digest + ", expected " + o.expected + " " + o.text)


def test_metrics_curves() raises:
    _matched(String("metrics.roc_curve"))
    _matched(String("metrics.det_curve"))


def test_metrics_label_scores() raises:
    _matched(String("metrics.accuracy_score"))
    _matched(String("metrics.multilabel_confusion_matrix"))


def test_metrics_cluster_pairs() raises:
    _matched(String("metrics.rand_score"))
    _matched(String("metrics.adjusted_rand_score"))
    _matched(String("metrics.mutual_info_score"))
    _matched(String("metrics.homogeneity_score"))
    _matched(String("metrics.completeness_score"))
    _matched(String("metrics.v_measure_score"))
    _matched(String("metrics.fowlkes_mallows_score"))
    _matched(String("metrics.entropy"))


def test_metrics_cluster_geometry() raises:
    _matched(String("metrics.silhouette_samples"))
    _matched(String("metrics.silhouette_score"))
    _matched(String("metrics.calinski_harabasz_score"))
    _matched(String("metrics.davies_bouldin_score"))


def test_model_selection_scorer_names() raises:
    _matched(String("model_selection.get_scorer_names"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

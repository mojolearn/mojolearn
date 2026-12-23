# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The None-seed decision (lane seeds, core/seed_none.mojo; checks by lane coverage, 2026-12-08). Not a verify lane:
an entropy seed has no reference to record.

  - An unseeded shuffled KFold draws its seed once per split call (core/split_member.mojo `_entropy_seed(
    SEED_NONE_SPLITTER)`, :1027): two calls differ with overwhelming probability (two equal 64-bit draws: 2^-64).
  - The fixed groups (SEARCH, MODEL, SOLVER, SAMPLER) answer SEED_NONE_FIXED_SEED on every call.

Fault arms core/sabotage/c_seed_none_model_entropy.patch (MODEL read from OS entropy) and
core/sabotage/w710_seed_none_sampler_entropy.patch (SAMPLER) fail test_fixed_groups here; the verify lanes
seed.mlp_unseeded / seed.mlp_unseeded_again and the seed.*_unseeded_again lanes of the samplers
(core/schema/verify_lanes.json) catch them too.
Light: four calls, eight bytes of entropy each; nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.seed_none import (
    seed_of_none, SEED_NONE_SPLITTER, SEED_NONE_SEARCH, SEED_NONE_MODEL, SEED_NONE_SOLVER, SEED_NONE_SAMPLER,
    SEED_NONE_FIXED_SEED,
)


def test_unseeded_shuffled_kfold_differs() raises:
    # core/split_member.mojo `_entropy_seed(group)` is `seed_of_none(group, String(""))` (:272-275): the same body
    var first = seed_of_none(SEED_NONE_SPLITTER, String(""))
    var second = seed_of_none(SEED_NONE_SPLITTER, String(""))
    require(first != second, "an unseeded shuffled KFold's two split calls drew the same 64-bit seed")


def test_fixed_groups() raises:
    var groups: List[Int] = [SEED_NONE_SEARCH, SEED_NONE_MODEL, SEED_NONE_SOLVER, SEED_NONE_SAMPLER]
    for i in range(len(groups)):  # small-loop(the four fixed groups)
        require(seed_of_none(groups[i], String("")) == SEED_NONE_FIXED_SEED, "group " + String(groups[i])
                + "'s None seed is the fixed seed")
        require(seed_of_none(groups[i], String("")) == SEED_NONE_FIXED_SEED, "group " + String(groups[i])
                + "'s None seed is the fixed seed on a second call")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

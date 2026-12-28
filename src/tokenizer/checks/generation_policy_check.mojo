# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from std.testing import assert_equal
from transformer.generation_policy_impl import generation_pick


def run_checks() raises:
    # Independent integer-only SplitMix64 oracle, retained as literal ids;
    # equal logits make the categorical masses exactly 1/4.
    var uniform: List[Float32] = [0, 0, 0, 0]
    var expected: List[Int] = [3, 1, 0, 3, 0, 1, 0, 3]
    for i in range(len(expected)):
        assert_equal(generation_pick(uniform, False, 1, 0, 1, 0, 0, i), expected[i])
        # a tie at the top-k cut is kept whole
        assert_equal(generation_pick(uniform, False, 1, 1, 1, 0, 0, i), expected[i])
    assert_equal(generation_pick(uniform, True, 1, 0, 1, 0, 0, 0), 0)
    # Top-k without a tie is the k largest alone; top-p includes the boundary token.
    var peak: List[Float32] = [0, 0, 1, 0]
    for i in range(32):
        assert_equal(generation_pick(peak, False, 1, 1, 1, 17, 2, i), 2)
        assert_equal(generation_pick(uniform, False, 1, 0, 0.25, 17, 2, i), 0)
    var logits: List[Float32] = [-100, 0, -100, -100]
    assert_equal(generation_pick(logits, False, 1, 0, 1, 7, 0, 0), 1)
    print("generation-policy: 82 assertions passed")

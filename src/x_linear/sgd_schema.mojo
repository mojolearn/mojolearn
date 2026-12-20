# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The six Sgd classes on the schema path (lane fam1-a, 2026-12-06): the member's 21 NEW words (core/sgd_member.mojo)
from the 22 words core/schema/sgd.json packs. Python-free.

The schema packs every word the door reads directly (the kinds' fixed choices are the JSON's "fixed" words, as
bindings/member_sgd_boundary_door.mojo:151 `sgd_member_words` passes them; [20] warm_start, lane w520-s1) and ONE raw word, [21] the seed's int64
bits (random_state; None packs 0). The finish makes what the door makes:
  * [8] / [9] the seed's low and high signed Int32 halves (bindings/x_linear_sgd_unpack.mojo:45 `_xl_seed`: the low
    64 bits of random_state, split into unsigned 32-bit halves, then x_linear/door_run.mojo:178 `xl_seed_halves`'s
    signed reading, repeated here so this module imports no x_linear RUN);
  * SGDClassifier (kind 2): [19] probability (loss 'log_loss', code 1) and [11] the summed-batch word
    (bindings/x_linear_sgd_unpack.mojo:59 `_xl_sgd_auto_sum`: batch_size 'auto' (word 10 = -4096, the only negative
    batch word the schema packs), a loss of _SGD_SUM_LOSSES (hinge 0, log_loss 1, modified_huber 2, perceptron 4)
    and a learning rate that is not 'pa1' / 'pa2' (codes 5, 6)).
Once per construction (a few words); never on a fit or a predict.
"""
from std.memory import bitcast

comptime SGD_SCHEMA_WORDS = 21      # core/sgd_member.mojo SGD_MEMBER_PARAMS (word 20 warm_start, lane w520-s1)
comptime SGD_SCHEMA_SEED = 21       # raw: the seed's int64 bits
comptime _CLASSIFIER = 2            # core/sgd_member.mojo SGD_MEMBER_CLASSIFIER
comptime _AUTO_4096 = -4096.0       # the 'auto' batch word of SGDClassifier (its cap 4096)
comptime _HALF = 2147483648         # 2**31


def _signed_half(value: Int) -> Int:
    """`xl_seed_halves`: an unsigned 32-bit half read as a signed Int32."""
    return value - 2 * _HALF if value >= _HALF else value


def sgd_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """The seed halves (every kind), SGDClassifier's probability and summed-batch words, the raw word dropped."""
    if len(words) <= SGD_SCHEMA_SEED:
        raise Error("RuntimeError: mojolearn core: the Sgd schema words hold " + String(len(words))
            + " words, fewer than its raw seed word")
    var bits = bitcast[DType.uint64](words[SGD_SCHEMA_SEED])
    words[8] = Float64(_signed_half(Int(bits & UInt64(4294967295))))
    words[9] = Float64(_signed_half(Int(bits >> UInt64(32))))
    if kind == _CLASSIFIER:
        var loss = words[1]
        var rate = words[3]
        words[19] = 1.0 if loss == 1.0 else 0.0
        var summed_loss = loss == 0.0 or loss == 1.0 or loss == 2.0 or loss == 4.0
        var pa_rate = rate == 5.0 or rate == 6.0
        words[11] = 1.0 if (words[10] == _AUTO_4096 and summed_loss and not pa_rate) else 0.0
    while len(words) > SGD_SCHEMA_WORDS:  # small-loop(the one raw word)
        _ = words.pop()

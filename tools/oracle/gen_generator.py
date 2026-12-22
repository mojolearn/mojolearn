#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of `mojolearn.training.Generator` (lane oracle-G2b, 2026-12-04): the neural-training random
stream and its initializer scales.

    python3 -I tools/oracle/gen_generator.py [--write]

Without --write it reports whether checks/oracle_fixtures/generator/ differs from what it would write (exit 1 when
it does); with --write it rewrites it. Nothing here is imported by a test or by the product.

References. The stream is Random123's Philox4x32-10 (Salmon, Moraes, Dror, Shaw 2011; tools/oracle/gen_randstreams.py
`philox`, checked there against the published known-answer vectors) under the layout the Generator documents
(core/philox_neural.mojo): counter (block_lo, block_hi, stream, 0), key (seed_lo, seed_hi); uniform element i reads
word i % 4 of block i // 4, unit(x) = (x >> 8) 2^-24, the value lo + unit (hi - lo) rounded once to float32;
normal element i reads words 2 (i % 2), 2 (i % 2) + 1 of block i // 2 and is Box-Muller mean + sd sqrt(-2 ln u1)
cos(2 pi u2) with u1 = ((x0 >> 8) + 1) 2^-24, u2 = unit(x1), written here in float64; dropout keeps element i when
its uniform unit is >= p and scales it by 1 / (1 - p). The initializer scales are torch 2.15's
torch.nn.init formulas in torch's order (mojolearn.nn.init's, lane w682; the Generator's own initializer methods were
deleted, docs/TOMBSTONES.md W682_GENERATOR_INITIALIZER_METHODS): kaiming_uniform_ sqrt(3) (gain / sqrt(fan_in)) with
gain = calculate_gain('leaky_relu', a); xavier_uniform_ sqrt(3) (gain sqrt(2 / (fan_in + fan_out))); kaiming_normal_
gain / sqrt(fan_in); xavier_normal_ gain sqrt(2 / (fan_in + fan_out)), computed by torch.nn.init.calculate_gain and
math in float64.

The fixture's words (checks/native_tests/oracle_generator.mojo):
- op GEN_DRAW: KIND (core/philox_neural.mojo NRNG_*: 0 uniform, 1 normal, 2 dropout, 3 dropout backward), N,
  OFFSET, SEED_LO, SEED_HI, STREAM; floats A, B (lo and span, mean and sd, p and scale); input the dropout operand
  (one zero word otherwise); output the N values.
- op GEN_SCALE: WHICH (0 kaiming_uniform bound, 1 xavier_uniform bound, 2 kaiming_normal std, 3 xavier_normal std),
  HAS (a slope or gain given); floats PARAM (a or gain), FAN_IN, FAN_OUT; output the float64 scale.
- op GEN_NEXT: COUNTER; output the stream id the draw consumes (refused at 2^32).
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402
from gen_randstreams import philox  # noqa: E402

FAMILY = "generator"
SEED = 20261204
REGEN = "python3 -I tools/oracle/gen_generator.py --write"
M32 = 0xFFFFFFFF


def _block(seed_lo, seed_hi, stream, b):
    return philox((b & M32, (b >> 32) & M32, stream, 0), (seed_lo, seed_hi))


def _unit(x):
    return (x >> 8) * 2.0 ** -24


def uniform_units(seed_lo, seed_hi, stream, offset, n):
    return np.array([_unit(_block(seed_lo, seed_hi, stream, i // 4)[i % 4]) for i in range(offset, offset + n)])


def normal_ref(seed_lo, seed_hi, stream, offset, n, mean, sd):
    out = np.zeros(n)
    for t, i in enumerate(range(offset, offset + n)):
        w = _block(seed_lo, seed_hi, stream, i // 2)
        x0, x1 = w[2 * (i % 2)], w[2 * (i % 2) + 1]
        u1, u2 = ((x0 >> 8) + 1) * 2.0 ** -24, _unit(x1)
        out[t] = mean + sd * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return out


def gen_generator():
    import torch
    fix = Fixture(FAMILY, "mojolearn.training.Generator",
                  "Random123 Philox4x32-10 (Salmon et al. 2011, the known-answer-checked tools/oracle/gen_randstreams.py"
                  " philox) under the Generator's documented layout and integer-to-float mapping, Box-Muller in float64;"
                  " torch %s torch.nn.init.calculate_gain and the kaiming / xavier scale formulas" % torch.__version__,
                  "mojolearn.training.Generator(seed).uniform / normal / dropout / dropout_backward / next_stream;"
                  " mojolearn.nn.init's kaiming_uniform_ / xavier_uniform_ / kaiming_normal_ / xavier_normal_ scales",
                  REGEN)
    r = np.random.default_rng(SEED)
    for name, lo_s, hi_s, stream, offset, n, lo, hi in [
            ("uniform_unit", 0, 0, 0, 0, 37, 0.0, 1.0), ("uniform_seed_high_word", 7, 3, 5, 0, 16, -2.0, 3.0),
            ("uniform_offset_slice", 12345, 0, 2, 13, 21, -0.125, 0.125),
            ("uniform_last_elements", M32, M32, M32, (1 << 31) - 13, 12, 0.0, 1.0)]:
        lo32, span32 = float(np.float32(lo)), float(np.float32(float(np.float32(hi)) - float(np.float32(lo))))
        want = f32(uniform_units(lo_s, hi_s, stream, offset, n) * span32 + lo32)
        c = fix.case(name).op("GEN_DRAW").word("KIND", 0).word("N", n).word("OFFSET", offset)
        c.word("SEED_LO", lo_s).word("SEED_HI", hi_s).word("STREAM", stream).float("A", lo32).float("B", span32)
        c.items(n).input(np.zeros(1), 0).output(want, 1, 0.0, 0.0)
        c.why("unit (x >> 8) 2^-24 is exact and lo + unit span is one float32 rounding of an exact float64 value:"
              " the words are exact")
    for name, lo_s, hi_s, stream, offset, n, mean, sd in [
            ("normal_standard", 1, 0, 0, 0, 40, 0.0, 1.0), ("normal_shifted", 99, 4, 3, 7, 25, 2.5, 0.5),
            ("normal_zero_sd", 5, 0, 1, 0, 6, -1.5, 0.0)]:
        want = normal_ref(lo_s, hi_s, stream, offset, n, float(np.float32(mean)), float(np.float32(sd)))
        c = fix.case(name).op("GEN_DRAW").word("KIND", 1).word("N", n).word("OFFSET", offset)
        c.word("SEED_LO", lo_s).word("SEED_HI", hi_s).word("STREAM", stream).float("A", mean).float("B", sd)
        c.items(n).input(np.zeros(1), 0).output(want, 1, 2e-6, 4e-6 * sd)
        c.why("float32 log, sqrt and cos (portable spellings) and the float32 2 pi against float64 Box-Muller on the"
              " same exact units: 2e-6 relative plus 4e-6 sd (r up to 5.8 times the cosine's argument error)")
    for name, kind, lo_s, stream, offset, n, p in [("dropout_forward", 2, 11, 4, 0, 64, 0.3),
                                                   ("dropout_forward_offset", 2, 11, 4, 40, 24, 0.3),
                                                   ("dropout_zero_p", 2, 3, 0, 0, 9, 0.0),
                                                   ("dropout_backward", 3, 11, 4, 0, 64, 0.3),
                                                   ("dropout_high_p", 2, 8, 9, 5, 50, 0.9)]:
        x = f32(r.normal(0, 1, n))
        p32 = float(np.float32(p))
        scale = float(np.float32(1.0 / (1.0 - p32)))
        keep = uniform_units(lo_s, 0, stream, offset, n) >= p32
        want = np.where(keep, f32(x * scale), 0.0)
        c = fix.case(name).op("GEN_DRAW").word("KIND", kind).word("N", n).word("OFFSET", offset)
        c.word("SEED_LO", lo_s).word("SEED_HI", 0).word("STREAM", stream).float("A", p32).float("B", scale)
        c.items(n).input(x, 1).output(want, 1, 0.0, 0.0)
        c.why("the coin is the exact uniform unit, kept when >= p; x times the float32 scale 1 / (1 - p) is one"
              " float32 rounding: exact. The offset slice equals elements 40.. of the unsplit draw")
    for name, kind, lo_s, p in [("refuse_p_one", 2, 1, 1.0), ("refuse_p_negative", 2, 1, -0.1)]:
        c = fix.case(name).op("GEN_DRAW").word("KIND", kind).word("N", 4).word("OFFSET", 0).word("SEED_LO", lo_s)
        c.word("SEED_HI", 0).word("STREAM", 0).float("A", p).float("B", 2.0).items(4).input(np.ones(4), 1)
        c.outslot(4, 1).refuse("dropout p must be in [0, 1)")
    c = fix.case("refuse_offset_past_int32").op("GEN_DRAW").word("KIND", 2).word("N", 4).word("OFFSET", 1 << 31)
    c.word("SEED_LO", 1).word("SEED_HI", 0).word("STREAM", 0).float("A", 0.5).float("B", 2.0).items(4)
    c.input(np.ones(4), 1).outslot(4, 1).refuse("offset + n must be at most 2^31 - 1")
    c = fix.case("refuse_negative_span").op("GEN_DRAW").word("KIND", 0).word("N", 4).word("OFFSET", 0)
    c.word("SEED_LO", 1).word("SEED_HI", 0).word("STREAM", 0).float("A", 1.0).float("B", -1.0).items(4)
    c.input(np.zeros(1), 0).outslot(4, 1).refuse("uniform span must be >= 0")
    cg = torch.nn.init.calculate_gain
    for name, which, has, param, fan_in, fan_out in [
            ("kaiming_uniform_default", 0, 0, 0.0, 64, 0), ("kaiming_uniform_slope", 0, 1, 0.2, 300, 0),
            ("kaiming_uniform_relu", 0, 1, 0.0, 17, 0), ("xavier_uniform", 1, 1, 1.0, 128, 64),
            ("xavier_uniform_gain", 1, 1, 2.5, 10, 30), ("kaiming_normal_default", 2, 0, 0.0, 50, 0),
            ("kaiming_normal_gain", 2, 1, 1.5, 7, 0), ("xavier_normal", 3, 1, 1.0, 20, 5)]:
        # (lane w682a) torch.nn.init's own order of operations (torch/nn/init.py kaiming_uniform_, xavier_uniform_,
        # kaiming_normal_, xavier_normal_): the std first, the uniform bound sqrt(3) times it; was gain sqrt(3 / fan)
        # and gain sqrt(6 / fan), the deleted Generator methods' order
        if which == 0:
            a = math.sqrt(5.0) if not has else param
            want = math.sqrt(3.0) * (cg("leaky_relu", a) / math.sqrt(fan_in))
        elif which == 1:
            want = math.sqrt(3.0) * (param * math.sqrt(2.0 / float(fan_in + fan_out)))
        elif which == 2:
            want = (cg("relu") if not has else param) / math.sqrt(fan_in)
        else:
            want = param * math.sqrt(2.0 / float(fan_in + fan_out))
        c = fix.case(name).op("GEN_SCALE").word("WHICH", which).word("HAS", has).float("PARAM", param)
        c.float("FAN_IN", fan_in).float("FAN_OUT", fan_out).items(1).output([want], 1, 1e-15, 0.0)
        c.why("binary64 +, *, / and sqrt in torch's order (the core's gain is its own binary64 sequence): within five "
              "float64 ulps")
    for name, counter in [("next_stream_first", 0), ("next_stream_last", (1 << 32) - 1)]:
        c = fix.case(name).op("GEN_NEXT").word("COUNTER", counter).items(1).output([counter], 1, 0.0, 0.0)
        c.why("the stream id is the counter itself (exact)")
    fix.case("next_stream_exhausted").op("GEN_NEXT").word("COUNTER", 1 << 32).items(1).outslot(1, 1).refuse(
        "the stream counter is exhausted")
    return fix


def main():
    write = main_args(sys.argv[1:])
    # one endpoint, one unit: nothing to split
    differ = write_family(FAMILY, [gen_generator()], write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()

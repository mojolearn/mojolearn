# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The byte LM's starting parameters drawn from a seed: LanguageModelTrainer(random_state=) with no `parameters`
(training/byte_lm_member.mojo `_new_trainer`).

THE DRAW is integer arithmetic with ONE float operation at the end:

    h = fmix32((i + 1) ^ key)             # UInt32, exact on every target; key = SEED_XOR ^ (seed * SEED_STEP)
    value = Float32(Int(h >> 24) - 128) / 1024.0

`h >> 24` is 8 bits, so the numerator is an integer in [-128, 127] and the divisor is 2^10. Both are exactly
representable in FP32 and the quotient is exact: no rounding, no accumulator, no transcendental, so nothing can
differ between two machines. Element `i` depends on `i` and the seed alone, so a split over threads changes no value.
Every library draws on the host, where a trainer's parameters enter the state, by this one body: the CPU library and
every GPU library start from the same bytes.

`fmix32` is Murmur3's 32-bit finalizer (core/murmur3.mojo `murmur3_fmix32`), a full-avalanche bijection on UInt32, so
consecutive indices do not produce correlated draws. SEED_STEP is odd, so the 2^32 seeds give 2^32 different keys, and
seed 0 gives SEED_XOR itself: the start whose recorded identifier is

    u32-avalanche-index-xor-42595445-top8-centered128-div1024-norm1.v1

(tools/byte_lm_seeded_init.py is an independent reimplementation; tools/test_byte_lm_seeded_init.py and the verify test
identity.w1160.trainer-seeded-start hold its digest. bench/lowbit_quality/byte_lm_train.py `seed_xor_of` is the same key.)

THE NORM VECTORS ARE NOT DRAWN: RMS norm weights start at exactly 1.0."""
from core.host_parallel import host_parallelize
from core.murmur3 import murmur3_fmix32
from training.byte_lm_checkpoint_codec import ByteShape

comptime _SEED_XOR = UInt32(0x42595445)
comptime _SEED_STEP = UInt32(0x9E3779B9)
#: 2^-10 as its exact decimal
comptime _SCALE = Float32(0.0009765625)
comptime _CENTER = 128
#: the elements of one host task: a smaller model is drawn on the calling thread
comptime _CHUNK = 65536
#: one element's operations, the split's work estimate: the index's add and xor, the finalizer's eight, four to the value
comptime _DRAW_WORK = 14
#: the largest seed (NumPy's and scikit-learn's range of an integer random_state)
comptime BYTE_INIT_SEED_MAX = 4294967295


@always_inline
def byte_init_value(index: Int, key: UInt32) -> Float32:
    """Element `index` of the drawn vector, before the norm vectors are set (module note)."""
    var top = Int(murmur3_fmix32(UInt32(index + 1) ^ key) >> 24)
    return Float32(top - _CENTER) * _SCALE


def byte_init_into(shape: ByteShape, seed: UInt32, mut parameters: List[Float32]):
    """Write the starting parameters of `shape` for `seed` over `parameters` (its n_total values, already allocated),
    in the registry's packing order. Once per trainer made from a seed; the draw is split over the host's cores."""
    var key = _SEED_XOR ^ (seed * _SEED_STEP)
    var count = len(parameters)
    var address = Int(parameters.unsafe_ptr())

    def task(unit: Int) {imm key, imm count, imm address}:
        var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(unit * _CHUNK, min(count, (unit + 1) * _CHUNK)):  # one host task's elements
            dst[unsafe_offset=i] = byte_init_value(i, key)

    host_parallelize(task, (count + _CHUNK - 1) // _CHUNK, count * _DRAW_WORK)
    # the registry: the embedding, nine tensors a layer (norm1_w first, norm2_w sixth), the head
    var offsets = shape.offsets()
    for layer in range(shape.layers()):  # driver-loop: over the decoder layers (model structure)
        for local in range(0, 9, 5):  # small-loop(the layer's two norm vectors)
            var j = 1 + 9 * layer + local
            for k in range(offsets[j], offsets[j + 1]):  # small-loop(one norm vector: d_model values)
                parameters[k] = Float32(1.0)

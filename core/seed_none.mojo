# SPDX-License-Identifier: Apache-2.0
"""THE ONE READER OF OS ENTROPY AND THE ONE MEANING OF A NONE SEED (lane seeds, 2026-12-08).

Before this module eight bodies read OS entropy (training/mlp_member.mojo, sequence/nn_graph_layer_member.mojo,
x_cnn/nn_cnn_admit.mojo, core/split_member.mojo, core/conformal_member.mojo, conformal/fn_entry.mojo through
`getentropy`; core/msel_cv_entry.mojo, core/meta_admit_search.mojo and the verify nonce through /dev/urandom). Every
one now calls this module, so what `random_state=None` / `seed=None` means is ONE edit: `seed_of_none`.

Today a None seed is eight bytes of OS entropy, little-endian (`getentropy`, the source Python's `os.urandom(8)`
reads; `int.from_bytes(..., 'little')`), as scikit-learn and the old doors did: a fresh stream at every call that
resolves it. Andrew decides whether that stays (pending, 2026-12-08); change only `seed_of_none` when he does. A site
that masks the value (conformal: low 63 bits; the meta search: 52 bits) keeps its mask at the site: the mask is the
door's packing, not the meaning of None.

Schema-level None codes (a param's JSON "none": N, core/member_schema.mojo `_number`) turn None into the number N
before any member runs; those params never reach this module (listed in
~/mojolearn-evidence/briefs-20261208/seeds-TABLE.tsv)."""

from std.ffi import external_call


comptime _ENTROPY_READ_MAX = 256  # getentropy's largest single read (POSIX / glibc / macOS)


def os_entropy_bytes(n: Int, refusal: String) raises -> List[UInt8]:
    """`n` bytes of OS entropy (`getentropy`, at most 256 per read); `refusal` raised when the OS fails a read.
    Thread-safe: no shared state. The one body that reads entropy in the core."""
    var raw = List[UInt8](length=n, fill=0)
    var at = 0
    while at < n:  # small-loop(256-byte reads of one seed or nonce)
        var take = n - at
        if take > _ENTROPY_READ_MAX:
            take = _ENTROPY_READ_MAX
        var status = external_call["getentropy", Int32](raw.unsafe_ptr() + at, take)
        if status != 0:
            raise Error(refusal)
        at += take
    return raw^


def seed_of_none(who: String) raises -> UInt64:
    """THE meaning of a None seed: one 64-bit seed from eight bytes of OS entropy, little-endian. `who` prefixes the
    refusal ("" for none: "RuntimeError: OS entropy must return eight bytes")."""
    var refusal = String("RuntimeError: OS entropy must return eight bytes")
    if who.byte_length() > 0:
        refusal = "RuntimeError: " + who + ": OS entropy must return eight bytes"
    var raw = os_entropy_bytes(8, refusal)
    var seed = UInt64(0)
    for i in range(8):  # small-loop(one seed word from eight entropy bytes)
        seed |= UInt64(raw[i]) << UInt64(8 * i)
    return seed

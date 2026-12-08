# SPDX-License-Identifier: Apache-2.0
"""THE ONE READER OF OS ENTROPY AND THE ONE MEANING OF A NONE SEED (lane seeds, 2026-12-08).

Before this module eight bodies read OS entropy (training/mlp_member.mojo, sequence/nn_graph_layer_member.mojo,
x_cnn/nn_cnn_admit.mojo, core/split_member.mojo, core/conformal_member.mojo, conformal/fn_entry.mojo through
`getentropy`; core/msel_cv_entry.mojo, core/meta_admit_search.mojo and the verify nonce through /dev/urandom). Every
one now calls this module, so what `random_state=None` / `seed=None` means is ONE edit: `seed_of_none`.

Today a None seed is eight bytes of OS entropy, little-endian (`getentropy`, the source Python's `os.urandom(8)`
reads; `int.from_bytes(..., 'little')`), as scikit-learn and the old doors did: a fresh stream at every call that
resolves it. Andrew decides whether that stays PER GROUP (reopened 2026-12-08): each caller names its group, and the
decision for a group is one edit of the table below. A site that masks the value (conformal: low 63 bits; the meta
search: 52 bits) keeps its mask at the site: the mask is the door's packing, not the meaning of None.

THE TABLE: what None means, per caller group (one bit of SEED_NONE_FIXED_GROUPS each: 0 entropy, 1 fixed)
  group                 callers                                                              None means today
  SEED_NONE_SPLITTER 0  KFold and variants, ShuffleSplit and variants, Repeated*, check_cv,  entropy
                        train_test_split, learning_curve, permutation_test_score, the
                        conformal splitters and split functions
  SEED_NONE_SEARCH   1  RandomizedSearchCV, ParameterSampler                                 entropy
  SEED_NONE_MODEL    2  every estimator fit: MLP*, CNNClassifier, Conv1d/Conv2d, GCNConv,     entropy
                        SAGEConv, MoEBlock, the RNN family
  SEED_NONE_SOLVER   3  the Lanczos start vector (`fast` only; `identical` refuses None)       entropy
A fixed group returns SEED_NONE_FIXED_SEED (0, the value the schema-resolved None defaults already pack). Every call
site and its group is listed in ~/mojolearn-evidence/briefs-20261208/seeds-RESULT.md.

Schema-level None codes (a param's JSON "none": N, core/member_schema.mojo `_number`) turn None into the number N
before any member runs; those params never reach this module (listed in
~/mojolearn-evidence/briefs-20261208/seeds-TABLE.tsv)."""

from std.ffi import external_call


comptime SEED_NONE_SPLITTER = 0
comptime SEED_NONE_SEARCH = 1
comptime SEED_NONE_MODEL = 2
comptime SEED_NONE_SOLVER = 3
# THE DECISION, one bit per group (bit g set: group g's None is SEED_NONE_FIXED_SEED; clear: OS entropy). Today 0:
# every group reads entropy, as before (Andrew reopened the None decision, 2026-12-08).
comptime SEED_NONE_FIXED_GROUPS = 0
comptime SEED_NONE_FIXED_SEED: UInt64 = 0
comptime _ENTROPY_READ_MAX = 256  # getentropy's largest single read (POSIX / glibc / macOS)


def os_entropy_bytes(n: Int, refusal: String) raises -> List[UInt8]:
    """`n` bytes of OS entropy (`getentropy`, at most 256 per read); `refusal` raised when the OS fails a read.
    Thread-safe: no shared state. The one body that reads entropy in the core; its only callers are `seed_of_none`
    and the verify commitment's nonce (core/verify_documents.mojo `_random_hex`, which must be random)."""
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


def seed_of_none(group: Int, who: String) raises -> UInt64:
    """THE meaning of a None seed for caller group `group` (SEED_NONE_*): the table's fixed seed when the group's bit
    is set, else one 64-bit seed from eight bytes of OS entropy, little-endian. `who` prefixes the refusal ("" for
    none: "RuntimeError: OS entropy must return eight bytes"). One integer test before the read."""
    if ((SEED_NONE_FIXED_GROUPS >> group) & 1) != 0:
        return SEED_NONE_FIXED_SEED
    var refusal = String("RuntimeError: OS entropy must return eight bytes")
    if who.byte_length() > 0:
        refusal = "RuntimeError: " + who + ": OS entropy must return eight bytes"
    var raw = os_entropy_bytes(8, refusal)
    var seed = UInt64(0)
    for i in range(8):  # small-loop(one seed word from eight entropy bytes)
        seed |= UInt64(raw[i]) << UInt64(8 * i)
    return seed

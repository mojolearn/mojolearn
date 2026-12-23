# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE READER OF OS ENTROPY AND THE ONE MEANING OF A NONE SEED (lane seeds, 2026-12-08).

Before this module eight bodies read OS entropy (training/mlp_member.mojo, sequence/nn_graph_layer_member.mojo,
x_cnn/nn_cnn_admit.mojo, core/split_member.mojo, core/conformal_member.mojo, conformal/fn_entry.mojo through
`getentropy`; core/msel_cv_entry.mojo, core/meta_admit_search.mojo and the verify nonce through /dev/urandom). Every
one now calls this module, so what `random_state=None` / `seed=None` means is ONE edit: `seed_of_none`.

DECISION (Andrew, 2026-12-08, final; the same in `fast` and `identical`): MODEL FITS AND SEARCHES ARE FIXED;
SPLITTERS AND SAMPLERS KEEP VARYING. Reason: an unseeded fit reproduces like every other estimator's (whose None the
schema already packs as 0); a loop over an unseeded splitter must not silently return the same split. Each caller
names its group; a group's rule is one bit of SEED_NONE_FIXED_GROUPS. Entropy is eight bytes of OS entropy,
little-endian (`getentropy`, the source Python's `os.urandom(8)` reads), as scikit-learn does. A site that masks the
value (conformal: low 63 bits; the meta search: 52 bits) keeps its mask at the site: the mask is the door's packing.

THE TABLE: what None means, per caller group
  group                 callers                                                              None means
  SEED_NONE_SPLITTER 0  KFold and variants with shuffle, ShuffleSplit and variants,          OS entropy, a new
                        Repeated*, check_cv, train_test_split, learning_curve,               seed every call
                        permutation_test_score, ParameterSampler (a sampler users iterate),
                        the conformal splitters and split functions, KernelDensity.sample
                        (dbscan/density_member.mojo `_kde_sample`: scikit-learn's global
                        generator, new draws each call), GaussianMixture.sample
                        (mixture/mixture_member.mojo `_sample`, the same reason) and
                        BayesianGaussianMixture.sample (x_cluster/xcluster_member.mojo `_bgmm_sample`),
                        stats.bootstrap's resamples and stats.permutation_test's random
                        rearrangements with rng=None (resample/fn_entry.mojo `_seed`: SciPy's
                        default_rng(None), new draws each call; the exact permutation test
                        reads no seed; lane w602a, T2), stats.<distribution>.rvs(random_state=None)
                        (core/stats_dist_entry.mojo; lane w705b), RandomStream(seed=None) and
                        stats.qmc.Sobol / Halton(rng=None) with scramble on
                        (randstreams/stream_member.mojo `_new` / `_qmc_seed`, once per
                        construction: numpy.random.default_rng(None) and SciPy's rng=None;
                        decision D8 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md;
                        lane w680, T11)
  SEED_NONE_SEARCH   1  RandomizedSearchCV's candidate sampling ONLY (the cv splitter it is  fixed seed 0
                        given keeps that splitter's own rule)
  SEED_NONE_MODEL    2  every estimator fit: MLP*, CNNClassifier, Conv1d/Conv2d, GCNConv,     fixed seed 0
                        SAGEConv, MoEBlock, the RNN family
  SEED_NONE_SOLVER   3  the Lanczos start vector (`fast`; `identical` refuses None by name)   fixed seed 0
A fixed group returns SEED_NONE_FIXED_SEED (0, the value the schema-resolved None defaults already pack), a pure
constant: repeated calls in one process give the same seed. Every call site and its group is listed in
~/mojolearn-evidence/briefs-20261208/seeds-RESULT.md. OS entropy is read only for SEED_NONE_SPLITTER and the
verify commitment's nonce.

Schema-level None codes (a param's JSON "none": N, core/member_schema.mojo `_number`) turn None into the number N
before any member runs; those params never reach this module (listed in
~/mojolearn-evidence/briefs-20261208/seeds-TABLE.tsv)."""

from std.ffi import external_call


comptime SEED_NONE_SPLITTER = 0
comptime SEED_NONE_SEARCH = 1
comptime SEED_NONE_MODEL = 2
comptime SEED_NONE_SOLVER = 3
# THE DECISION, one bit per group (bit g set: group g's None is SEED_NONE_FIXED_SEED; clear: OS entropy). Andrew,
# 2026-12-08 (final): SEARCH, MODEL and SOLVER fixed; SPLITTER entropy.
comptime SEED_NONE_FIXED_GROUPS = (1 << SEED_NONE_SEARCH) | (1 << SEED_NONE_MODEL) | (1 << SEED_NONE_SOLVER)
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

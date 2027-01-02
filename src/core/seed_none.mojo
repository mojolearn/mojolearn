# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE READER OF OS ENTROPY AND THE ONE MEANING OF A NONE SEED (lane seeds, 2026-12-08).

Before this module eight bodies read OS entropy (training/mlp_member.mojo, sequence/nn_graph_layer_member.mojo,
x_cnn/nn_cnn_admit.mojo, core/split_member.mojo, core/conformal_member.mojo, conformal/fn_entry.mojo through
`getentropy`; core/msel_cv_entry.mojo, core/meta_admit_search.mojo and the verify nonce through /dev/urandom). Every
one now calls this module, so what `random_state=None` / `seed=None` means is ONE edit: `seed_of_none`.

DECISION (Andrew, 2026-12-08, narrowed 2026-12-22; the same in `fast` and `identical`): EVERYTHING IS FIXED EXCEPT THE
SPLITTERS. "defaults should be deterministic for preserving bitwise identity across gpu and cpu vendors by default
except for select testing functions where randomness is the point of the function. even seeds for most functions should
be deterministic." Reason for the exception: a loop over an unseeded splitter must not silently return the same split.
A name joins SEED_NONE_SPLITTER only on Andrew's word; tools/ops/check_entropy_readers.py holds the list of files that
may name it and fails the merge checks on any other, and on any other reader of entropy or a clock. Each caller
names its group; a group's rule is one bit of SEED_NONE_FIXED_GROUPS. Entropy is eight bytes of OS entropy,
little-endian (`getentropy`, the source Python's `os.urandom(8)` reads), as scikit-learn does. A site that masks the
value (conformal: low 63 bits; the meta search: 52 bits) keeps its mask at the site: the mask is the door's packing.

THE TABLE: what None means, per caller group
  group                 callers                                                              None means
  SEED_NONE_SPLITTER 0  KFold and variants with shuffle, ShuffleSplit and variants,          OS entropy, a new
                        Repeated*, check_cv, train_test_split, learning_curve,               seed every call
                        ParameterSampler (a sampler users iterate), the conformal splitters
                        (the folds)
  SEED_NONE_SEARCH   1  RandomizedSearchCV's candidate sampling ONLY (the cv splitter it is  fixed seed 0
                        given keeps that splitter's own rule)
  SEED_NONE_MODEL    2  every estimator fit: MLP*, CNNClassifier, the RNN family (the same    fixed seed 0
                        at every fit); and the process's default sequence, which starts from
                        it and moves on by each draw (core/default_stream.mojo): nn.init with
                        generator=None (training/nn_init_run.mojo `take`) and the layers made
                        on their own with no seed (lane w714: Conv1d, Conv2d, BasicBlock,
                        Dropout2d, GCNConv, SAGEConv, MoEBlock, an Embedding with no table)
                        causal's double machine learning and causal forests with random_state=None
                        (causalx/causalx_fn_entry.mojo `_seed`: the folds and the trees' rows);
                        SplitConformalClassifier's randomized sets and SplitConformalRegressor's
                        residual_normalized draw (conformal/conformal_member.mojo)
  SEED_NONE_SOLVER   3  the Lanczos start vector (`fast`; `identical` refuses None by name)   fixed seed 0
  SEED_NONE_SAMPLER  4  draws that are not splits (Andrew, 2026-12-22; entropy before):       fixed seed 0
                        KernelDensity.sample (dbscan/density_member.mojo `_kde_sample`),
                        GaussianMixture.sample (mixture/mixture_member.mojo `_sample`),
                        BayesianGaussianMixture.sample (x_cluster/xcluster_member.mojo
                        `_bgmm_sample`), stats.bootstrap and stats.permutation_test with rng=None
                        (resample/fn_entry.mojo `_seed`),
                        stats.<distribution>.rvs(random_state=None) (core/stats_dist_entry.mojo),
                        linalg.clarkson_woodruff_transform(rng=None) (decomposition/matrix_fn_entry.mojo),
                        linalg.interpolative's sketches and starts with rng=None
                        (interpolative/interpolative_fn_entry.mojo `_seed`),
                        dmd's compression and range sketch with seed=None (dmd/dmd_fn_entry.mojo `_seed`),
                        tensor's random factors, starts and drawn rows with random_state=None (tensordec/tensordec_fn_entry.mojo `_seed`),
                        recsys' splits of interactions with random_state=None (recsys/run.mojo `rs_seed`),
                        RandomStream(seed=None) and
                        stats.qmc.Sobol / Halton(rng=None) with scramble on
                        (randstreams/stream_member.mojo `_new` / `_qmc_seed`, once per
                        construction: successive draws from one object still advance),
                        inspection.permutation_importance (model_selection/inspection_run.mojo),
                        model_selection.permutation_test_score's permutations
                        (model_selection/msel_cv_entry.mojo), conformal.split_conformal_set's
                        include_last_label='randomized' sets (conformal/fn_entry.mojo),
                        the statistics tests' PermutationMethod / MonteCarloMethod / BootstrapMethod with
                        rng=None (model_selection/split_member.mojo `_rs_seed`), stats.sobol_indices and
                        its result's bootstrap (x_prep/stats_sensitivity_entry.mojo), stats.fisher_exact's
                        r x c tables with no method (x_prep/stats_ktests_entry.mojo),
                        stats.goodness_of_fit(rng=None) (x_prep/stats_goodness_entry.mojo), the
                        multivariate distributions' and the random matrices'
                        rvs(random_state=None) and cdf(rng=None)
                        (x_prep/stats_vectors_entry.mojo `_seed`) and
                        feature_extraction.image's extract_patches_2d and PatchExtractor with
                        max_patches (image/patches_entry.mojo, image/patches_member.mojo),
                        integrate.qmc_quad with qrng=None (randstreams/stream_member.mojo
                        `qmc_engine_tables`), interpolate.barycentric_interpolate's order of
                        products with rng=None (interpolate/field_entry.mojo), and
                        optimize's differential_evolution, dual_annealing, basinhopping,
                        check_grad(direction='random') and quadratic_assignment with rng=None
                        (optimize/search_request.mojo `seed`), and CausalLM's sampled generation with
                        seed=None (transformer/causal_options_core.mojo)
  (a Session)           its random operations with no seed and no counter (lanes w714, w714a:  fixed, one more at
                        OpsSession.draws, autograd/session_op_admit.mojo `draw_words` /       each call: draw n's
                        `draw_key`); no call reads this module: SESSION_DRAW_SEED_HIGH        seed is 2**62 + n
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
comptime SEED_NONE_SAMPLER = 4
# THE DECISION, one bit per group (bit g set: group g's None is SEED_NONE_FIXED_SEED; clear: OS entropy). Andrew,
# 2026-12-08 and 2026-12-22: SPLITTER reads entropy, every other group is fixed.
comptime SEED_NONE_FIXED_GROUPS = (
    (1 << SEED_NONE_SEARCH)
    | (1 << SEED_NONE_MODEL)
    | (1 << SEED_NONE_SOLVER)
    | (1 << SEED_NONE_SAMPLER)
)
comptime SEED_NONE_FIXED_SEED: UInt64 = 0
comptime _ENTROPY_READ_MAX = 256  # getentropy's largest single read (POSIX / glibc / macOS)

# A SESSION'S UNSEEDED DRAWS (lane w714a). Draw n of a Session has the seed 2**62 + n: this high word and n below it.
# The two words are the Philox key itself (core/philox_neural.mojo: key = (seed low, seed high)), and Philox gives
# every key its own stream, consecutive keys included, so the kernel mixes the count and the host hashes nothing. The
# high word keeps these seeds away from the small ones callers write.
comptime SESSION_DRAW_SEED_HIGH = 0x40000000
# The key of a Session's scan or checkpoint with no counter is (n + 1) << SESSION_DRAW_KEY_SHIFT: a training replay adds
# 16 times its draw's number to a captured key (autograd/program_replay_metadata.mojo `random_key_advance`), which stays
# below one shift for 2**28 draws, so no replay meets another call's key or a caller's small counter;
# autograd/nn_scan.mojo `scan_dropout_seed` mixes the key.
comptime SESSION_DRAW_KEY_SHIFT = 32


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
        var status = external_call["getentropy", Int32](raw.unsafe_ptr().unsafe_offset(at), take)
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

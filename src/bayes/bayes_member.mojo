# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MCMC as a MEMBER of family 49 Bayes (core/member_abi.mojo; lane N-MIXBAYES, pass 3, 2026-12-06;
C_LIBRARY_PASS3_SPEC.md 5.1: "MCMC (models and samplers as SPEC values; UserModel a program)").

One entry, `bayes_member_v2`. RUN is the door's ONE request (bayes/run.mojo `McmcRequest`) on this library's column:
the host column's `run_host` (one host task per chain: bindings/bayes_mcmc_door.mojo `bayes_run`, image None) on the
CPU column, the GPU image's typed table operation BAYES_OP_DEVICE_RUN (bayes/native_entry.mojo `bayes_native_v1`,
`route.entry`: one device thread per chain) on a GPU column. Both run the same bodies, so the draws are the door's on
each column (chain c reads its own stream of the seed: the draws do not depend on the chain count or the device).

THE SHAPE OF THE CLASSES. NumPyro's MCMC(sampler, ...) runs `run(rng_key, ...)`, then answers `get_samples`,
`get_extra_fields`, `summary` and `last_state`. Here: the state is the MCMC; its `sampler` is a sampler
specification's handle (one of the ten of bayes/bayes_schema.mojo), whose `model` is a target specification's handle
(bayes/bayes_schema.mojo: the kinds and their words); `run` is the FIT (no data: the target holds it; keywords
rng_key, init_params, extra_fields); `get_samples` and `get_extra_fields` are X-less PREDICT queries whose outputs are
RESULT blocks named as Python's dict keys; `last_state` is a list attribute (z, step_size, inverse_mass_matrix, in
that order).

Kinds: 0 MCMC; the specifications 1-15 keep their words and nothing else (NEW only).

FIT (run) option words (MEMBER_FIT_OPTIONS; absent: rng_key 0, no extra field, no init_params): [0, 1] rng_key's
low and high 32 bits (split32), [2] extra_fields' bit mask (bayes/bayes_schema.mojo BAYES_EXTRA_*), [3] init_params
given, [4] its count, [5] its columns (0: one point), its values from word 6.
PREDICT queries: 1 get_samples, 2 get_extra_fields (option word 0: group_by_chain's truth: the shapes the export
answers, R1-I), 3 summary (option word 0: var_names' site mask, 0 every site; its columns computed at the call,
kept per site block for the RESULT: FAMILY + 64 + site block * 8 + column) (audit-p3-n-mixbayes served the three
the lane refused: extra_fields, group_by_chain=True, summary).

THE RUN'S ADMISSION (the door's, in its order and words: bindings/bayes_mcmc_door.mojo:318-413), after the reader's
fit-stage checks of MCMC's own parameters: the sampler's kind, num_samples // thinning, the target's kind and data
(each array as float32, the door's one cast: Float32 of each float64 word, then finite; the shapes; the logistic
labels and the hierarchical standard errors by bayes/door_run.mojo, the door's own RUN), init_params' finiteness and
shape. The samplers' and targets' scalars were checked when each specification was made (their kinds and ranges, in
the door's words: core/schema/bayes.json; Python checks them at run: the lane's RESULT says so).

Fitted-state blocks (MEMBER_OP_EXPORT; BY_INDEX walks SCALARS, the model's present sites, the five extra fields, the
last state):
  MEMBER_BLOCK_SCALARS float64 1 x 8: [0] num_chains, [1] kept draws per chain, [2] d (unconstrained parameters),
    [3] the target's kind, [4] the sampler's ALGO_*, [5] the program's inputs (UserModel), [6] run's extra_fields
    mask (BAYES_EXTRA_*; lane lack-a3, was reserved), [7] 1 when the sampler's mass matrix is dense
  IMPORT (lane lack-a3; the check hand-over of core/member_meta_archive.mojo walks the BY_INDEX blocks): the same
    blocks in the walk's order, SCALARS first (the site layout re-read from the state's own target words, checked
    against words 3 and 5), the last with MEMBER_IMPORT_DONE; nothing is re-run
  FAMILY+0 x, +1 coef, +2 intercept, +3 sigma, +4 mu, +5 tau, +6 theta, +7 eta, +8..+11 theta_0..theta_3: the kept
    draws of each site as (num_chains * draws) x size float32 (a scalar site one column), chain-major (Python's
    group_by_chain=False); a name the model has not is ABSENT (the export answers block -1: SHARED NEED R1-E)
  FAMILY+12 diverging (int64, one per draw), +13 accept_prob, +14 potential_energy (float32), +15 num_steps,
    +16 tree_depth (int64)
  FAMILY+20 z (num_chains x d float32), +21 step_size (1 x num_chains), +22 inverse_mass_matrix (num_chains x d;
    num_chains x d^2 of a dense run), +24..+26 their shapes (int64, export only: made at the first read after a run)

WHERE THE DRAWS LIE (lane w1395). On a GPU library the run leaves the draws of every site and the two float fields in slots
of the state's own (`BayesMemberSlot.left`): a Session reads them there (`_export` answers a view of the slot), `summary`
computes there (bayes/diag_device.mojo), and a host caller's first read brings an array home, once a run. What comes home in
every run: the three integer fields and the last state, a few words a draw and a chain; `summary` answers seven numbers a
parameter on the host.

LIFETIME: the state owns every word (the targets' data are its NEW words; the run's outputs its lists and slots). THE GIL:
MEMBER_GIL_FREE (the door runs the same request with the GIL released; the store has its own lock). SERIAL BY NATURE
here: the store's bookkeeping, the admission of the targets' arrays (one cast and one finite scan per array, split
over the host's cores by host_all_finite_f32), the request's words; the chains are the run's parallel units (host
tasks, or device threads).
"""
from core.d64_words import dsqrt64
from std.memory import ArcPointer, unsafe_memcpy
from core.abi.abi_reads import MEMBER_READS_RESULT_THERE
from core.io.io_core import (
    MemberHandoff, member_handoff_finite, member_handoff_new, member_handoff_read, member_handoff_route, member_x_word,
)
from core.member_predict_dst import MemberLeft
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_IMPORT, MEMBER_IMPORT_DONE, MEMBER_CAN_FIT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_GIL_FREE, MEMBER_IGNORES_Y, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.entry_table import entry_ref_call
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.cluster_member_words import member_words_take_f32
from core.cluster_member_words import member_words_f32_slots, member_words_byte_slots  # lane wiring-rows (G12 W7)
from bayes.models import (
    MODEL_MVN, MODEL_LINREG, MODEL_LOGREG, MODEL_HIER, MODEL_MAX_SITES, gram_words, model_block_conjugate, model_blocks, model_data_words,
    model_dim, model_has_rows, model_sites,
)
from bayes.samplers import (
    ALGO_ELLIPTICAL, ALGO_GIBBS, ALGO_MALA, ALGO_SGHMC, ALGO_SLICE, ALGO_TEMPERING, PL_ALPHA, PL_AUX, PL_AUX_COUNT,
    PL_BATCH, PL_BETA, PL_DECAY, PL_ENERGY, PL_GRAM, PL_LANGEVIN, PL_OFFSET, PL_STEPS_OUT, PL_TEMPERATURE, SWEEP_CONJUGATE, SWEEP_SLICE,
    ladder_depth,
    ALGO_RWM, ALGO_HMC, ALGO_NUTS, PL_ALGO, PL_KIND, PL_N, PL_P, PL_D, PL_INTERCEPT, PL_S0, PL_S1, PL_S2, PL_CHAINS,
    PL_WARMUP, PL_SAMPLES, PL_THIN, PL_KEPT, PL_SEED_LO, PL_SEED_HI, PL_EPS0, PL_ADAPT_STEP, PL_ADAPT_MASS,
    PL_TARGET, PL_DEPTH, PL_NSTEPS, PL_TRAJ, PL_SCALE, PL_HAS_INIT, PL_STRIDE, PL_DENSE, EF_COUNT, EI_COUNT,
    workspace_stride, word_of,
)
from bayes.run import McmcRequest, gaussian_factor, run_host
from bayes.door_run import bayes_check_labels, bayes_check_sigma, bayes_init_points
from bayes.native_abi import BAYES_OP_DEVICE_RUN
from bayes.usermodel_body import MODEL_USER, user_scratch_words, user_site_size
from bayes.common import fp
from usermodel.eval import um_header
from usermodel.words import UH_D, UH_NIN
from bayes.bayes_schema import (
    BAYES_KIND_MCMC, BAYES_SPEC_MVN, BAYES_SPEC_LINREG, BAYES_SPEC_LOGREG, BAYES_SPEC_HIER, BAYES_SPEC_USER,
    BAYES_SPEC_MALA, BAYES_SPEC_SLICE, BAYES_SPEC_ELLIPTICAL, BAYES_SPEC_GIBBS, BAYES_SPEC_SGLD, BAYES_SPEC_SGHMC,
    BAYES_EVERY_SITE,
    BAYES_SPEC_RWM, BAYES_SPEC_HMC, BAYES_SPEC_NUTS, BAYES_KIND_COUNT, BAYES_SAMPLER_SHIFT, BAYES_MCMC_HEAD,
    BAYES_USER_HEAD, bayes_is_spec, bayes_is_model, bayes_is_sampler, bayes_head,
    BAYES_SITE_COUNT, BAYES_SUMMARY_USER_NAMES, bayes_site_name, BAYES_EXTRA_ACCEPT, BAYES_EXTRA_ENERGY, BAYES_EXTRA_DIVERGING,
    BAYES_EXTRA_STEPS, BAYES_EXTRA_DEPTH,
)
from bayes.diagnostics import diag_run, DIAG_SUMMARY, SUM_COUNT
from bayes.native_abi import BAYES_OP_DEVICE_DIAG
from core.host_finite_scan import host_all_finite_f64

# ---- MCMC's NEW words (bayes/bayes_schema.mojo)
comptime _W_SAMPLER = 1
comptime _W_WARMUP = 2
comptime _W_SAMPLES = 3
comptime _W_CHAINS = 4
comptime _W_THIN = 5
# ---- a sampler's words
comptime _S_MODEL = 1
comptime _S_STEP = 2          # RWM: scale
comptime _S_ADAPT_STEP = 3
comptime _S_ADAPT_MASS = 4
comptime _S_DENSE = 5
comptime _S_TARGET = 6
comptime _S_TRAJ = 7          # HMC
comptime _S_NSTEPS_GIVEN = 8  # HMC
comptime _S_NSTEPS = 9        # HMC
comptime _S_DEPTH = 7         # NUTS
comptime _R_ADAPT = 3         # RandomWalkMetropolis: adapt_scale, target_accept_prob
comptime _R_TARGET = 4
comptime _S_STEPS_OUT = 3     # SliceSampler, Gibbs
comptime _G_SCALE = 4         # Gibbs: scale, site_kernels
comptime _G_KERNELS = 5
comptime _E_MEAN = 2          # EllipticalSliceSampler: given, count, columns of mean, then of cov
comptime _E_COV = 5
comptime _D_BATCH = 3         # SGLD, SGHMC: batch_size given, batch_size, the schedule, the temperature
comptime _D_DECAY = 5
comptime _D_OFFSET = 6
comptime _D_TEMPERATURE = 7
comptime _D_STEPS = 8         # SGHMC: num_steps, alpha, beta
comptime _D_ALPHA = 9
comptime _D_BETA = 10
comptime _T_LADDER = 3        # ParallelTempering: given, count, columns of inverse_temperatures
#: the most replicas of a tempering ladder: each is a whole chain's position in the chain's workspace
comptime _LADDER_MOST = 64
# ---- a target's words: arrays a = 0, 1 at 1 + 3 a (given, count, columns); then its scalars
comptime _M_INTERCEPT = 7
comptime _M_S0 = 8            # prior_scale (LinReg / LogReg)
comptime _M_S1 = 9            # intercept_scale
comptime _M_S2 = 10           # sigma_scale (LinReg)
comptime _H_S1 = 7            # mu_scale (Hier)
comptime _H_S2 = 8            # tau_scale (Hier)
# ---- run's option words
comptime _O_SEED_LO = 0
comptime _O_SEED_HI = 1
comptime _O_EXTRA = 2         # extra_fields: the bit mask BAYES_EXTRA_* (bayes/bayes_schema.mojo)
comptime _O_INIT = 3          # given, count, columns
comptime _RUN_OPTIONS = 6
# ---- the queries (their option word 0: group_by_chain's truth for 1 and 2, var_names' site mask for 3)
comptime BAYES_QUERY_SAMPLES = 1
comptime BAYES_QUERY_EXTRA = 2
comptime BAYES_QUERY_SUMMARY = 3
#: summary's RESULT blocks: FAMILY + BAYES_B_SUMMARY + site block * 8 + column (SUM_MEAN .. SUM_RHAT)
comptime BAYES_B_SUMMARY = 64
#: the device diagnostic request's word count (bindings/bayes_diag_door.mojo `_DIAG_WORDS`, bayes/native_entry.mojo)
comptime _DIAG_WORDS = 10
# ---- the blocks
comptime BAYES_SCALAR_COUNT = 8
comptime BAYES_B_X = 0
comptime BAYES_B_COEF = 1
comptime BAYES_B_INTERCEPT = 2
comptime BAYES_B_SIGMA = 3
comptime BAYES_B_MU = 4
comptime BAYES_B_TAU = 5
comptime BAYES_B_THETA = 6
comptime BAYES_B_ETA = 7
comptime BAYES_B_THETA0 = 8
comptime BAYES_B_DIVERGING = 12
comptime BAYES_B_ACCEPT = 13
comptime BAYES_B_ENERGY = 14
comptime BAYES_B_STEPS = 15
comptime BAYES_B_DEPTH = 16
comptime BAYES_B_Z = 20
comptime BAYES_B_STEP_SIZE = 21
comptime BAYES_B_INV_MASS = 22
#: the three shapes of the last state's arrays (export only), in the order of BAYES_B_Z, STEP_SIZE, INV_MASS
comptime BAYES_B_STATE_SHAPES = 24

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
# MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was the DOOR bit): the store has its lock; the run's entries
# (bayes/native_entry.mojo) are API tables published once, the model programs (usermodel) are built from the call's
# words; no other state is reached. So its C calls take no process lock.
comptime _CAPABILITIES = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_GIL_FREE
    | MEMBER_IGNORES_Y | MEMBER_CAN_IMPORT)  # MEMBER_CAN_IMPORT: lane lack-a3 (`_import`)
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _SAMPLER_TEXT = "TypeError: MCMC: sampler must be a mojolearn.bayes sampler (NUTS, HMC, MALA, RandomWalkMetropolis, SliceSampler, EllipticalSliceSampler, Gibbs, SGLD, SGHMC or ParallelTempering)"
comptime _MODEL_TEXT = "TypeError: MCMC: the sampler's model must be a mojolearn.bayes model (MultivariateNormalModel, LinearRegressionModel, LogisticRegressionModel, HierarchicalNormalModel, or UserModel over a saved mojolearn.ops program); a Python log-density callable is not run"


def _kind_name(kind: Int) -> String:
    if kind == BAYES_KIND_MCMC:
        return String("MCMC")
    if kind == BAYES_SPEC_MVN:
        return String("MultivariateNormalModel")
    if kind == BAYES_SPEC_LINREG:
        return String("LinearRegressionModel")
    if kind == BAYES_SPEC_LOGREG:
        return String("LogisticRegressionModel")
    if kind == BAYES_SPEC_HIER:
        return String("HierarchicalNormalModel")
    if kind == BAYES_SPEC_USER:
        return String("UserModel")
    if kind == BAYES_SPEC_RWM:
        return String("RandomWalkMetropolis")
    if kind == BAYES_SPEC_HMC:
        return String("HMC")
    if kind == BAYES_SPEC_NUTS:
        return String("NUTS")
    if kind == BAYES_SPEC_MALA:
        return String("MALA")
    if kind == BAYES_SPEC_SLICE:
        return String("SliceSampler")
    if kind == BAYES_SPEC_ELLIPTICAL:
        return String("EllipticalSliceSampler")
    if kind == BAYES_SPEC_GIBBS:
        return String("Gibbs")
    if kind == BAYES_SPEC_SGLD:
        return String("SGLD")
    if kind == BAYES_SPEC_SGHMC:
        return String("SGHMC")
    return String("ParallelTempering")


struct BayesMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    var kind: Int
    var params: List[Float64]          # the NEW words (the target's data included)
    var scalars: List[Float64]         # BAYES_SCALAR_COUNT words once run
    var sites: List[List[Float32]]     # the model's four sites, (chains * kept) x size each
    var site_size: List[Int]
    var site_block: List[Int]          # the FAMILY block each site answers (-1: absent)
    var extra_f: List[List[Float32]]   # EF_COUNT fields, chains * kept each
    var extra_i: List[List[Int64]]     # EI_COUNT fields, chains * kept each
    var pos: List[Float32]
    var step: List[Float32]
    var invm: List[Float32]
    var extra_mask: Int                # run(extra_fields=...)'s BAYES_EXTRA_* bits ('diverging' is always answered)
    var grouped: Bool                  # the last get_samples / get_extra_fields asked group_by_chain=True
    var summary: List[List[Float64]]   # the last summary: site block * SUM_COUNT + column, k words each ([]: absent)
    var renames: List[UInt8]           # lane wiring-rows (G12 W7): the BAYES_B_RENAMES pairs of the last export
    var state_shapes: List[Int64]      # BAYES_B_STATE_SHAPES: [chains, d], [chains], [chains, d] or [chains, d, d]
    # the last run's draws on a GPU library (lane w1395): MODEL_MAX_SITES sites, then EF_COUNT float fields, each in a slot
    # (an empty one: no such site); none on the CPU library or for a loaded state. `sites` and `extra_f` then hold an array
    # once a host caller asked for it (`_home`). Freed with the last copy of this list
    var left: List[ArcPointer[MemberLeft]]

    def __init__(out self):
        self.fitted = False
        self.kind = 0
        self.params = List[Float64]()
        self.scalars = List[Float64]()
        self.sites = List[List[Float32]]()
        self.site_size = List[Int]()
        self.site_block = List[Int]()
        self.extra_f = List[List[Float32]]()
        self.extra_i = List[List[Int64]]()
        self.pos = List[Float32]()
        self.step = List[Float32]()
        self.invm = List[Float32]()
        self.extra_mask = 0
        self.grouped = False
        self.summary = List[List[Float64]]()
        self.renames = List[UInt8]()
        self.state_shapes = List[Int64]()
        self.left = List[ArcPointer[MemberLeft]]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# BayesMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's cleared lists are freed after the unlock). V3: the store became MemberStoreTable[BayesMemberSlot]
# (generation / live to the store's cell). V4: the slot gained `state_shapes`. V5: `left`, the draws left on the device; name
# and version moved together each time.
comptime _STORE = MemberStore[BayesMemberSlot, "MojolearnBayesMemberStoreV5", 5, "Bayes", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[BayesMemberSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _clear_run(slot: _SlotPtr):
    slot[].fitted = False
    slot[].scalars = List[Float64]()
    slot[].sites = List[List[Float32]]()
    slot[].site_size = List[Int]()
    slot[].site_block = List[Int]()
    slot[].extra_f = List[List[Float32]]()
    slot[].extra_i = List[List[Int64]]()
    slot[].pos = List[Float32]()
    slot[].step = List[Float32]()
    slot[].invm = List[Float32]()
    slot[].extra_mask = 0
    slot[].grouped = False
    slot[].summary = List[List[Float64]]()
    slot[].state_shapes = List[Int64]()
    slot[].left = List[ArcPointer[MemberLeft]]()


def _there(slot: _SlotPtr, k: Int) -> Bool:
    """Whether array k of the run (site k, or float field k - MODEL_MAX_SITES) lies in a slot of this state's own."""
    return k < len(slot[].left) and slot[].left[k][].slot.given()


def _home(slot: _SlotPtr, k: Int) raises:
    """Array k of the run (`_there`) as host words the state keeps, brought home once a run, counted: for a caller that reads
    draws on the host (a RESULT, the digest, a save). The slot stays, so a later reader on the device finds it."""
    if not _there(slot, k):
        return
    var field = k - MODEL_MAX_SITES
    if (len(slot[].sites[k]) if field < 0 else len(slot[].extra_f[field])) > 0:
        return
    ref there = slot[].left[k][].slot
    var words = List[Float32](length=max(there.rows * there.cols, 1), fill=Float32(0.0))
    member_handoff_read(there, Int(words.unsafe_ptr()))
    if field < 0:
        slot[].sites[k] = words^
    else:
        slot[].extra_f[field] = words^


def _mint(words: _F64P, count: Int, kind: Int) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock; a default state is run-clear)."""
    var state = BayesMemberSlot()
    state.kind = kind
    var params = List[Float64](unsafe_uninit_length=count)
    if count > 0:
        unsafe_memcpy(dest=params.unsafe_ptr(), src=words, count=count)  # the NEW words, data included: one copy
    state.params = params^
    return _STORE.mint(state^)


# ---------------------------------------------------------------- the words a run reads


@fieldwise_init
struct _Arr(ImplicitlyCopyable, Movable):
    """One target array: given (not None), its first word, its element count, its columns (0: a vector)."""
    var given: Bool
    var start: Int
    var count: Int
    var cols: Int


def _target_arrays(w: List[Float64], m0: Int, head: Int, end: Int) raises -> Tuple[_Arr, _Arr]:
    """The target's two arrays (bayes/bayes_schema.mojo: three words each at m0 + 1 and m0 + 4, their values after the
    target's head in parameter order)."""
    var at = m0 + head
    var found = List[_Arr](length=2, fill=_Arr(False, 0, 0, 0))
    for a in range(2):  # small-loop(the target's two arrays)
        var base = m0 + 1 + 3 * a
        if w[base] == 0.0:
            continue
        var count = Int(w[base + 1])
        if count < 0 or at + count > end:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Bayes target's array overruns its words")
        found[a] = _Arr(True, at, count, Int(w[base + 2]))
        at += count
    return (found[0], found[1])


def _widen_f64(src: Int, dst: Int, count: Int):
    """`count` float32 words at `src` widened (exactly) to float64 at `dst`, one task per chunk of words over the
    host's cores (the door's admitted_typed_c "<f8" of a float32 array)."""
    if count <= 0:
        return
    var units = host_predict_task_count_work(count, count)
    if units < 1:
        units = 1
    var chunk = host_predict_chunk(count, units)

    def task(unit: Int) {imm src, imm dst, imm chunk, imm count}:
        var s = _F32P(unsafe_from_address=src)
        var t = _F64P(unsafe_from_address=dst)
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's words
            t[unsafe_offset=i] = Float64(s[unsafe_offset=i])

    host_parallelize(task, units)


def _cast_f32(src: Int, dst: Int, count: Int):
    """`count` float64 words at `src` rounded to float32 at `dst` (round to nearest even: numpy's astype, the door's
    admitted_typed_c cast), one task per chunk of words over the host's cores."""
    if count <= 0:
        return
    var units = host_predict_task_count_work(count, count)
    if units < 1:
        units = 1
    var chunk = host_predict_chunk(count, units)

    def task(unit: Int) {imm src, imm dst, imm chunk, imm count}:
        var s = _F64P(unsafe_from_address=src)
        var t = _F32P(unsafe_from_address=dst)
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's words
            t[unsafe_offset=i] = Float32(s[unsafe_offset=i])

    host_parallelize(task, units)


def _f32(w: List[Float64], a: _Arr, who: String, name: String) raises -> List[Float32]:
    """The door's `_f32` (bindings/bayes_mcmc_door.mojo:145-157): the array as float32 (one cast of each float64
    word, as the door's admitted_typed_c casts any numeric dtype), refused when any word is NaN or infinite."""
    var values = List[Float32](length=a.count if a.count > 0 else 1, fill=Float32(0.0))
    _cast_f32(Int(w.unsafe_ptr()) + 8 * a.start, Int(values.unsafe_ptr()), a.count)
    if a.count > 0 and not host_all_finite_f32(_F32P(unsafe_from_address=Int(values.unsafe_ptr())), a.count):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return values^


@always_inline
def _vector(a: _Arr) -> Bool:
    """A one-dimensional value (a list, a tuple, a vector, or an (n,) array): no columns word."""
    return a.cols == 0


@fieldwise_init
struct _Target(Movable):
    """The admitted target (the door's `_Model`): kind, n, p, intercept, the three scales, its two float32 buffers."""
    var kind: Int
    var n: Int
    var p: Int
    var intercept: Bool
    var s0: Float64
    var s1: Float64
    var s2: Float64
    var a: List[Float32]
    var b: List[Float32]


def _target(w: List[Float64], m0: Int, end: Int) raises -> _Target:
    """The door's `_model` (bindings/bayes_mcmc_door.mojo:208-266) over the target's words, in its order and words."""
    if m0 >= end or end - m0 < 1:
        raise Error(_MODEL_TEXT)
    var kind = Int(w[m0])
    if not bayes_is_model(kind) or bayes_head(kind) > end - m0:
        raise Error(_MODEL_TEXT)
    var head = bayes_head(kind)
    if kind == BAYES_SPEC_USER:
        # the plan the UserModel's hook lowered at its construction (bayes/bayes_schema.mojo `bayes_program_hook`)
        var words = Int(w[m0 + 1])
        if words < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UserModel specification carries no plan (its construction lowers the program)")
        var plan = member_words_take_f32(Int(w.unsafe_ptr()), m0 + BAYES_USER_HEAD, words)
        var dim = um_header(fp(Int(plan.unsafe_ptr())), UH_D)
        # (the door hands the plan as both buffers, `b` not read: bindings/bayes_mcmc_door.mojo:260-265; `_run`
        # names `a` twice)
        return _Target(MODEL_USER, words, dim, False, 1.0, 1.0, 1.0, plan^, List[Float32]())
    var arrays = _target_arrays(w, m0, head, end)
    var first = arrays[0]
    var second = arrays[1]
    if kind == BAYES_SPEC_MVN:
        var who = String("MultivariateNormalModel")
        var loc = _f32(w, first, who, "loc")
        var cov = _f32(w, second, who, "covariance_matrix")
        if not _vector(first) or first.count < 1:
            raise Error("ValueError: MultivariateNormalModel: loc must be one-dimensional with at least one value")
        var k = first.count
        var rows = second.count // second.cols if second.cols > 0 else 0
        if second.cols != k or rows != k:
            raise Error("ValueError: MultivariateNormalModel: covariance_matrix must have shape (" + String(k) + ", "
                + String(k) + ")")
        return _Target(MODEL_MVN, 0, k, False, 1.0, 1.0, 1.0, loc^, cov^)
    if kind == BAYES_SPEC_LINREG or kind == BAYES_SPEC_LOGREG:
        var who = String("LinearRegressionModel") if kind == BAYES_SPEC_LINREG else String("LogisticRegressionModel")
        var x = _f32(w, first, who, "X")
        var y = _f32(w, second, who, "y")
        if _vector(first) or first.count < 1:
            raise Error("ValueError: " + who + ": X must be two-dimensional (n_samples, n_features), not empty")
        var p = first.cols
        var n = first.count // p
        if second.count != n or (not _vector(second) and second.cols != 1):
            raise Error("ValueError: " + who + ": y must hold one value per row of X (" + String(n) + ")")
        if kind == BAYES_SPEC_LOGREG:
            bayes_check_labels(Int(y.unsafe_ptr()), n)  # the door's RUN (bayes/door_run.mojo)
        var intercept = w[m0 + _M_INTERCEPT] != 0.0
        var s2 = w[m0 + _M_S2] if kind == BAYES_SPEC_LINREG else 1.0
        return _Target(MODEL_LINREG if kind == BAYES_SPEC_LINREG else MODEL_LOGREG, n, p, intercept,
                       w[m0 + _M_S0], w[m0 + _M_S1], s2, x^, y^)
    var who = String("HierarchicalNormalModel")
    var y = _f32(w, first, who, "y")
    var s = _f32(w, second, who, "sigma")
    if not _vector(first) or first.count < 1:
        raise Error("ValueError: HierarchicalNormalModel: y must be one-dimensional with at least one group")
    var nj = first.count
    if not _vector(second) or second.count != nj:
        raise Error("ValueError: HierarchicalNormalModel: sigma must hold one value per group (" + String(nj) + ")")
    bayes_check_sigma(Int(s.unsafe_ptr()), nj)  # the door's RUN (bayes/door_run.mojo)
    return _Target(MODEL_HIER, 0, nj, False, 1.0, w[m0 + _H_S1], w[m0 + _H_S2], y^, s^)


from core.member_call_words import member_option as _option


def _site_block(kind: Int, t: Int, inputs: Int) -> Int:
    """The FAMILY block (and RESULT name) of site t of a target (the door's `_site_name`, bindings/bayes_mcmc_door.mojo
    :72-87; a UserModel's default names: theta for one input, theta_0 .. for several, bayes_usermodel_door.mojo:30-36)."""
    if kind == MODEL_MVN:
        return BAYES_B_X
    if kind == MODEL_HIER:
        return BAYES_B_MU + t
    if kind == MODEL_USER:
        return BAYES_B_THETA if inputs == 1 else BAYES_B_THETA0 + t
    return BAYES_B_COEF + t


def _site_sizes(model: _Target, mut inputs: Int) -> List[Int]:
    """The size of each of the target's four sites (0: absent) and, for a UserModel, its program's input count
    (`inputs`, else 0): the run's layout, read once per run and once per IMPORT (lane lack-a3 split it out of `_run`
    unchanged)."""
    var sizes = model_sites(model.kind, model.p, model.intercept)
    inputs = 0
    if model.kind == MODEL_USER:
        var plan_addr = Int(model.a.unsafe_ptr())
        inputs = um_header(fp(plan_addr), UH_NIN)
        for t in range(MODEL_MAX_SITES):  # small-loop(the four sites)
            sizes[t] = user_site_size(plan_addr, t)
    return sizes^


# ---------------------------------------------------------------- the samplers' own words


def _own_array(w: List[Float64], base: Int, start: Int, end: Int, who: String) raises -> _Arr:
    """A sampler's array: three words at `base` (given, count, columns), its values from `start`."""
    if w[base] == 0.0:
        return _Arr(False, start, 0, 0)
    var count = Int(w[base + 1])
    if count < 0 or start + count > end:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: " + who + "'s array overruns its words")
    return _Arr(True, start, count, Int(w[base + 2]))


def _finite_values(w: List[Float64], a: _Arr, who: String, name: String) raises -> List[Float64]:
    """An array's values, refused when one is NaN or infinite."""
    var values = List[Float64](capacity=a.count)
    for i in range(a.count):  # small-loop(a sampler's constants, once per run)
        var v = w[a.start + i]
        if v - v != 0.0:
            raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
        values.append(v)
    return values^


def _sweep_words(w: List[Float64], s0: Int, model: _Target, d: Int) raises -> List[Float32]:
    """Gibbs' constants (bayes/samplers.mojo PL_AUX): each coordinate's kernel, then the end of its site. The sites are the
    blocks the sampler moves (bayes/models.mojo `model_blocks`; a program's inputs)."""
    var sizes = model_blocks(model.kind, model.p, model.intercept)
    if model.kind == MODEL_USER:
        for t in range(MODEL_MAX_SITES):  # small-loop(the program's inputs, at most four)
            sizes[t] = user_site_size(Int(model.a.unsafe_ptr()), t)
    var given = Int(w[s0 + _G_KERNELS])
    var every = given >= BAYES_EVERY_SITE
    var named = given % BAYES_EVERY_SITE
    var kernels = List[Float32](capacity=2 * d)
    var ends = List[Float32](capacity=d)
    var sites = 0
    var end = 0
    for t in range(MODEL_MAX_SITES):  # small-loop(the four blocks)
        if sizes[t] == 0:
            continue
        var conjugate = model_block_conjugate(model.kind, t)
        var kernel = SWEEP_CONJUGATE if conjugate else SWEEP_SLICE
        if given != 0:
            var digit = named % 8 if every else (named >> (3 * sites)) % 8
            if digit == 0:
                raise Error("ValueError: Gibbs: site_kernels names " + String(sites) + " kernels and the model has more sites")
            kernel = digit - 1
        if kernel == SWEEP_CONJUGATE and not conjugate:
            var block = BAYES_B_ETA if model.kind == MODEL_HIER and t == 2 else _site_block(model.kind, t, 0)
            raise Error("ValueError: Gibbs: the full conditional of " + bayes_site_name(block) + " is not normal in this "
                + "model; use 'slice' or 'random_walk' for it")
        end += sizes[t]
        for _ in range(sizes[t]):  # small-loop(one word a coordinate, once per run)
            kernels.append(Float32(kernel))
            ends.append(Float32(end))
        sites += 1
    if given != 0 and not every and (named >> (3 * sites)) != 0:
        raise Error("ValueError: Gibbs: site_kernels names more kernels than the model's " + String(sites) + " sites")
    kernels.extend(Span(ends))
    return kernels^


def _ladder_words(w: List[Float64], s0: Int, tail: Int, end: Int) raises -> List[Float32]:
    """ParallelTempering's constants: the inverse temperatures (1, 1/2, 1/4, 1/8 when none are given), then each
    replica's proposal scale, scale / sqrt(beta)."""
    var who = String("ParallelTempering")
    var given = _own_array(w, s0 + _T_LADDER, tail, end, who)
    var betas: List[Float64] = [1.0, 0.5, 0.25, 0.125]
    if given.given:
        betas = _finite_values(w, given, who, "inverse_temperatures")
    if len(betas) < 1 or len(betas) > _LADDER_MOST or betas[0] != 1.0:
        raise Error("ValueError: ParallelTempering: inverse_temperatures must be 1 to " + String(_LADDER_MOST)
            + " values, the first of them 1")
    var words = List[Float32](capacity=2 * len(betas))
    for r in range(len(betas)):  # small-loop(the replicas)
        if not (betas[r] > 0.0) or (r > 0 and not (betas[r] < betas[r - 1])):
            raise Error("ValueError: ParallelTempering: inverse_temperatures must be positive and decrease")
        words.append(Float32(betas[r]))
    for r in range(len(betas)):  # small-loop(the replicas)
        words.append(Float32(w[s0 + _S_STEP] / dsqrt64(betas[r])))
    return words^


def _own_words(w: List[Float64], s0: Int, tail: Int, s_kind: Int, d: Int, mut model: _Target, mut q: McmcRequest,
               mut eps0: Float64, mut scale: Float64, mut nsteps: Int, mut depth: Int) raises:
    """The plan words of the slice samplers, Gibbs, the stochastic-gradient samplers and parallel tempering from their
    specification (bayes/bayes_schema.mojo), and their constants put behind the model's words in data buffer `a`. `tail`:
    where the sampler's own arrays start, behind its model. Once per run."""
    var algo = s_kind - BAYES_SAMPLER_SHIFT
    var who = _kind_name(s_kind)
    var constants = List[Float32]()
    if algo == ALGO_SLICE:
        q.plan[PL_STEPS_OUT] = Int64(Int(w[s0 + _S_STEPS_OUT]))
    elif algo == ALGO_ELLIPTICAL:
        eps0 = 1.0  # it has no step
        var mean = _own_array(w, s0 + _E_MEAN, tail, len(w), who)
        var cov = _own_array(w, s0 + _E_COV, tail + mean.count, len(w), who)
        if mean.count != d or not _vector(mean):
            raise Error("ValueError: EllipticalSliceSampler: mean must have shape (" + String(d)
                + ",): one value an unconstrained parameter")
        if cov.count != d * d or cov.cols != d:
            raise Error("ValueError: EllipticalSliceSampler: cov must have shape (" + String(d) + ", " + String(d) + ")")
        constants = gaussian_factor(_finite_values(w, mean, who, "mean"), _finite_values(w, cov, who, "cov"), d)
    elif algo == ALGO_GIBBS:
        q.plan[PL_STEPS_OUT] = Int64(Int(w[s0 + _S_STEPS_OUT]))
        scale = w[s0 + _G_SCALE]
        nsteps = d
        constants = _sweep_words(w, s0, model, d)
    elif algo == ALGO_TEMPERING:
        scale = w[s0 + _S_STEP]
        constants = _ladder_words(w, s0, tail, len(w))
        nsteps = len(constants) // 2
        depth = ladder_depth(d, nsteps)
    else:
        nsteps = 1
        if w[s0 + _D_BATCH] != 0.0:
            var size = Int(w[s0 + _D_BATCH + 1])
            if not model_has_rows(model.kind):
                raise Error("ValueError: " + who + ": batch_size needs a model over rows of data (LinearRegressionModel or "
                    + "LogisticRegressionModel); pass batch_size=None")
            if size > model.n:
                raise Error("ValueError: " + who + ": batch_size must be at most the model's " + String(model.n) + " rows, got "
                    + String(size))
            q.plan[PL_BATCH] = Int64(size)
        q.plan[PL_DECAY] = word_of(Float32(w[s0 + _D_DECAY]))
        q.plan[PL_OFFSET] = word_of(Float32(w[s0 + _D_OFFSET]))
        q.plan[PL_TEMPERATURE] = word_of(Float32(w[s0 + _D_TEMPERATURE]))
        if algo == ALGO_SGHMC:
            nsteps = Int(w[s0 + _D_STEPS])
            if w[s0 + _D_BETA] > w[s0 + _D_ALPHA]:
                raise Error("ValueError: SGHMC: beta must be at most alpha, the friction it is taken from")
            q.plan[PL_ALPHA] = word_of(Float32(w[s0 + _D_ALPHA]))
            q.plan[PL_BETA] = word_of(Float32(w[s0 + _D_BETA]))
    q.plan[PL_AUX] = Int64(model_data_words(model.kind, model.n, model.p, False))
    q.plan[PL_AUX_COUNT] = Int64(len(constants))
    model.a.extend(Span(constants))
    if algo == ALGO_GIBBS and model.kind == MODEL_LINREG:
        # the room of the regression's sufficient statistics, which the run fills before its chains (bayes/gram.mojo)
        q.plan[PL_GRAM] = Int64(1)
        model.a.resize(len(model.a) + gram_words(model.p, model.intercept), Float32(0.0))


# ---------------------------------------------------------------- MCMC.run


def _run(slot: _SlotPtr, call: _CallPtr) raises:
    """MCMC.run (bindings/bayes_mcmc_door.mojo `bayes_mcmc_run` :312-519): the admission in the door's order, one
    request, RUN on the route's column, the outputs kept by the state."""
    ref w = slot[].params
    var end = len(w)
    if end < BAYES_MCMC_HEAD:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MCMC member takes " + String(BAYES_MCMC_HEAD) + " NEW words")
    # the sampler (its specification's words after MCMC's head)
    var s0 = BAYES_MCMC_HEAD
    var s_count = Int(w[_W_SAMPLER])
    if s_count < 1 or s0 + s_count > end:
        raise Error(_SAMPLER_TEXT)
    var s_kind = Int(w[s0])
    if not bayes_is_sampler(s_kind) or bayes_head(s_kind) > s_count:
        raise Error(_SAMPLER_TEXT)
    var algo = s_kind - BAYES_SAMPLER_SHIFT
    var num_warmup = Int(w[_W_WARMUP])
    var num_samples = Int(w[_W_SAMPLES])
    var chains = Int(w[_W_CHAINS])
    var thin = Int(w[_W_THIN])
    var kept = num_samples // thin if thin > 0 else 0
    if kept < 1:
        raise Error("ValueError: MCMC: num_samples // thinning must be at least 1 (num_samples " + String(num_samples)
            + ", thinning " + String(thin) + ")")
    # the target (its specification's words after the sampler's head)
    var m0 = s0 + bayes_head(s_kind)
    var m_count = Int(w[s0 + _S_MODEL])
    if m_count < 1 or m0 + m_count > s0 + s_count:
        raise Error(_MODEL_TEXT)
    var model = _target(w, m0, m0 + m_count)
    var d = model_dim(model.kind, model.n, model.p, model.intercept)
    # the sampler's parameters (checked when the specification was made)
    var eps0 = 1.0
    var adapt_step = False
    var adapt_mass = False
    var dense = False
    var target = 0.8
    var depth = 0
    var nsteps = 0
    var traj = 6.283185307179586
    var scale = 1.0
    if algo == ALGO_RWM:
        scale = w[s0 + _S_STEP]
        adapt_step = w[s0 + _R_ADAPT] != 0.0
        target = w[s0 + _R_TARGET]
    elif algo >= ALGO_SLICE:
        eps0 = w[s0 + _S_STEP]  # (the rest of their words: `_own_words` below)
    else:
        eps0 = w[s0 + _S_STEP]
        adapt_step = w[s0 + _S_ADAPT_STEP] != 0.0
        adapt_mass = w[s0 + _S_ADAPT_MASS] != 0.0
        dense = w[s0 + _S_DENSE] != 0.0
        target = w[s0 + _S_TARGET]
        if algo == ALGO_NUTS:
            depth = Int(w[s0 + _S_DEPTH])
        elif algo == ALGO_MALA:  # one leapfrog step of sqrt(2 tau) (bayes/samplers.mojo `hmc_transition`)
            nsteps = 1
            eps0 = dsqrt64(2.0 * eps0)
        elif w[s0 + _S_NSTEPS_GIVEN] != 0.0:
            nsteps = Int(w[s0 + _S_NSTEPS])
        else:
            traj = w[s0 + _S_TRAJ]
    # the call's arguments (rng_key's kind and sign were checked by the reader)
    var seed = Int(_option(call, _O_SEED_LO, 0.0)) | (Int(_option(call, _O_SEED_HI, 0.0)) << 32)
    # extra_fields' names were checked by the reader (bayes/bayes_schema.mojo `bayes_extra_fields_hook`); the run
    # computes every field (bayes/run.mojo), get_extra_fields answers 'diverging' and these
    var extra_mask = Int(_option(call, _O_EXTRA, 0.0))
    var init_list = List[Float32]()
    var has_init = _option(call, _O_INIT, 0.0) != 0.0
    if has_init:
        var ic = Int(_option(call, _O_INIT + 1, 0.0))
        var icols = Int(_option(call, _O_INIT + 2, 0.0))
        var ib = List[Float32](length=ic if ic > 0 else 1, fill=Float32(0.0))
        _cast_f32(call[].params + 8 * _RUN_OPTIONS, Int(ib.unsafe_ptr()), ic)  # the door's `_f32` cast
        if ic > 0 and not host_all_finite_f32(_F32P(unsafe_from_address=Int(ib.unsafe_ptr())), ic):
            raise Error("ValueError: MCMC: init_params must be finite (NaN or infinity found)")
        if icols == 0 and ic == d:
            init_list = bayes_init_points(Int(ib.unsafe_ptr()), d, chains, True)
        elif icols == d and ic == chains * d:
            init_list = bayes_init_points(Int(ib.unsafe_ptr()), d, chains, False)
        else:
            raise Error("ValueError: MCMC.run: init_params must have shape (" + String(d) + ",) or ("
                + String(chains) + ", " + String(d) + ") (the unconstrained parameters)")
        _ = len(ib)  # read through its address above
    # the outputs (the run writes every word), kept by the state
    _clear_run(slot)
    var inputs = 0
    var sizes = _site_sizes(model, inputs)  # (lane lack-a3: the layout's one body, shared with IMPORT)
    if model.kind == MODEL_USER:
        # lane wiring-rows (parity-main G12 W7): the UserModel's param_names (bayes/bayes_schema.mojo
        # `bayes_param_names_hook`), checked here as the door read them at run (bindings/bayes_usermodel_door.mojo:39-51)
        _check_user_names(_user_names(w, m0, m0 + m_count), inputs)
    var draws = chains * kept
    var q = McmcRequest()
    if algo >= ALGO_SLICE:
        _own_words(w, s0, m0 + m_count, s_kind, d, model, q, eps0, scale, nsteps, depth)
    q.plan[PL_ALGO] = Int64(ALGO_HMC if algo == ALGO_MALA else algo)
    q.plan[PL_LANGEVIN] = Int64(1) if algo == ALGO_MALA else Int64(0)
    q.plan[PL_ENERGY] = Int64(1) if (extra_mask & BAYES_EXTRA_ENERGY) != 0 else Int64(0)
    q.plan[PL_KIND] = Int64(model.kind)
    q.plan[PL_N] = Int64(model.n)
    q.plan[PL_P] = Int64(model.p)
    q.plan[PL_D] = Int64(d)
    q.plan[PL_INTERCEPT] = Int64(1) if model.intercept else Int64(0)
    q.plan[PL_S0] = word_of(Float32(model.s0))
    q.plan[PL_S1] = word_of(Float32(model.s1))
    q.plan[PL_S2] = word_of(Float32(model.s2))
    q.plan[PL_CHAINS] = Int64(chains)
    q.plan[PL_WARMUP] = Int64(num_warmup)
    q.plan[PL_SAMPLES] = Int64(num_samples)
    q.plan[PL_THIN] = Int64(thin)
    q.plan[PL_KEPT] = Int64(kept)
    q.plan[PL_SEED_LO] = Int64(seed & 0xFFFFFFFF)
    q.plan[PL_SEED_HI] = Int64((seed >> 32) & 0xFFFFFFFF)
    q.plan[PL_EPS0] = word_of(Float32(eps0))
    q.plan[PL_ADAPT_STEP] = Int64(1) if adapt_step else Int64(0)
    q.plan[PL_ADAPT_MASS] = Int64(1) if adapt_mass else Int64(0)
    q.plan[PL_TARGET] = word_of(Float32(target))
    q.plan[PL_DEPTH] = Int64(depth)
    q.plan[PL_NSTEPS] = Int64(nsteps)
    q.plan[PL_TRAJ] = word_of(Float32(traj))
    q.plan[PL_SCALE] = word_of(Float32(scale))
    q.plan[PL_HAS_INIT] = Int64(1) if has_init else Int64(0)
    q.plan[PL_DENSE] = Int64(1) if dense else Int64(0)
    q.plan[PL_STRIDE] = Int64(workspace_stride(d, depth, dense))
    if model.kind == MODEL_USER:  # each chain's scratch (2 S words) after the sampler's words (the door's)
        q.plan[PL_STRIDE] = Int64(workspace_stride(d, depth, dense) + user_scratch_words(Int(model.a.unsafe_ptr())))
    q.a = Int(model.a.unsafe_ptr())
    q.b = Int(model.b.unsafe_ptr()) if model.kind != MODEL_USER else q.a
    q.init = Int(init_list.unsafe_ptr()) if has_init else 0
    var sites = List[List[Float32]]()
    var blocks = List[Int](length=MODEL_MAX_SITES, fill=-1)
    # a GPU library leaves the draws and the float fields in slots of this state's own (lane w1395); `_home` brings one to a
    # caller that asks for it on the host. Before, every one came home in the run
    var stays = member_handoff_route(call[].route)
    var left = List[ArcPointer[MemberLeft]]()
    for t in range(MODEL_MAX_SITES):  # driver-loop: over the model's named outputs (at most four)
        if sizes[t] == 0:
            sites.append(List[Float32]())
            if stays:
                left.append(ArcPointer(MemberLeft(MemberHandoff())))
            continue
        if stays:
            sites.append(List[Float32]())
            left.append(ArcPointer(MemberLeft(member_handoff_new(call[].route, draws, sizes[t]))))
            q.site[t] = member_x_word(left[t][].slot.view())
        else:
            sites.append(List[Float32](length=draws * sizes[t] if draws * sizes[t] > 0 else 1, fill=Float32(0.0)))
            q.site[t] = Int(sites[t].unsafe_ptr())
        q.size[t] = sizes[t]
        blocks[t] = _site_block(model.kind, t, inputs)
    var extra_f = List[List[Float32]]()
    for f in range(EF_COUNT):  # driver-loop: over the float extra fields
        if stays:
            extra_f.append(List[Float32]())
            left.append(ArcPointer(MemberLeft(member_handoff_new(call[].route, draws, 1))))
            q.ef[f] = member_x_word(left[MODEL_MAX_SITES + f][].slot.view())
        else:
            extra_f.append(List[Float32](length=draws if draws > 0 else 1, fill=Float32(0.0)))
            q.ef[f] = Int(extra_f[f].unsafe_ptr())
    var extra_i = List[List[Int64]]()
    for f in range(EI_COUNT):  # driver-loop: over the integer extra fields
        extra_i.append(List[Int64](length=draws if draws > 0 else 1, fill=Int64(0)))
        q.ei[f] = Int(extra_i[f].unsafe_ptr())
    var pos = List[Float32](length=chains * d if chains * d > 0 else 1, fill=Float32(0.0))
    var step = List[Float32](length=chains if chains > 0 else 1, fill=Float32(0.0))
    var invm = List[Float32](length=max(chains * d * (d if dense else 1), 1), fill=Float32(0.0))
    q.out_pos = Int(pos.unsafe_ptr())
    q.out_step = Int(step.unsafe_ptr())
    q.out_invm = Int(invm.unsafe_ptr())
    # RUN: the host column's run_host, or the GPU image's table (the door's `bayes_run`)
    var words = q.write()
    if call[].route.vendor == 0:
        run_host(words.address(), words.count())
    else:
        var addresses: List[Int] = [words.address()]
        var counts: List[Int] = [words.count()]
        _ = entry_ref_call(call[].route.entry, BAYES_OP_DEVICE_RUN, addresses, counts, List[Float64]())
    _ = words.count()  # read in place by the run above
    _ = len(init_list)
    _ = len(model.a)
    _ = len(model.b)
    # the state keeps the run (the door's PACK)
    slot[].sites = sites^
    slot[].site_size = sizes^
    slot[].site_block = blocks^
    slot[].extra_f = extra_f^
    slot[].extra_i = extra_i^
    slot[].left = left^
    slot[].pos = pos^
    slot[].step = step^
    slot[].invm = invm^
    var s = List[Float64](length=BAYES_SCALAR_COUNT, fill=0.0)
    s[0] = Float64(chains)
    s[1] = Float64(kept)
    s[2] = Float64(d)
    s[3] = Float64(model.kind)
    s[4] = Float64(algo)
    s[5] = Float64(inputs)
    # (lane lack-a3) word 6, was reserved 0: run(extra_fields=...)'s mask, so a state IMPORTed from the walk answers
    # get_extra_fields as this one (bits change: the scalars block, and so the digest, carries it)
    s[6] = Float64(extra_mask)
    s[7] = 1.0 if dense else 0.0
    slot[].scalars = s^
    slot[].extra_mask = extra_mask
    slot[].fitted = True


# ---------------------------------------------------------------- the blocks


def _stored(slot: _SlotPtr) raises:
    """The door's `_stored` (bindings/bayes_mcmc_door.mojo:545-549)."""
    if not slot[].fitted:
        raise Error("RuntimeError: MCMC: no samples yet; call run() first")


def _dense(slot: _SlotPtr) -> Bool:
    """Whether the run's inverse mass is a matrix per chain (dense_mass=True)."""
    return slot[].scalars[7] != 0.0


def _site_vector(kind: Int, t: Int) -> Bool:
    """Whether site t keeps its own axis (a vector parameter) or is one value per draw: the door's `_site_vector`
    (bindings/bayes_mcmc_door.mojo:90-98)."""
    if kind == MODEL_USER or kind == MODEL_MVN:
        return True
    if kind == MODEL_HIER:
        return t >= 2
    return t == 0


def _summary(slot: _SlotPtr, call: _CallPtr) raises:
    """MCMC.summary (bindings/bayes_diag_door.mojo `bayes_summary` with from_mcmc: the stored (chain, draw, ...)
    samples, `var_names` each a key of them, then per name the door's `_draws` checks and the family's summary body
    on this state's column: bayes/diagnostics.mojo `diag_run` on the host cores, the GPU image's typed table
    operation BAYES_OP_DEVICE_DIAG on a GPU column: the body lane F6b's function entry calls, bayes/host_entry.mojo).
    The columns are kept per site block for the RESULT's export (FAMILY + BAYES_B_SUMMARY + block * 8 + column)."""
    var who = String("mojolearn.bayes.summary")
    var mask = Int(_option(call, 0, 0.0))  # 0: every site; bit BAYES_SITE_COUNT alone: an empty var_names
    if (mask & BAYES_SUMMARY_USER_NAMES) != 0:
        # lane leftovers-b (wiring-rows doubt G12 W7): names that are no site name, packed by the hook after the mask
        # ([count, byte count, the names NUL-ended]): a UserModel's param_names name its site (origin/main's samples
        # dict was keyed by them, bindings/bayes_diag_door.mojo:214-224); any other is refused in the door's words.
        # Once per summary, over the few names given
        mask &= ~BAYES_SUMMARY_USER_NAMES
        var count = Int(_option(call, 1, 0.0))
        var nbytes = Int(_option(call, 2, 0.0))
        if count < 1 or nbytes < count or 3 + member_words_byte_slots(nbytes) > call[].param_count:
            raise Error("mojolearn: internal error (please report it): summary's var_names words are short")
        var users = _target_user_names(slot[].params)
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=call[].params + 8 * 3)
        var start = 0
        for b in range(nbytes):  # small-loop(the names' bytes: a few dozen)
            if src[unsafe_offset=b] != 0:
                continue
            var name = String(StringSlice(unsafe_from_utf8=Span(unsafe_ptr=src.unsafe_offset(start), length=b - start)))
            start = b + 1
            var block = _user_name_block(users, name)
            if block < 0:
                raise Error("ValueError: " + who + ": var_names names " + name + ", which is not in the data")
            mask |= 1 << block
    var chains = Int(slot[].scalars[0])
    var draws = Int(slot[].scalars[1])
    # every name given is a key of the samples, before any work (the door's `_names`, :214-224)
    for b in range(BAYES_SITE_COUNT):  # small-loop(the twelve site names)
        if ((mask >> b) & 1) == 0:
            continue
        var present = False
        for t in range(len(slot[].site_block)):  # small-loop(the four sites)
            present = present or slot[].site_block[t] == b
        if not present:
            raise Error("ValueError: " + who + ": var_names names " + bayes_site_name(b) + ", which is not in the data")
    var out = List[List[Float64]](length=BAYES_SITE_COUNT * SUM_COUNT, fill=List[Float64]())
    for t in range(len(slot[].site_block)):  # driver-loop: over the target's sites (at most four)
        var b = slot[].site_block[t]
        if b < 0 or (mask != 0 and ((mask >> b) & 1) == 0):
            continue
        var name = bayes_site_name(b)
        var k = slot[].site_size[t]
        var count = chains * draws * k
        # the door's `_draws` (:119-138): its checks in its order and words, then the stored float32 draws as float64 (C order
        # (m, n, k): the state keeps them chain-major). Draws that lie in the state's slot are tested, widened and read there
        # (lane w1395; `src` is then the slot's word: bayes/diag_device.mojo); before, they went up again as float64
        if chains < 1 or draws < 4:
            raise Error("ValueError: " + who + ": " + name + " needs at least one chain and 4 draws, got shape ("
                + String(chains) + ", " + String(draws) + ", ...)")
        if k < 1:
            raise Error("ValueError: " + who + ": " + name + " has no parameters")
        var there = _there(slot, t)
        var data = List[Float64]()
        var finite = True
        var src = 0
        if there:
            var view = slot[].left[t][].slot.view()
            finite = member_handoff_finite(call[].route, view)
            src = member_x_word(view)
        else:
            data = List[Float64](length=count, fill=0.0)
            _widen_f64(Int(slot[].sites[t].unsafe_ptr()), Int(data.unsafe_ptr()), count)
            src = Int(data.unsafe_ptr())
            finite = host_all_finite_f64(_F64P(unsafe_from_address=src), count)
        if not finite:
            raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
        var values = List[Float64](length=k * SUM_COUNT, fill=0.0)
        var dst = Int(values.unsafe_ptr())
        if call[].route.vendor == 0:
            diag_run(DIAG_SUMMARY, 0, False, UInt64(0), UInt64(0), src, chains, draws, k, dst)
        else:
            var words: List[Int64] = [Int64(DIAG_SUMMARY), Int64(0), Int64(0), Int64(src), Int64(chains),
                                      Int64(draws), Int64(k), Int64(dst), Int64(0), Int64(0)]
            var addresses: List[Int] = [Int(words.unsafe_ptr())]
            var counts: List[Int] = [_DIAG_WORDS]
            _ = entry_ref_call(call[].route.entry, BAYES_OP_DEVICE_DIAG, addresses, counts, List[Float64]())
            _ = len(words)  # read in place by the device entry above
        _ = len(data)  # read through its address above
        for c in range(SUM_COUNT):  # driver-loop: over the summary's seven columns
            var column = List[Float64](length=k, fill=0.0)
            for j in range(k):  # small-loop(the site's parameters: one word each, column c)
                column[j] = values[j * SUM_COUNT + c]
            out[b * SUM_COUNT + c] = column^
    slot[].summary = out^


def _query(slot: _SlotPtr, call: _CallPtr) raises:
    """get_samples / get_extra_fields / summary: the RESULT is the blocks the state holds (read by their export right
    after this call). group_by_chain (option word 0) chooses the shapes the export answers (`_export`); summary
    computes its columns now."""
    if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        raise Error("TypeError: an MCMC member's predict is a query (get_samples 1, get_extra_fields 2, summary 3)")
    var query = call[].block
    if query != BAYES_QUERY_SAMPLES and query != BAYES_QUERY_EXTRA and query != BAYES_QUERY_SUMMARY:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MCMC member has no query " + String(query))
    _stored(slot)
    if query == BAYES_QUERY_SUMMARY:
        _summary(slot, call)
        return
    slot[].grouped = _option(call, 0, 0.0) != 0.0


def _walk(slot: _SlotPtr) -> List[Int]:
    """The fitted FAMILY blocks in MEMBER_BLOCK_BY_INDEX order after SCALARS: the present sites, the extra fields,
    the last state."""
    var walk = List[Int]()
    for t in range(len(slot[].site_block)):  # small-loop(the four sites)
        if slot[].site_block[t] >= 0:
            walk.append(slot[].site_block[t])
    for b in range(BAYES_B_DIVERGING, BAYES_B_DEPTH + 1):  # small-loop(the five extra fields)
        walk.append(b)
    walk.append(BAYES_B_Z)
    walk.append(BAYES_B_STEP_SIZE)
    walk.append(BAYES_B_INV_MASS)
    return walk^


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one block; the slot owns the words until this state's next run or free. A site name the model has
    not is ABSENT: `call.block` -1 and an empty view (SHARED NEED R1-E: the RESULT leaves it out, as Python's dict has
    no such key)."""
    _stored(slot)
    var walk = _walk(slot)
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > len(walk):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MCMC member has " + String(len(walk) + 1) + " fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + walk[block - 1]
    call[].out_cols = len(walk) + 1
    var chains = Int(slot[].scalars[0])
    var kept = Int(slot[].scalars[1])
    var draws = chains * kept
    var d = Int(slot[].scalars[2])
    var by_index = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    # a caller that keeps answers on the device (the core's mark: core/member_host_door.mojo `_result_exports`) is answered a
    # view of the slot, in the shape a host view would have; any other reads the words brought home. A UserModel's
    # param_names rename the RESULT's fields, which the core does of host fields alone: its draws come home
    var asked_there = call[].dst.home == MEMBER_HOME_HANDOFF and not by_index and len(_target_user_names(slot[].params)) == 0
    # THE RESULT SHAPES (SHARED NEED R1-I: an output of "shape": "member" takes its rank from the export's `steps`:
    # > 0 rank 3 (rows, steps, cols / steps), 0 rank 2, -1 rank 1). Python's (bindings/bayes_mcmc_door.mojo
    # :552-592): group_by_chain=False (chains * draws, size) for a vector site, (chains * draws,) for a scalar site and
    # an extra field; True (chains, draws, size), (chains, draws). The words are the same chain-major words either way.
    # A BY_INDEX walk (the digest, a save) reads every block flat, as the state keeps it.
    var grouped = slot[].grouped and not by_index
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, BAYES_SCALAR_COUNT, MEMBER_F64)
        call[].block = block
        return
    var k = block - MEMBER_BLOCK_FAMILY
    if k == BAYES_B_RENAMES and not by_index:
        # lane wiring-rows (parity-main G12 W7): the UserModel's (default name, param_names name) pairs, TEXT, made at
        # the read from the NEW words (empty: no renames); once per RESULT call of get_samples / summary
        slot[].renames = _renames(slot[].params)
        call[].dst = MemberMatrix(Int(slot[].renames.unsafe_ptr()), 1, len(slot[].renames), 5)  # TEXT
        call[].block = block
        return
    if k >= BAYES_B_SUMMARY and k < BAYES_B_SUMMARY + BAYES_SITE_COUNT * 8:
        # summary's column (FAMILY + 64 + site block * 8 + column), absent for a site the last summary did not read
        var site = (k - BAYES_B_SUMMARY) // 8
        var column = (k - BAYES_B_SUMMARY) % 8
        var at = site * SUM_COUNT + column
        if column >= SUM_COUNT or at >= len(slot[].summary) or len(slot[].summary[at]) == 0:
            call[].dst = MemberMatrix()
            call[].block = -1
            return
        var view = MemberMatrix(Int(slot[].summary[at].unsafe_ptr()), 1, len(slot[].summary[at]), MEMBER_F64)
        # rank 0 for a scalar site (Python's float: bindings/bayes_diag_door.mojo `_pack` :141-144), 1 for a vector one
        var vector = True
        for t in range(len(slot[].site_block)):  # small-loop(the four sites)
            if slot[].site_block[t] == site:
                vector = _site_vector(Int(slot[].scalars[3]), t)
        view.steps = -1 if vector else -2
        call[].dst = view
        call[].block = block
        return
    if k >= BAYES_B_X and k < BAYES_B_DIVERGING:
        for t in range(len(slot[].site_block)):  # small-loop(the four sites)
            if slot[].site_block[t] == k:
                var size = slot[].site_size[t]
                var vector = _site_vector(Int(slot[].scalars[3]), t)
                var stays = asked_there and _there(slot, t)
                var words = 0
                if stays:
                    words = slot[].left[t][].slot.slot
                else:
                    _home(slot, t)
                    words = Int(slot[].sites[t].unsafe_ptr())
                var view = MemberMatrix(words, draws, size, MEMBER_F32)
                if grouped:
                    view = MemberMatrix(words, chains, kept * size, MEMBER_F32)
                    view.steps = kept if vector else 0
                elif not by_index:
                    view.steps = 0 if vector else -1
                if stays:
                    view.home = MEMBER_HOME_HANDOFF
                call[].dst = view
                call[].block = block
                return
        call[].dst = MemberMatrix()
        call[].block = -1  # absent: this model has no such site
        return
    if k >= BAYES_B_DIVERGING and k <= BAYES_B_DEPTH and not by_index:
        # get_extra_fields: 'diverging' always, the others when run(extra_fields=...) named them (the door's
        # `bayes_get_extra` :578-584); absent otherwise (SHARED NEED R1-E)
        var bit = BAYES_EXTRA_DIVERGING
        if k == BAYES_B_ACCEPT:
            bit = BAYES_EXTRA_ACCEPT
        elif k == BAYES_B_ENERGY:
            bit = BAYES_EXTRA_ENERGY
        elif k == BAYES_B_STEPS:
            bit = BAYES_EXTRA_STEPS
        elif k == BAYES_B_DEPTH:
            bit = BAYES_EXTRA_DEPTH
        if bit != BAYES_EXTRA_DIVERGING and (slot[].extra_mask & bit) == 0:
            call[].dst = MemberMatrix()
            call[].block = -1
            return
    var rows = chains if grouped else draws
    var cols = kept if grouped else 1
    if k == BAYES_B_DIVERGING:
        call[].dst = MemberMatrix(Int(slot[].extra_i[0].unsafe_ptr()), rows, cols, MEMBER_I64)
    elif k == BAYES_B_ACCEPT or k == BAYES_B_ENERGY:
        var field = MODEL_MAX_SITES + k - BAYES_B_ACCEPT
        if asked_there and _there(slot, field):
            call[].dst = MemberMatrix(slot[].left[field][].slot.slot, rows, cols, MEMBER_F32)
            call[].dst.home = MEMBER_HOME_HANDOFF
        else:
            _home(slot, field)
            call[].dst = MemberMatrix(Int(slot[].extra_f[k - BAYES_B_ACCEPT].unsafe_ptr()), rows, cols, MEMBER_F32)
    elif k == BAYES_B_STEPS or k == BAYES_B_DEPTH:
        call[].dst = MemberMatrix(Int(slot[].extra_i[k - BAYES_B_STEPS + 1].unsafe_ptr()), rows, cols, MEMBER_I64)
    elif k == BAYES_B_Z:
        call[].dst = MemberMatrix(Int(slot[].pos.unsafe_ptr()), chains, d, MEMBER_F32)
    elif k == BAYES_B_STEP_SIZE:
        call[].dst = MemberMatrix(Int(slot[].step.unsafe_ptr()), 1, chains, MEMBER_F32)
    elif k == BAYES_B_INV_MASS:
        call[].dst = MemberMatrix(Int(slot[].invm.unsafe_ptr()), chains, d * d if _dense(slot) else d, MEMBER_F32)
    elif k >= BAYES_B_STATE_SHAPES and k < BAYES_B_STATE_SHAPES + 3 and not by_index:
        if len(slot[].state_shapes) == 0:  # once per run: one list whose words do not move until the next run
            slot[].state_shapes = [Int64(chains), Int64(d), Int64(chains), Int64(chains), Int64(d), Int64(d)]
        var which = k - BAYES_B_STATE_SHAPES
        var at = 0 if which == 0 else which + 1
        var rank = 2 if which == 0 else (1 if which == 1 else (3 if _dense(slot) else 2))
        call[].dst = MemberMatrix(Int(slot[].state_shapes.unsafe_ptr()) + 8 * at, 1, rank, MEMBER_I64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MCMC member has no fitted block " + String(block))
    if k >= BAYES_B_DIVERGING and k <= BAYES_B_DEPTH and not by_index and not grouped:
        call[].dst.steps = -1  # (chains * draws,): rank 1 (R1-I)
    call[].block = block


#: lane wiring-rows (parity-main G12 W7): the RESULT names of a UserModel's samples, TEXT "old\0new\0" pairs (the
#: default site name, then param_names' name), read by core/member_host_door.mojo `_result_exports` (the method's
#: rename block, core/schema/bayes.json); empty for any other target or without param_names. Export only
comptime BAYES_B_RENAMES = 200


def _user_names(w: List[Float64], m0: Int, end: Int) -> List[String]:
    """A UserModel target's param_names, packed after its plan by bayes/bayes_schema.mojo `bayes_param_names_hook`
    ([count, byte count, the names NUL-ended]); empty when none were given. Once per run or export."""
    var names = List[String]()
    if m0 + 1 >= end or Int(w[m0]) != BAYES_SPEC_USER:
        return names^
    var t = m0 + BAYES_USER_HEAD + member_words_f32_slots(Int(w[m0 + 1]))
    if t + 2 > end:
        return names^
    var count = Int(w[t])
    var nbytes = Int(w[t + 1])
    if count < 1 or nbytes < count or t + 2 + member_words_byte_slots(nbytes) > end:
        return names^
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(w.unsafe_ptr()) + 8 * (t + 2))
    var start = 0
    for b in range(nbytes):  # small-loop(the names' bytes: a few dozen)
        if src[unsafe_offset=b] == 0:
            # (capi `_c_text`'s form: the bytes viewed in place, copied once into the name)
            names.append(String(StringSlice(unsafe_from_utf8=Span(unsafe_ptr=src.unsafe_offset(start), length=b - start))))
            start = b + 1
    return names^


def _check_user_names(names: List[String], inputs: Int) raises:
    """The door's checks of param_names (bindings/bayes_usermodel_door.mojo:39-51): one name per program input, none
    repeated, in its words. None given (empty): the default names."""
    if len(names) == 0:
        return
    if len(names) != inputs:
        raise Error("ValueError: UserModel: param_names holds " + String(len(names)) + " names; the program has "
                    + String(inputs) + " inputs")
    for t in range(len(names)):  # small-loop(the program's inputs, at most four)
        for u in range(t):  # small-loop(the names before it)
            if names[u] == names[t]:
                raise Error("ValueError: UserModel: param_names repeats '" + names[t] + "'")


def _target_user_names(w: List[Float64]) -> List[String]:
    """The param_names of an MCMC's UserModel target (located as `_located_target` locates it); empty for any other
    target or without param_names. Once per RESULT call or summary."""
    var end = len(w)
    if end < BAYES_MCMC_HEAD:
        return List[String]()
    var s0 = BAYES_MCMC_HEAD
    var s_count = Int(w[_W_SAMPLER])
    if s_count < 1 or s0 + s_count > end or not bayes_is_sampler(Int(w[s0])):
        return List[String]()
    var m0 = s0 + bayes_head(Int(w[s0]))
    var m_count = Int(w[s0 + _S_MODEL])
    if m_count < 1 or m0 + m_count > s0 + s_count:
        return List[String]()
    return _user_names(w, m0, m0 + m_count)


def _user_name_block(names: List[String], name: String) -> Int:
    """The site block whose samples param_names calls `name` (theta for one input, else theta_t), -1 for none."""
    for t in range(len(names)):  # small-loop(the program's inputs, at most four)
        if names[t] == name:
            return BAYES_B_THETA if len(names) == 1 else 8 + t
    return -1


def _renames(w: List[Float64]) raises -> List[UInt8]:
    """The BAYES_B_RENAMES pairs of an MCMC's target (located as `_located_target` locates it): each default site name
    of a UserModel (theta for one input, else theta_t) and its param_names name. Once per RESULT call."""
    var out = List[UInt8]()
    var names = _target_user_names(w)
    for t in range(len(names)):  # small-loop(the program's inputs, at most four)
        var old = bayes_site_name(BAYES_B_THETA if len(names) == 1 else 8 + t)
        var old_bytes = old.as_bytes()
        for b in range(len(old_bytes)):  # small-loop(the bytes of one name)
            out.append(old_bytes[b])
        out.append(UInt8(0))
        var new_bytes = names[t].as_bytes()
        for b in range(len(new_bytes)):  # small-loop(the bytes of one name)
            out.append(new_bytes[b])
        out.append(UInt8(0))
    return out^


def _located_target(w: List[Float64]) raises -> _Target:
    """(lane lack-a3) The MCMC's target from its NEW words (its sampler's, then the target's specification), as `_run`
    locates it and in its refusals' words; once per IMPORT."""
    var end = len(w)
    if end < BAYES_MCMC_HEAD:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MCMC member takes " + String(BAYES_MCMC_HEAD) + " NEW words")
    var s0 = BAYES_MCMC_HEAD
    var s_count = Int(w[_W_SAMPLER])
    if s_count < 1 or s0 + s_count > end:
        raise Error(_SAMPLER_TEXT)
    var s_kind = Int(w[s0])
    if not bayes_is_sampler(s_kind) or bayes_head(s_kind) > s_count:
        raise Error(_SAMPLER_TEXT)
    var m0 = s0 + bayes_head(s_kind)
    var m_count = Int(w[s0 + _S_MODEL])
    if m_count < 1 or m0 + m_count > s0 + s_count:
        raise Error(_MODEL_TEXT)
    return _target(w, m0, m0 + m_count)


def _take_f32(call: _CallPtr, count: Int, what: String) raises -> List[Float32]:
    """One imported float32 block of `count` values, copied (lane lack-a3)."""
    var n = call[].x.rows * call[].x.cols
    if n != count or (n > 0 and not call[].x.dense_host(MEMBER_F32)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MCMC state's " + what + " block is " + String(count) + " dense host float32 values")
    var words = List[Float32](length=count if count > 0 else 1, fill=Float32(0.0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
    return words^


def _take_i64(call: _CallPtr, count: Int, what: String) raises -> List[Int64]:
    """One imported int64 block of `count` values, copied (lane lack-a3)."""
    var n = call[].x.rows * call[].x.cols
    if n != count or (n > 0 and not call[].x.dense_host(MEMBER_I64)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MCMC state's " + what + " block is " + String(count) + " dense host int64 values")
    var words = List[Int64](length=count if count > 0 else 1, fill=Int64(0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Int64, MutUntrackedOrigin](
            unsafe_from_address=call[].x.data), count=count)
    return words^


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """IMPORT (lane lack-a3; module note): the walk's blocks back into the state, nothing re-run. SCALARS first: the
    run is cleared, the site layout re-read from this state's own target (the same `_site_sizes` the run uses) and
    checked against the saved target kind and input count; each later block by its name, its count from the scalars;
    MEMBER_IMPORT_DONE checks every block is present. Once per block per import; one copy each."""
    var block = call[].block
    if block == MEMBER_BLOCK_SCALARS:
        if call[].x.rows * call[].x.cols != BAYES_SCALAR_COUNT or not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MCMC state's scalars block is " + String(BAYES_SCALAR_COUNT)
                + " dense host float64 words")
        _clear_run(slot)
        var s = List[Float64](length=BAYES_SCALAR_COUNT, fill=0.0)
        unsafe_memcpy(dest=s.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=BAYES_SCALAR_COUNT)
        var model = _located_target(slot[].params)
        var inputs = 0
        var sizes = _site_sizes(model, inputs)
        if Int(s[3]) != model.kind or Int(s[5]) != inputs or Int(s[0]) < 1 or Int(s[1]) < 1:
            raise Error("ValueError: mojolearn MCMC: the saved run is of another target than this state's model")
        var blocks = List[Int](length=MODEL_MAX_SITES, fill=-1)
        var sites = List[List[Float32]]()
        for t in range(MODEL_MAX_SITES):  # small-loop(the four sites)
            sites.append(List[Float32]())
            if sizes[t] != 0:
                blocks[t] = _site_block(model.kind, t, inputs)
        slot[].sites = sites^
        slot[].site_size = sizes^
        slot[].site_block = blocks^
        slot[].extra_f = List[List[Float32]](length=EF_COUNT, fill=List[Float32]())
        slot[].extra_i = List[List[Int64]](length=EI_COUNT, fill=List[Int64]())
        slot[].extra_mask = Int(s[6])
        slot[].scalars = s^
        _ = len(model.a)
    else:
        if len(slot[].scalars) != BAYES_SCALAR_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MCMC state imports its scalars block first")
        var chains = Int(slot[].scalars[0])
        var draws = chains * Int(slot[].scalars[1])
        var d = Int(slot[].scalars[2])
        var k = block - MEMBER_BLOCK_FAMILY
        if k >= BAYES_B_X and k < BAYES_B_DIVERGING:
            var found = False
            for t in range(len(slot[].site_block)):  # small-loop(the four sites)
                if slot[].site_block[t] == k:
                    slot[].sites[t] = _take_f32(call, draws * slot[].site_size[t], bayes_site_name(k))
                    found = True
            if not found:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this MCMC state's model has no site block " + String(block))
        elif k == BAYES_B_DIVERGING:
            slot[].extra_i[0] = _take_i64(call, draws, "diverging")
        elif k == BAYES_B_STEPS or k == BAYES_B_DEPTH:
            slot[].extra_i[k - BAYES_B_STEPS + 1] = _take_i64(call, draws, "extra field")
        elif k == BAYES_B_ACCEPT or k == BAYES_B_ENERGY:
            slot[].extra_f[k - BAYES_B_ACCEPT] = _take_f32(call, draws, "extra field")
        elif k == BAYES_B_Z:
            slot[].pos = _take_f32(call, chains * d, "z")
        elif k == BAYES_B_STEP_SIZE:
            slot[].step = _take_f32(call, chains, "step_size")
        elif k == BAYES_B_INV_MASS:
            slot[].invm = _take_f32(call, chains * d * (d if _dense(slot) else 1), "inverse_mass_matrix")
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MCMC member imports no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != BAYES_SCALAR_COUNT or len(slot[].pos) == 0 or len(slot[].step) == 0 or len(
            slot[].invm) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted MCMC state needs its scalars, sites, extra fields and last state")
    for t in range(len(slot[].site_block)):  # small-loop(the four sites)
        if slot[].site_block[t] >= 0 and len(slot[].sites[t]) == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted MCMC state needs every site of its model")
    for f in range(EF_COUNT):  # small-loop(the float extra fields)
        if len(slot[].extra_f[f]) == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted MCMC state needs its five extra fields")
    for f in range(EI_COUNT):  # small-loop(the integer extra fields)
        if len(slot[].extra_i[f]) == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted MCMC state needs its five extra fields")
    slot[].fitted = True


# ---------------------------------------------------------------- the entry


def _new(call: _CallPtr) raises:
    # the extra-field blocks follow samplers.mojo's EF_* / EI_* order (accept, energy; diverging, steps, depth)
    comptime assert EF_COUNT == 2 and EI_COUNT == 3, "the MCMC member's extra-field blocks are samplers.mojo's"
    if call[].param_count < 1 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Bayes member takes its NEW words (word 0 the kind)")
    var words = _F64P(unsafe_from_address=call[].params)
    var kind = Int(words[unsafe_offset=0])
    if kind < 0 or kind >= BAYES_KIND_COUNT or Float64(kind) != words[unsafe_offset=0]:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown Bayes member kind " + String(words[unsafe_offset=0]))
    if call[].param_count < bayes_head(kind):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _kind_name(kind) + " member takes at least " + String(bayes_head(kind))
            + " NEW words")
    call[].state = _mint(words, call[].param_count, kind)


def _bayes_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_RESULT_THERE  # (get_samples and the float fields of get_extra_fields: `_export`)
        if call[].state == 0:
            return _CAPABILITIES
        var s = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        return 0 if bayes_is_spec(s[].kind) else _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # every output is a RESULT (data-sized: chains x draws x the site's size), read by name after the call
        member_unsupported("an MCMC member", operation)
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind
    if bayes_is_spec(kind):
        # a specification is a value (a sampler's model, an MCMC's sampler), never run or called
        var what = String("run") if operation == MEMBER_OP_FIT else String("this operation")
        raise Error("AttributeError: '" + _kind_name(kind) + "' object has no attribute '" + what + "'")
    if operation == MEMBER_OP_FIT:
        if call[].x.given() or call[].y.given() or call[].weights.given():
            raise Error("TypeError: MCMC.run: model arguments are not taken: the built-in models hold their data "
                + "(pass it to the model's constructor)")
        if call[].fit_output != 0:
            member_unsupported("MCMC", call[].fit_output)
        _run(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _query(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported("MCMC", operation)
    return 0


def bayes_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of family 49 Bayes (schema `MEMBER_ABI`)."""
    try:
        var word = _bayes_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1

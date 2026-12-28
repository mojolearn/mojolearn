# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The member ABI's family table (core/member_abi.mojo): every family number,
and for each the eight process-wide table slots (tier x vendor) its images
publish their member entry in and a caller resolves it from.

A family publishes one entry per image. Its slot name holds the family, the
tier and the vendor (`MojolearnMember<Family><Identical|Fast><CPU|Metal|
CUDA|HIP>V2`), so a CPU image and a GPU image loaded in one process hold two
slots. Only the slot a route asks for is ever created.

SERIAL BY NATURE: publication and resolution are metadata reads, once per
image and once per member.

This module is the record (hand-maintained since 2026-12-03; it was written by
a generator before) of families 0 .. 79. A number is never reused or
renumbered (the two spares, SPARE2 and SPARE3, became SURVIVAL and SURVX in
pass 3).

A NEW FAMILY IS A LEAF (lane w622-untangle-hubs, 2026-12-21; AGENTS.md part 5
"Compilation and verification are untangled"). This module is in all 28 library
units of the split library (every unit root and core/member_abi.mojo import it),
so a family appended here, with its count raised and its name added, rebuilt all
28. A family added from now on is its own module core/member_family_<name>.mojo:
`comptime MEMBER_FAMILY_<NAME> = <the next free number>` and
`comptime MEMBER_FAMILY_<NAME>_NAME = "<Name>"` (the name its route rows and its
unit's refusals print), imported by that family's own files only; its
route row names the entry directly (no `member_table` slots: the families
since 77 have none). core/member_family_count.mojo's MEMBER_FAMILY_COUNT is
raised with it (imported by no unit: the checks and the tools read it). The
tools read the record and the leaves together (tools/ops/capi_split.py
`family_record_texts`). Nothing an existing family reads changes: its number is
the compile-time constant it always was. A refusal that names a family by a
number known only at run time (`member_family_name`) names a leaf family by its
number ("family <n>").
"""
from core.entry_table import EntryRef, entry_ref_word, entry_table_publish, entry_table_resolve
from core.native_descriptor_abi import NativeDescriptorCall

#: The schema of a member entry and its operation count (the operations are
#: the MEMBER_OP_* codes of core/member_abi.mojo).
comptime MEMBER_ABI = "mojolearn.member.v2"
comptime MEMBER_OPERATION_COUNT = 16

comptime MEMBER_FAMILY_LINEAR = 0
comptime MEMBER_FAMILY_LOGISTIC = 1
comptime MEMBER_FAMILY_XLINEAR = 2
comptime MEMBER_FAMILY_SGD = 3
comptime MEMBER_FAMILY_CD = 4
comptime MEMBER_FAMILY_LINEAR_SVM = 5
comptime MEMBER_FAMILY_KERNEL_SVM = 6
comptime MEMBER_FAMILY_KERNEL_RIDGE = 7
comptime MEMBER_FAMILY_KERNEL_APPROX = 8
comptime MEMBER_FAMILY_NAIVE_BAYES = 9
comptime MEMBER_FAMILY_DISCRIMINANT = 10
comptime MEMBER_FAMILY_NEIGHBORS = 11
comptime MEMBER_FAMILY_XNEIGHBORS = 12
comptime MEMBER_FAMILY_TREE = 13
comptime MEMBER_FAMILY_FOREST = 14
comptime MEMBER_FAMILY_EXTRA_TREES = 15
comptime MEMBER_FAMILY_GBDT = 16
comptime MEMBER_FAMILY_DART = 17
comptime MEMBER_FAMILY_ISOLATION_FOREST = 18
comptime MEMBER_FAMILY_MLP = 19
comptime MEMBER_FAMILY_SEQUENCE = 20
comptime MEMBER_FAMILY_CNN = 21
comptime MEMBER_FAMILY_PLS = 22
comptime MEMBER_FAMILY_GP = 23
comptime MEMBER_FAMILY_KMEANS = 24
comptime MEMBER_FAMILY_XCLUSTER = 25
comptime MEMBER_FAMILY_MIXTURE = 26
comptime MEMBER_FAMILY_DENSITY = 27
comptime MEMBER_FAMILY_HDBSCAN = 28
comptime MEMBER_FAMILY_HIERARCHY = 29
comptime MEMBER_FAMILY_SPECTRAL = 30
comptime MEMBER_FAMILY_DECOMPOSITION = 31
comptime MEMBER_FAMILY_XDECOMP = 32
comptime MEMBER_FAMILY_MANIFOLD = 33
comptime MEMBER_FAMILY_SCALER = 34
comptime MEMBER_FAMILY_PREP = 35
comptime MEMBER_FAMILY_SELECT = 36
comptime MEMBER_FAMILY_FORECAST = 37
comptime MEMBER_FAMILY_CHOLESKY = 38
comptime MEMBER_FAMILY_ENSEMBLE = 39
comptime MEMBER_FAMILY_SEARCH = 40
comptime MEMBER_FAMILY_PIPELINE = 41
comptime MEMBER_FAMILY_TSNE = 42
comptime MEMBER_FAMILY_FORECAST_SEQ = 43
# Pass 3 (docs/plans/C_LIBRARY_PASS3_SPEC.md 7.0, fixed by the spec for the wave-1 lanes; lane P3-W1 wrote them):
# SURVIVAL and SURVX take the two spares' places (44, 45), the rest are appended. 62 onwards is the neural / LM
# surface's (docs/plans/C_LIBRARY_NN_SURFACE.md section 8, wave 2: lane W2 writes them).
comptime MEMBER_FAMILY_SURVIVAL = 44
comptime MEMBER_FAMILY_SURVX = 45
comptime MEMBER_FAMILY_SEQMC = 46
comptime MEMBER_FAMILY_STATESPACE = 47
comptime MEMBER_FAMILY_MIXEDMODELS = 48
comptime MEMBER_FAMILY_BAYES = 49
comptime MEMBER_FAMILY_NLME = 50
comptime MEMBER_FAMILY_GEOSTAT = 51
comptime MEMBER_FAMILY_COPULA = 52
comptime MEMBER_FAMILY_RANDSTREAM = 53
comptime MEMBER_FAMILY_CAUSAL = 54
comptime MEMBER_FAMILY_CONFORMAL = 55
comptime MEMBER_FAMILY_EXPLAIN = 56
comptime MEMBER_FAMILY_SPLIT = 57
comptime MEMBER_FAMILY_FORECAST_X = 58
comptime MEMBER_FAMILY_GRAPH = 59
comptime MEMBER_FAMILY_SIGNAL = 60
comptime MEMBER_FAMILY_FFT = 61
# 62 .. 72 are the neural / LM surface's (docs/plans/C_LIBRARY_NN_SURFACE.md section 8). Lane wire-core (2026-12-07,
# interface version 13; docs/plans/WIRE_WAVE1_CONTRACT.md A1) assigns them by that table: the wave-1 lanes' families
# get their constant and route row now. Lane wire-core2 (wave 2): 63, 64 and 69 are routed (lanes nn2a / nn2a2,
# nn-cnn, nn-graph, nn-scvi; 64 by KIND: nn-cnn kinds 0-11, nn-graph 12, 13, 15, 16, nn2a the rest). Lane integ2
# (the second wave): 66 is routed (lane nn2b2's member training/optim_member.mojo, rows core/member_route_rows_nn2b.mojo).
# These families are the C library's alone: their route rows name the member entry directly, so they have no
# `member_table` slots (no image publishes them).
comptime MEMBER_FAMILY_NN_SESSION = 62      # lane NN1: ops.Session, BatchSource, ImportedProgram, GraphIR, Program
comptime MEMBER_FAMILY_NN_SEQUENTIAL = 63   # lane NN2a: Sequential (UNet, LanguageModel, Sequential.load construct it)
comptime MEMBER_FAMILY_NN_LAYER = 64        # lanes nn-cnn (kinds 0-11), nn-graph (12, 13, 15, 16), NN2a (14, 17-21)
comptime MEMBER_FAMILY_NN_BLOCK = 65        # lane NN3: the Mamba / Transformer blocks, decode sessions, states
comptime MEMBER_FAMILY_NN_OPTIM = 66        # lane NN2b2: the torch-style optimizers, nn.ParamGroup
comptime MEMBER_FAMILY_NN_SCHEDULE = 67     # lane NN2b: the six learning-rate schedules
comptime MEMBER_FAMILY_NN_GENERATOR = 68    # lane NN2b: training.Generator
comptime MEMBER_FAMILY_NN_SCVI = 69         # lane nn-scvi: SCVI
comptime MEMBER_FAMILY_LM_TOKENIZER = 70    # lane LM1: BPE tokenizers, vocabularies, corpora
comptime MEMBER_FAMILY_LM_BYTE = 71         # lane LM2: the byte language model trainer, inference, config
comptime MEMBER_FAMILY_LM_CAUSAL = 72       # lane LM3: CausalLM and the Hugging Face model records
# The second wiring pass (lane W2-CAPI, 2026-12-06; w2-common.md FAMILY NUMBERS) takes the next free numbers for the
# families the new lanes named by constant, in their order: BIOMED (lane new-biomed: CoxTimeVaryingFitter, the ECG
# detectors, ComBat), SIGNAL_SPATIAL (lane new-csp: CSP, SPoC, Xdawn), COVARIANCE (lane new-finance: the covariance
# estimators). The wave-2 parallel lanes (NN surface section 8: P1b, P1c) take 76 onward. COUNT is the highest + 1.
comptime MEMBER_FAMILY_BIOMED = 73
comptime MEMBER_FAMILY_SIGNAL_SPATIAL = 74
comptime MEMBER_FAMILY_COVARIANCE = 75
# lane wire-core (2026-12-07, docs/plans/WIRE_WAVE1_CONTRACT.md A1): the wave-1 parallel lanes, the C library's alone
# (their route rows name the entry directly). CAUSAL keeps 54 (its lane's files use that constant).
# 76 is retired (lane w540-p4, NO_DUPLICATES P4): it was PARALLEL, lane P1b's four holder classes
# (the retired forest predictor holder, the retired parallel query holder, the retired reference-sharded k-NN holder, the retired distributed IVF holder), merged into the
# estimators' own `devices`; not reused, so no stale handle or route row of it can name another family
comptime MEMBER_FAMILY_CROSS_VENDOR = 77    # lane P1c: BatchFeed, LearningRateTable, Coordinator
# lane w550-a17 (2026-12-20): scikit-learn's text feature extraction and hashers (tokenizer/text_features_member.mojo),
# the C library's alone (its route row names the entry directly), in the tokenizer unit beside the code it reads
comptime MEMBER_FAMILY_TEXT_FEATURES = 78   # CountVectorizer, TfidfVectorizer, HashingVectorizer, TfidfTransformer,
                                            # FeatureHasher, DictVectorizer
# lane w550-a4 (2026-12-20, task A4 of ~/mojolearn-evidence/briefs-20261220b/w523-result.md): the C library's alone
# (its route row names the entry directly, x_linear/member_route_rows_linext.mojo; no `member_table` slots).
# 78 is lane w550-a17's (the text features family, merged separately); LINEAR_EXT takes 79 (audit w550-a4a).
comptime MEMBER_FAMILY_LINEAR_EXT = 79      # OrthogonalMatchingPursuit(CV), MultiTask*(CV), RANSAC, TheilSen
# lane w622-untangle-hubs (2026-12-21): THE RECORD ENDS HERE. A family added from now on is a LEAF (module note, A NEW
# FAMILY IS A LEAF); MEMBER_FAMILY_COUNT (the highest number + 1 of this record and the leaves) is
# core/member_family_count.mojo's, which no library unit imports. A bound that every image checks is the fixed limit:
#: no family number reaches it (the estimator directory's three digits, core/member_schema_directory_read.mojo); a
#: number under it that no family has is refused by the route's own words ("has no route in this library")
comptime MEMBER_FAMILIES_LIMIT = 1000


def member_family_root0_context(family: Int) -> Bool:
    """The family's device work runs on DEVICE 0's context whatever device plan the calling thread has bound (lane
    final-core, lock-fix2 item 2(b)): its GPU code lives in a directory whose only context is a single process
    context or one opened at root 0 explicitly, and that directory opens no plan-root context (no process_ctx or
    neural_ctx call there besides the root-0 opener): x_linear `linear_ctx` (XLINEAR), x_neighbors
    `xn_ctx` (XNEIGHBORS), sequence `sequence_ctx` and x_cnn on it (SEQUENCE, CNN), x_cluster `_ClusterContext`
    (XCLUSTER), x_decomp `xd_ctx` (XDECOMP). Its member work then takes device 0's lock (core/device_work_lock.mojo
    DEVICE_WORK_ROOT0), the lock of the device its context and caches are on.
    Lane pin-rest: a ROOT-0 hold (`DeviceWorkHold`) takes the caller's own record FIRST and device 0's second, so a
    listed family that also runs on a plan-root context (x_linear's fold fit on `msel_fold_entry_context`, x_decomp's
    public linalg on `process_ctx`) has that work under its own device's lock too; listing a mixed family is safe.
    Added by lane pin-rest: the neural session surface, whose MEMBER code runs on the image's one sequence context
    (core/session_context.mojo `sequence_ctx`, a single process context, device 0): NN_SESSION (autograd/
    session_member.mojo:757 `DeviceExec()`), NN_SEQUENTIAL (sequence/sequential_member.mojo `seq_wide_session_open`),
    NN_LAYER (sequence/nn_layer_member.mojo `session_at[DeviceExec]`; the x_cnn and nn-graph kinds on `cnn_ctx`, the
    same context), NN_OPTIM (training/optim_member.mojo:2428), NN_GENERATOR (training/generator_member.mojo:542),
    NN_SCVI (autograd/scvi_run.mojo `DeviceExec()`). A family whose root-0 work runs only inside published entries
    (x_prep, xtrees glue / SHAP / import, geostat, x_ann, mcrisk, pkpd, pharmadev, the sequence and x_cluster tables)
    is pinned at the entry (`device_work_entry_root0()`), not here. NN_BLOCK (neural_ctx, the plan root) and the
    families a multi-GPU driver partitions (core/device_plan.mojo DEVICE_PLAN_* masks) are not listed. Once per
    state, at its route."""
    return (family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_XNEIGHBORS or family == MEMBER_FAMILY_SEQUENCE
            or family == MEMBER_FAMILY_CNN or family == MEMBER_FAMILY_XCLUSTER or family == MEMBER_FAMILY_XDECOMP
            or family == MEMBER_FAMILY_NN_SESSION or family == MEMBER_FAMILY_NN_SEQUENTIAL
            or family == MEMBER_FAMILY_NN_LAYER or family == MEMBER_FAMILY_NN_OPTIM
            or family == MEMBER_FAMILY_NN_GENERATOR or family == MEMBER_FAMILY_NN_SCVI)


@always_inline
def member_family_reads_splits(family: Int) -> Bool:
    """The families whose cross-validating classes (their schema's `cv` of type "cv" packed as a word) read their splits as
    MEMBER_SPLITS_GIVEN rows, and in a composition from the splitter spec their cv word names (model_selection/
    msel_member_splits.mojo): the linear CV models, GraphicalLassoCV, TargetEncoder. Four compares, once per construction,
    fit or nested clone."""
    return (family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_LINEAR_EXT
            or family == MEMBER_FAMILY_COVARIANCE or family == MEMBER_FAMILY_PREP)


def member_family_host_context(family: Int) -> Bool:
    """The family's CPU-column member code runs device sources on a process-lifetime CPU context (lane fix-locks,
    2026-12-10; core/device_work_lock.mojo `device_work_at_host`): the Mamba passes' host column holds a
    `DeviceContext(api="cpu")` from core/neural_context.mojo `process_ctx` (core/host_column.mojo), and the neural
    session surface keeps its one sequence / cnn context (core/session_context.mojo `sequence_ctx`, x_cnn) on the CPU
    column too. These are the families whose GPU column holds the device-work lock for its contexts (the root-0 neural
    list above, NN_BLOCK on the plan root) plus the two language-model families over the same passes (LM_BYTE,
    LM_CAUSAL). NN_SCVI runs on `HostExec` on the CPU column (scvi/scvi_member.mojo THE COLUMN) and the classical
    families run host kernels that open no context: neither is listed. Once per state, at its route (CPU column)."""
    return (family == MEMBER_FAMILY_SEQUENCE or family == MEMBER_FAMILY_CNN
            or family == MEMBER_FAMILY_NN_SESSION or family == MEMBER_FAMILY_NN_SEQUENTIAL
            or family == MEMBER_FAMILY_NN_LAYER or family == MEMBER_FAMILY_NN_BLOCK
            or family == MEMBER_FAMILY_NN_OPTIM or family == MEMBER_FAMILY_NN_GENERATOR
            or family == MEMBER_FAMILY_LM_BYTE or family == MEMBER_FAMILY_LM_CAUSAL)


def member_family_name(family: Int) -> String:
    """The family's name in a refusal."""
    if family == MEMBER_FAMILY_LINEAR:
        return String("Linear")
    if family == MEMBER_FAMILY_LOGISTIC:
        return String("Logistic")
    if family == MEMBER_FAMILY_XLINEAR:
        return String("XLinear")
    if family == MEMBER_FAMILY_SGD:
        return String("Sgd")
    if family == MEMBER_FAMILY_CD:
        return String("Cd")
    if family == MEMBER_FAMILY_LINEAR_SVM:
        return String("LinearSvm")
    if family == MEMBER_FAMILY_KERNEL_SVM:
        return String("KernelSvm")
    if family == MEMBER_FAMILY_KERNEL_RIDGE:
        return String("KernelRidge")
    if family == MEMBER_FAMILY_KERNEL_APPROX:
        return String("KernelApprox")
    if family == MEMBER_FAMILY_NAIVE_BAYES:
        return String("NaiveBayes")
    if family == MEMBER_FAMILY_DISCRIMINANT:
        return String("Discriminant")
    if family == MEMBER_FAMILY_NEIGHBORS:
        return String("Neighbors")
    if family == MEMBER_FAMILY_XNEIGHBORS:
        return String("XNeighbors")
    if family == MEMBER_FAMILY_TREE:
        return String("Tree")
    if family == MEMBER_FAMILY_FOREST:
        return String("Forest")
    if family == MEMBER_FAMILY_EXTRA_TREES:
        return String("ExtraTrees")
    if family == MEMBER_FAMILY_GBDT:
        return String("Gbdt")
    if family == MEMBER_FAMILY_DART:
        return String("Dart")
    if family == MEMBER_FAMILY_ISOLATION_FOREST:
        return String("IsolationForest")
    if family == MEMBER_FAMILY_MLP:
        return String("Mlp")
    if family == MEMBER_FAMILY_SEQUENCE:
        return String("Sequence")
    if family == MEMBER_FAMILY_CNN:
        return String("Cnn")
    if family == MEMBER_FAMILY_PLS:
        return String("Pls")
    if family == MEMBER_FAMILY_GP:
        return String("Gp")
    if family == MEMBER_FAMILY_KMEANS:
        return String("KMeans")
    if family == MEMBER_FAMILY_XCLUSTER:
        return String("XCluster")
    if family == MEMBER_FAMILY_MIXTURE:
        return String("Mixture")
    if family == MEMBER_FAMILY_DENSITY:
        return String("Density")
    if family == MEMBER_FAMILY_HDBSCAN:
        return String("Hdbscan")
    if family == MEMBER_FAMILY_HIERARCHY:
        return String("Hierarchy")
    if family == MEMBER_FAMILY_SPECTRAL:
        return String("Spectral")
    if family == MEMBER_FAMILY_DECOMPOSITION:
        return String("Decomposition")
    if family == MEMBER_FAMILY_XDECOMP:
        return String("XDecomp")
    if family == MEMBER_FAMILY_MANIFOLD:
        return String("Manifold")
    if family == MEMBER_FAMILY_SCALER:
        return String("Scaler")
    if family == MEMBER_FAMILY_PREP:
        return String("Prep")
    if family == MEMBER_FAMILY_SELECT:
        return String("Select")
    if family == MEMBER_FAMILY_FORECAST:
        return String("Forecast")
    if family == MEMBER_FAMILY_CHOLESKY:
        return String("Cholesky")
    if family == MEMBER_FAMILY_ENSEMBLE:
        return String("Ensemble")
    if family == MEMBER_FAMILY_SEARCH:
        return String("Search")
    if family == MEMBER_FAMILY_PIPELINE:
        return String("Pipeline")
    if family == MEMBER_FAMILY_TSNE:
        return String("Tsne")
    if family == MEMBER_FAMILY_FORECAST_SEQ:
        return String("ForecastSeq")
    if family == MEMBER_FAMILY_SURVIVAL:
        return String("Survival")
    if family == MEMBER_FAMILY_SURVX:
        return String("Survx")
    if family == MEMBER_FAMILY_SEQMC:
        return String("Seqmc")
    if family == MEMBER_FAMILY_STATESPACE:
        return String("Statespace")
    if family == MEMBER_FAMILY_MIXEDMODELS:
        return String("MixedModels")
    if family == MEMBER_FAMILY_BAYES:
        return String("Bayes")
    if family == MEMBER_FAMILY_NLME:
        return String("Nlme")
    if family == MEMBER_FAMILY_GEOSTAT:
        return String("Geostat")
    if family == MEMBER_FAMILY_COPULA:
        return String("Copula")
    if family == MEMBER_FAMILY_RANDSTREAM:
        return String("RandStream")
    if family == MEMBER_FAMILY_CAUSAL:
        return String("Causal")
    if family == MEMBER_FAMILY_CONFORMAL:
        return String("Conformal")
    if family == MEMBER_FAMILY_EXPLAIN:
        return String("Explain")
    if family == MEMBER_FAMILY_SPLIT:
        return String("Split")
    if family == MEMBER_FAMILY_FORECAST_X:
        return String("ForecastX")
    if family == MEMBER_FAMILY_GRAPH:
        return String("Graph")
    if family == MEMBER_FAMILY_SIGNAL:
        return String("Signal")
    if family == MEMBER_FAMILY_FFT:
        return String("Fft")
    if family == MEMBER_FAMILY_BIOMED:
        return String("Biomed")
    if family == MEMBER_FAMILY_SIGNAL_SPATIAL:
        return String("SignalSpatial")
    if family == MEMBER_FAMILY_COVARIANCE:
        return String("Covariance")
    # lane wire-core (docs/plans/WIRE_WAVE1_CONTRACT.md A1)
    if family == MEMBER_FAMILY_NN_SESSION:
        return String("NnSession")
    if family == MEMBER_FAMILY_NN_SEQUENTIAL:
        return String("NnSequential")
    if family == MEMBER_FAMILY_NN_LAYER:
        return String("NnLayer")
    if family == MEMBER_FAMILY_NN_BLOCK:
        return String("NnBlock")
    if family == MEMBER_FAMILY_NN_OPTIM:
        return String("NnOptim")
    if family == MEMBER_FAMILY_NN_SCHEDULE:
        return String("NnSchedule")
    if family == MEMBER_FAMILY_NN_GENERATOR:
        return String("NnGenerator")
    if family == MEMBER_FAMILY_NN_SCVI:
        return String("NnScvi")
    if family == MEMBER_FAMILY_LM_TOKENIZER:
        return String("LmTokenizer")
    if family == MEMBER_FAMILY_LM_BYTE:
        return String("LmByte")
    if family == MEMBER_FAMILY_LM_CAUSAL:
        return String("LmCausal")
    if family == MEMBER_FAMILY_CROSS_VENDOR:
        return String("CrossVendor")
    if family == MEMBER_FAMILY_TEXT_FEATURES:
        return String("TextFeatures")
    if family == MEMBER_FAMILY_LINEAR_EXT:
        return String("LinearExt")
    # lane w622: a leaf family (module note) or a number no family has yet, by its number; outside the limit, none
    if family >= 0 and family < MEMBER_FAMILIES_LIMIT:
        return "family " + String(family)
    return String("unknown")


def _member_slot[name: StaticString, publish: Int](mode: Int, vendor: Int, publisher: Int,
    entry: NativeDescriptorCall) raises -> EntryRef:
    comptime if publish == 1:
        var schemas: List[String] = [String(MEMBER_ABI)]
        var operations: List[Int] = [MEMBER_OPERATION_COUNT]
        var entries: List[NativeDescriptorCall] = [entry]
        entry_table_publish[name](mode, vendor, publisher, schemas, operations, entries)
        return EntryRef(entry, entry_ref_word(mode, vendor, MEMBER_OPERATION_COUNT))
    else:
        return entry_table_resolve[name](mode, vendor, 0, String(MEMBER_ABI), MEMBER_OPERATION_COUNT)


def _member_slots[
    ic: StaticString, fc: StaticString, im: StaticString, fm: StaticString,
    ia: StaticString, fa: StaticString, ih: StaticString, fh: StaticString,
    publish: Int,
](mode: Int, vendor: Int, publisher: Int, entry: NativeDescriptorCall) raises -> EntryRef:
    """One family's eight slots, (identical, fast) per vendor in the order CPU,
    Metal, CUDA, HIP; the caller checked `mode` and `vendor`."""
    if vendor == 0:
        if mode == 1:
            return _member_slot[ic, publish](mode, vendor, publisher, entry)
        return _member_slot[fc, publish](mode, vendor, publisher, entry)
    if vendor == 1:
        if mode == 1:
            return _member_slot[im, publish](mode, vendor, publisher, entry)
        return _member_slot[fm, publish](mode, vendor, publisher, entry)
    if vendor == 2:
        if mode == 1:
            return _member_slot[ia, publish](mode, vendor, publisher, entry)
        return _member_slot[fa, publish](mode, vendor, publisher, entry)
    if mode == 1:
        return _member_slot[ih, publish](mode, vendor, publisher, entry)
    return _member_slot[fh, publish](mode, vendor, publisher, entry)


def member_table[family: Int, publish: Int](mode: Int, vendor: Int, publisher: Int,
    entry: NativeDescriptorCall) raises -> EntryRef:
    """The family's slot of the image (`mode` 1 identical / 0 fast, `vendor`
    0 CPU, 1 Metal, 2 CUDA, 3 HIP): published with `entry` (`publish` 1) or
    resolved (`publish` 0; `publisher` and `entry` are then not read)."""
    comptime assert family >= 0 and family < MEMBER_FAMILIES_LIMIT, "unknown member family"
    comptime assert publish == 0 or publish == 1, "member table: publish is 0 or 1"
    if mode < 0 or mode > 1 or vendor < 0 or vendor > 3:
        raise Error("member table: invalid tier/vendor key")
    comptime if family == MEMBER_FAMILY_LINEAR:
        return _member_slots[
            "MojolearnMemberLinearIdenticalCPUV2", "MojolearnMemberLinearFastCPUV2",
            "MojolearnMemberLinearIdenticalMetalV2", "MojolearnMemberLinearFastMetalV2",
            "MojolearnMemberLinearIdenticalCUDAV2", "MojolearnMemberLinearFastCUDAV2",
            "MojolearnMemberLinearIdenticalHIPV2", "MojolearnMemberLinearFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_LOGISTIC:
        return _member_slots[
            "MojolearnMemberLogisticIdenticalCPUV2", "MojolearnMemberLogisticFastCPUV2",
            "MojolearnMemberLogisticIdenticalMetalV2", "MojolearnMemberLogisticFastMetalV2",
            "MojolearnMemberLogisticIdenticalCUDAV2", "MojolearnMemberLogisticFastCUDAV2",
            "MojolearnMemberLogisticIdenticalHIPV2", "MojolearnMemberLogisticFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_XLINEAR:
        return _member_slots[
            "MojolearnMemberXLinearIdenticalCPUV2", "MojolearnMemberXLinearFastCPUV2",
            "MojolearnMemberXLinearIdenticalMetalV2", "MojolearnMemberXLinearFastMetalV2",
            "MojolearnMemberXLinearIdenticalCUDAV2", "MojolearnMemberXLinearFastCUDAV2",
            "MojolearnMemberXLinearIdenticalHIPV2", "MojolearnMemberXLinearFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_SGD:
        return _member_slots[
            "MojolearnMemberSgdIdenticalCPUV2", "MojolearnMemberSgdFastCPUV2",
            "MojolearnMemberSgdIdenticalMetalV2", "MojolearnMemberSgdFastMetalV2",
            "MojolearnMemberSgdIdenticalCUDAV2", "MojolearnMemberSgdFastCUDAV2",
            "MojolearnMemberSgdIdenticalHIPV2", "MojolearnMemberSgdFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_CD:
        return _member_slots[
            "MojolearnMemberCdIdenticalCPUV2", "MojolearnMemberCdFastCPUV2",
            "MojolearnMemberCdIdenticalMetalV2", "MojolearnMemberCdFastMetalV2",
            "MojolearnMemberCdIdenticalCUDAV2", "MojolearnMemberCdFastCUDAV2",
            "MojolearnMemberCdIdenticalHIPV2", "MojolearnMemberCdFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_LINEAR_SVM:
        return _member_slots[
            "MojolearnMemberLinearSvmIdenticalCPUV2", "MojolearnMemberLinearSvmFastCPUV2",
            "MojolearnMemberLinearSvmIdenticalMetalV2", "MojolearnMemberLinearSvmFastMetalV2",
            "MojolearnMemberLinearSvmIdenticalCUDAV2", "MojolearnMemberLinearSvmFastCUDAV2",
            "MojolearnMemberLinearSvmIdenticalHIPV2", "MojolearnMemberLinearSvmFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_KERNEL_SVM:
        return _member_slots[
            "MojolearnMemberKernelSvmIdenticalCPUV2", "MojolearnMemberKernelSvmFastCPUV2",
            "MojolearnMemberKernelSvmIdenticalMetalV2", "MojolearnMemberKernelSvmFastMetalV2",
            "MojolearnMemberKernelSvmIdenticalCUDAV2", "MojolearnMemberKernelSvmFastCUDAV2",
            "MojolearnMemberKernelSvmIdenticalHIPV2", "MojolearnMemberKernelSvmFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_KERNEL_RIDGE:
        return _member_slots[
            "MojolearnMemberKernelRidgeIdenticalCPUV2", "MojolearnMemberKernelRidgeFastCPUV2",
            "MojolearnMemberKernelRidgeIdenticalMetalV2", "MojolearnMemberKernelRidgeFastMetalV2",
            "MojolearnMemberKernelRidgeIdenticalCUDAV2", "MojolearnMemberKernelRidgeFastCUDAV2",
            "MojolearnMemberKernelRidgeIdenticalHIPV2", "MojolearnMemberKernelRidgeFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_KERNEL_APPROX:
        return _member_slots[
            "MojolearnMemberKernelApproxIdenticalCPUV2", "MojolearnMemberKernelApproxFastCPUV2",
            "MojolearnMemberKernelApproxIdenticalMetalV2", "MojolearnMemberKernelApproxFastMetalV2",
            "MojolearnMemberKernelApproxIdenticalCUDAV2", "MojolearnMemberKernelApproxFastCUDAV2",
            "MojolearnMemberKernelApproxIdenticalHIPV2", "MojolearnMemberKernelApproxFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_NAIVE_BAYES:
        return _member_slots[
            "MojolearnMemberNaiveBayesIdenticalCPUV2", "MojolearnMemberNaiveBayesFastCPUV2",
            "MojolearnMemberNaiveBayesIdenticalMetalV2", "MojolearnMemberNaiveBayesFastMetalV2",
            "MojolearnMemberNaiveBayesIdenticalCUDAV2", "MojolearnMemberNaiveBayesFastCUDAV2",
            "MojolearnMemberNaiveBayesIdenticalHIPV2", "MojolearnMemberNaiveBayesFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_DISCRIMINANT:
        return _member_slots[
            "MojolearnMemberDiscriminantIdenticalCPUV2", "MojolearnMemberDiscriminantFastCPUV2",
            "MojolearnMemberDiscriminantIdenticalMetalV2", "MojolearnMemberDiscriminantFastMetalV2",
            "MojolearnMemberDiscriminantIdenticalCUDAV2", "MojolearnMemberDiscriminantFastCUDAV2",
            "MojolearnMemberDiscriminantIdenticalHIPV2", "MojolearnMemberDiscriminantFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_NEIGHBORS:
        return _member_slots[
            "MojolearnMemberNeighborsIdenticalCPUV2", "MojolearnMemberNeighborsFastCPUV2",
            "MojolearnMemberNeighborsIdenticalMetalV2", "MojolearnMemberNeighborsFastMetalV2",
            "MojolearnMemberNeighborsIdenticalCUDAV2", "MojolearnMemberNeighborsFastCUDAV2",
            "MojolearnMemberNeighborsIdenticalHIPV2", "MojolearnMemberNeighborsFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_XNEIGHBORS:
        return _member_slots[
            "MojolearnMemberXNeighborsIdenticalCPUV2", "MojolearnMemberXNeighborsFastCPUV2",
            "MojolearnMemberXNeighborsIdenticalMetalV2", "MojolearnMemberXNeighborsFastMetalV2",
            "MojolearnMemberXNeighborsIdenticalCUDAV2", "MojolearnMemberXNeighborsFastCUDAV2",
            "MojolearnMemberXNeighborsIdenticalHIPV2", "MojolearnMemberXNeighborsFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_TREE:
        return _member_slots[
            "MojolearnMemberTreeIdenticalCPUV2", "MojolearnMemberTreeFastCPUV2",
            "MojolearnMemberTreeIdenticalMetalV2", "MojolearnMemberTreeFastMetalV2",
            "MojolearnMemberTreeIdenticalCUDAV2", "MojolearnMemberTreeFastCUDAV2",
            "MojolearnMemberTreeIdenticalHIPV2", "MojolearnMemberTreeFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_FOREST:
        return _member_slots[
            "MojolearnMemberForestIdenticalCPUV2", "MojolearnMemberForestFastCPUV2",
            "MojolearnMemberForestIdenticalMetalV2", "MojolearnMemberForestFastMetalV2",
            "MojolearnMemberForestIdenticalCUDAV2", "MojolearnMemberForestFastCUDAV2",
            "MojolearnMemberForestIdenticalHIPV2", "MojolearnMemberForestFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_EXTRA_TREES:
        return _member_slots[
            "MojolearnMemberExtraTreesIdenticalCPUV2", "MojolearnMemberExtraTreesFastCPUV2",
            "MojolearnMemberExtraTreesIdenticalMetalV2", "MojolearnMemberExtraTreesFastMetalV2",
            "MojolearnMemberExtraTreesIdenticalCUDAV2", "MojolearnMemberExtraTreesFastCUDAV2",
            "MojolearnMemberExtraTreesIdenticalHIPV2", "MojolearnMemberExtraTreesFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_GBDT:
        return _member_slots[
            "MojolearnMemberGbdtIdenticalCPUV2", "MojolearnMemberGbdtFastCPUV2",
            "MojolearnMemberGbdtIdenticalMetalV2", "MojolearnMemberGbdtFastMetalV2",
            "MojolearnMemberGbdtIdenticalCUDAV2", "MojolearnMemberGbdtFastCUDAV2",
            "MojolearnMemberGbdtIdenticalHIPV2", "MojolearnMemberGbdtFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_DART:
        return _member_slots[
            "MojolearnMemberDartIdenticalCPUV2", "MojolearnMemberDartFastCPUV2",
            "MojolearnMemberDartIdenticalMetalV2", "MojolearnMemberDartFastMetalV2",
            "MojolearnMemberDartIdenticalCUDAV2", "MojolearnMemberDartFastCUDAV2",
            "MojolearnMemberDartIdenticalHIPV2", "MojolearnMemberDartFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_ISOLATION_FOREST:
        return _member_slots[
            "MojolearnMemberIsolationForestIdenticalCPUV2", "MojolearnMemberIsolationForestFastCPUV2",
            "MojolearnMemberIsolationForestIdenticalMetalV2", "MojolearnMemberIsolationForestFastMetalV2",
            "MojolearnMemberIsolationForestIdenticalCUDAV2", "MojolearnMemberIsolationForestFastCUDAV2",
            "MojolearnMemberIsolationForestIdenticalHIPV2", "MojolearnMemberIsolationForestFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_MLP:
        return _member_slots[
            "MojolearnMemberMlpIdenticalCPUV2", "MojolearnMemberMlpFastCPUV2",
            "MojolearnMemberMlpIdenticalMetalV2", "MojolearnMemberMlpFastMetalV2",
            "MojolearnMemberMlpIdenticalCUDAV2", "MojolearnMemberMlpFastCUDAV2",
            "MojolearnMemberMlpIdenticalHIPV2", "MojolearnMemberMlpFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_SEQUENCE:
        return _member_slots[
            "MojolearnMemberSequenceIdenticalCPUV2", "MojolearnMemberSequenceFastCPUV2",
            "MojolearnMemberSequenceIdenticalMetalV2", "MojolearnMemberSequenceFastMetalV2",
            "MojolearnMemberSequenceIdenticalCUDAV2", "MojolearnMemberSequenceFastCUDAV2",
            "MojolearnMemberSequenceIdenticalHIPV2", "MojolearnMemberSequenceFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_CNN:
        return _member_slots[
            "MojolearnMemberCnnIdenticalCPUV2", "MojolearnMemberCnnFastCPUV2",
            "MojolearnMemberCnnIdenticalMetalV2", "MojolearnMemberCnnFastMetalV2",
            "MojolearnMemberCnnIdenticalCUDAV2", "MojolearnMemberCnnFastCUDAV2",
            "MojolearnMemberCnnIdenticalHIPV2", "MojolearnMemberCnnFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_PLS:
        return _member_slots[
            "MojolearnMemberPlsIdenticalCPUV2", "MojolearnMemberPlsFastCPUV2",
            "MojolearnMemberPlsIdenticalMetalV2", "MojolearnMemberPlsFastMetalV2",
            "MojolearnMemberPlsIdenticalCUDAV2", "MojolearnMemberPlsFastCUDAV2",
            "MojolearnMemberPlsIdenticalHIPV2", "MojolearnMemberPlsFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_GP:
        return _member_slots[
            "MojolearnMemberGpIdenticalCPUV2", "MojolearnMemberGpFastCPUV2",
            "MojolearnMemberGpIdenticalMetalV2", "MojolearnMemberGpFastMetalV2",
            "MojolearnMemberGpIdenticalCUDAV2", "MojolearnMemberGpFastCUDAV2",
            "MojolearnMemberGpIdenticalHIPV2", "MojolearnMemberGpFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_KMEANS:
        return _member_slots[
            "MojolearnMemberKMeansIdenticalCPUV2", "MojolearnMemberKMeansFastCPUV2",
            "MojolearnMemberKMeansIdenticalMetalV2", "MojolearnMemberKMeansFastMetalV2",
            "MojolearnMemberKMeansIdenticalCUDAV2", "MojolearnMemberKMeansFastCUDAV2",
            "MojolearnMemberKMeansIdenticalHIPV2", "MojolearnMemberKMeansFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_XCLUSTER:
        return _member_slots[
            "MojolearnMemberXClusterIdenticalCPUV2", "MojolearnMemberXClusterFastCPUV2",
            "MojolearnMemberXClusterIdenticalMetalV2", "MojolearnMemberXClusterFastMetalV2",
            "MojolearnMemberXClusterIdenticalCUDAV2", "MojolearnMemberXClusterFastCUDAV2",
            "MojolearnMemberXClusterIdenticalHIPV2", "MojolearnMemberXClusterFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_MIXTURE:
        return _member_slots[
            "MojolearnMemberMixtureIdenticalCPUV2", "MojolearnMemberMixtureFastCPUV2",
            "MojolearnMemberMixtureIdenticalMetalV2", "MojolearnMemberMixtureFastMetalV2",
            "MojolearnMemberMixtureIdenticalCUDAV2", "MojolearnMemberMixtureFastCUDAV2",
            "MojolearnMemberMixtureIdenticalHIPV2", "MojolearnMemberMixtureFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_DENSITY:
        return _member_slots[
            "MojolearnMemberDensityIdenticalCPUV2", "MojolearnMemberDensityFastCPUV2",
            "MojolearnMemberDensityIdenticalMetalV2", "MojolearnMemberDensityFastMetalV2",
            "MojolearnMemberDensityIdenticalCUDAV2", "MojolearnMemberDensityFastCUDAV2",
            "MojolearnMemberDensityIdenticalHIPV2", "MojolearnMemberDensityFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_HDBSCAN:
        return _member_slots[
            "MojolearnMemberHdbscanIdenticalCPUV2", "MojolearnMemberHdbscanFastCPUV2",
            "MojolearnMemberHdbscanIdenticalMetalV2", "MojolearnMemberHdbscanFastMetalV2",
            "MojolearnMemberHdbscanIdenticalCUDAV2", "MojolearnMemberHdbscanFastCUDAV2",
            "MojolearnMemberHdbscanIdenticalHIPV2", "MojolearnMemberHdbscanFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_HIERARCHY:
        return _member_slots[
            "MojolearnMemberHierarchyIdenticalCPUV2", "MojolearnMemberHierarchyFastCPUV2",
            "MojolearnMemberHierarchyIdenticalMetalV2", "MojolearnMemberHierarchyFastMetalV2",
            "MojolearnMemberHierarchyIdenticalCUDAV2", "MojolearnMemberHierarchyFastCUDAV2",
            "MojolearnMemberHierarchyIdenticalHIPV2", "MojolearnMemberHierarchyFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_SPECTRAL:
        return _member_slots[
            "MojolearnMemberSpectralIdenticalCPUV2", "MojolearnMemberSpectralFastCPUV2",
            "MojolearnMemberSpectralIdenticalMetalV2", "MojolearnMemberSpectralFastMetalV2",
            "MojolearnMemberSpectralIdenticalCUDAV2", "MojolearnMemberSpectralFastCUDAV2",
            "MojolearnMemberSpectralIdenticalHIPV2", "MojolearnMemberSpectralFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_DECOMPOSITION:
        return _member_slots[
            "MojolearnMemberDecompositionIdenticalCPUV2", "MojolearnMemberDecompositionFastCPUV2",
            "MojolearnMemberDecompositionIdenticalMetalV2", "MojolearnMemberDecompositionFastMetalV2",
            "MojolearnMemberDecompositionIdenticalCUDAV2", "MojolearnMemberDecompositionFastCUDAV2",
            "MojolearnMemberDecompositionIdenticalHIPV2", "MojolearnMemberDecompositionFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_XDECOMP:
        return _member_slots[
            "MojolearnMemberXDecompIdenticalCPUV2", "MojolearnMemberXDecompFastCPUV2",
            "MojolearnMemberXDecompIdenticalMetalV2", "MojolearnMemberXDecompFastMetalV2",
            "MojolearnMemberXDecompIdenticalCUDAV2", "MojolearnMemberXDecompFastCUDAV2",
            "MojolearnMemberXDecompIdenticalHIPV2", "MojolearnMemberXDecompFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_MANIFOLD:
        return _member_slots[
            "MojolearnMemberManifoldIdenticalCPUV2", "MojolearnMemberManifoldFastCPUV2",
            "MojolearnMemberManifoldIdenticalMetalV2", "MojolearnMemberManifoldFastMetalV2",
            "MojolearnMemberManifoldIdenticalCUDAV2", "MojolearnMemberManifoldFastCUDAV2",
            "MojolearnMemberManifoldIdenticalHIPV2", "MojolearnMemberManifoldFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_SCALER:
        return _member_slots[
            "MojolearnMemberScalerIdenticalCPUV2", "MojolearnMemberScalerFastCPUV2",
            "MojolearnMemberScalerIdenticalMetalV2", "MojolearnMemberScalerFastMetalV2",
            "MojolearnMemberScalerIdenticalCUDAV2", "MojolearnMemberScalerFastCUDAV2",
            "MojolearnMemberScalerIdenticalHIPV2", "MojolearnMemberScalerFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_PREP:
        return _member_slots[
            "MojolearnMemberPrepIdenticalCPUV2", "MojolearnMemberPrepFastCPUV2",
            "MojolearnMemberPrepIdenticalMetalV2", "MojolearnMemberPrepFastMetalV2",
            "MojolearnMemberPrepIdenticalCUDAV2", "MojolearnMemberPrepFastCUDAV2",
            "MojolearnMemberPrepIdenticalHIPV2", "MojolearnMemberPrepFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_SELECT:
        return _member_slots[
            "MojolearnMemberSelectIdenticalCPUV2", "MojolearnMemberSelectFastCPUV2",
            "MojolearnMemberSelectIdenticalMetalV2", "MojolearnMemberSelectFastMetalV2",
            "MojolearnMemberSelectIdenticalCUDAV2", "MojolearnMemberSelectFastCUDAV2",
            "MojolearnMemberSelectIdenticalHIPV2", "MojolearnMemberSelectFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_FORECAST:
        return _member_slots[
            "MojolearnMemberForecastIdenticalCPUV2", "MojolearnMemberForecastFastCPUV2",
            "MojolearnMemberForecastIdenticalMetalV2", "MojolearnMemberForecastFastMetalV2",
            "MojolearnMemberForecastIdenticalCUDAV2", "MojolearnMemberForecastFastCUDAV2",
            "MojolearnMemberForecastIdenticalHIPV2", "MojolearnMemberForecastFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_CHOLESKY:
        return _member_slots[
            "MojolearnMemberCholeskyIdenticalCPUV2", "MojolearnMemberCholeskyFastCPUV2",
            "MojolearnMemberCholeskyIdenticalMetalV2", "MojolearnMemberCholeskyFastMetalV2",
            "MojolearnMemberCholeskyIdenticalCUDAV2", "MojolearnMemberCholeskyFastCUDAV2",
            "MojolearnMemberCholeskyIdenticalHIPV2", "MojolearnMemberCholeskyFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_ENSEMBLE:
        return _member_slots[
            "MojolearnMemberEnsembleIdenticalCPUV2", "MojolearnMemberEnsembleFastCPUV2",
            "MojolearnMemberEnsembleIdenticalMetalV2", "MojolearnMemberEnsembleFastMetalV2",
            "MojolearnMemberEnsembleIdenticalCUDAV2", "MojolearnMemberEnsembleFastCUDAV2",
            "MojolearnMemberEnsembleIdenticalHIPV2", "MojolearnMemberEnsembleFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_SEARCH:
        return _member_slots[
            "MojolearnMemberSearchIdenticalCPUV2", "MojolearnMemberSearchFastCPUV2",
            "MojolearnMemberSearchIdenticalMetalV2", "MojolearnMemberSearchFastMetalV2",
            "MojolearnMemberSearchIdenticalCUDAV2", "MojolearnMemberSearchFastCUDAV2",
            "MojolearnMemberSearchIdenticalHIPV2", "MojolearnMemberSearchFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_PIPELINE:
        return _member_slots[
            "MojolearnMemberPipelineIdenticalCPUV2", "MojolearnMemberPipelineFastCPUV2",
            "MojolearnMemberPipelineIdenticalMetalV2", "MojolearnMemberPipelineFastMetalV2",
            "MojolearnMemberPipelineIdenticalCUDAV2", "MojolearnMemberPipelineFastCUDAV2",
            "MojolearnMemberPipelineIdenticalHIPV2", "MojolearnMemberPipelineFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_TSNE:
        return _member_slots[
            "MojolearnMemberTsneIdenticalCPUV2", "MojolearnMemberTsneFastCPUV2",
            "MojolearnMemberTsneIdenticalMetalV2", "MojolearnMemberTsneFastMetalV2",
            "MojolearnMemberTsneIdenticalCUDAV2", "MojolearnMemberTsneFastCUDAV2",
            "MojolearnMemberTsneIdenticalHIPV2", "MojolearnMemberTsneFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_FORECAST_SEQ:
        return _member_slots[
            "MojolearnMemberForecastSeqIdenticalCPUV2", "MojolearnMemberForecastSeqFastCPUV2",
            "MojolearnMemberForecastSeqIdenticalMetalV2", "MojolearnMemberForecastSeqFastMetalV2",
            "MojolearnMemberForecastSeqIdenticalCUDAV2", "MojolearnMemberForecastSeqFastCUDAV2",
            "MojolearnMemberForecastSeqIdenticalHIPV2", "MojolearnMemberForecastSeqFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_SURVIVAL:
        return _member_slots[
            "MojolearnMemberSurvivalIdenticalCPUV2", "MojolearnMemberSurvivalFastCPUV2",
            "MojolearnMemberSurvivalIdenticalMetalV2", "MojolearnMemberSurvivalFastMetalV2",
            "MojolearnMemberSurvivalIdenticalCUDAV2", "MojolearnMemberSurvivalFastCUDAV2",
            "MojolearnMemberSurvivalIdenticalHIPV2", "MojolearnMemberSurvivalFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_SURVX:
        return _member_slots[
            "MojolearnMemberSurvxIdenticalCPUV2", "MojolearnMemberSurvxFastCPUV2",
            "MojolearnMemberSurvxIdenticalMetalV2", "MojolearnMemberSurvxFastMetalV2",
            "MojolearnMemberSurvxIdenticalCUDAV2", "MojolearnMemberSurvxFastCUDAV2",
            "MojolearnMemberSurvxIdenticalHIPV2", "MojolearnMemberSurvxFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_SEQMC:
        return _member_slots[
            "MojolearnMemberSeqmcIdenticalCPUV2", "MojolearnMemberSeqmcFastCPUV2",
            "MojolearnMemberSeqmcIdenticalMetalV2", "MojolearnMemberSeqmcFastMetalV2",
            "MojolearnMemberSeqmcIdenticalCUDAV2", "MojolearnMemberSeqmcFastCUDAV2",
            "MojolearnMemberSeqmcIdenticalHIPV2", "MojolearnMemberSeqmcFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_STATESPACE:
        return _member_slots[
            "MojolearnMemberStatespaceIdenticalCPUV2", "MojolearnMemberStatespaceFastCPUV2",
            "MojolearnMemberStatespaceIdenticalMetalV2", "MojolearnMemberStatespaceFastMetalV2",
            "MojolearnMemberStatespaceIdenticalCUDAV2", "MojolearnMemberStatespaceFastCUDAV2",
            "MojolearnMemberStatespaceIdenticalHIPV2", "MojolearnMemberStatespaceFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_MIXEDMODELS:
        return _member_slots[
            "MojolearnMemberMixedModelsIdenticalCPUV2", "MojolearnMemberMixedModelsFastCPUV2",
            "MojolearnMemberMixedModelsIdenticalMetalV2", "MojolearnMemberMixedModelsFastMetalV2",
            "MojolearnMemberMixedModelsIdenticalCUDAV2", "MojolearnMemberMixedModelsFastCUDAV2",
            "MojolearnMemberMixedModelsIdenticalHIPV2", "MojolearnMemberMixedModelsFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_BAYES:
        return _member_slots[
            "MojolearnMemberBayesIdenticalCPUV2", "MojolearnMemberBayesFastCPUV2",
            "MojolearnMemberBayesIdenticalMetalV2", "MojolearnMemberBayesFastMetalV2",
            "MojolearnMemberBayesIdenticalCUDAV2", "MojolearnMemberBayesFastCUDAV2",
            "MojolearnMemberBayesIdenticalHIPV2", "MojolearnMemberBayesFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_NLME:
        return _member_slots[
            "MojolearnMemberNlmeIdenticalCPUV2", "MojolearnMemberNlmeFastCPUV2",
            "MojolearnMemberNlmeIdenticalMetalV2", "MojolearnMemberNlmeFastMetalV2",
            "MojolearnMemberNlmeIdenticalCUDAV2", "MojolearnMemberNlmeFastCUDAV2",
            "MojolearnMemberNlmeIdenticalHIPV2", "MojolearnMemberNlmeFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_GEOSTAT:
        return _member_slots[
            "MojolearnMemberGeostatIdenticalCPUV2", "MojolearnMemberGeostatFastCPUV2",
            "MojolearnMemberGeostatIdenticalMetalV2", "MojolearnMemberGeostatFastMetalV2",
            "MojolearnMemberGeostatIdenticalCUDAV2", "MojolearnMemberGeostatFastCUDAV2",
            "MojolearnMemberGeostatIdenticalHIPV2", "MojolearnMemberGeostatFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_COPULA:
        return _member_slots[
            "MojolearnMemberCopulaIdenticalCPUV2", "MojolearnMemberCopulaFastCPUV2",
            "MojolearnMemberCopulaIdenticalMetalV2", "MojolearnMemberCopulaFastMetalV2",
            "MojolearnMemberCopulaIdenticalCUDAV2", "MojolearnMemberCopulaFastCUDAV2",
            "MojolearnMemberCopulaIdenticalHIPV2", "MojolearnMemberCopulaFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_RANDSTREAM:
        return _member_slots[
            "MojolearnMemberRandStreamIdenticalCPUV2", "MojolearnMemberRandStreamFastCPUV2",
            "MojolearnMemberRandStreamIdenticalMetalV2", "MojolearnMemberRandStreamFastMetalV2",
            "MojolearnMemberRandStreamIdenticalCUDAV2", "MojolearnMemberRandStreamFastCUDAV2",
            "MojolearnMemberRandStreamIdenticalHIPV2", "MojolearnMemberRandStreamFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_CAUSAL:
        return _member_slots[
            "MojolearnMemberCausalIdenticalCPUV2", "MojolearnMemberCausalFastCPUV2",
            "MojolearnMemberCausalIdenticalMetalV2", "MojolearnMemberCausalFastMetalV2",
            "MojolearnMemberCausalIdenticalCUDAV2", "MojolearnMemberCausalFastCUDAV2",
            "MojolearnMemberCausalIdenticalHIPV2", "MojolearnMemberCausalFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_CONFORMAL:
        return _member_slots[
            "MojolearnMemberConformalIdenticalCPUV2", "MojolearnMemberConformalFastCPUV2",
            "MojolearnMemberConformalIdenticalMetalV2", "MojolearnMemberConformalFastMetalV2",
            "MojolearnMemberConformalIdenticalCUDAV2", "MojolearnMemberConformalFastCUDAV2",
            "MojolearnMemberConformalIdenticalHIPV2", "MojolearnMemberConformalFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_EXPLAIN:
        return _member_slots[
            "MojolearnMemberExplainIdenticalCPUV2", "MojolearnMemberExplainFastCPUV2",
            "MojolearnMemberExplainIdenticalMetalV2", "MojolearnMemberExplainFastMetalV2",
            "MojolearnMemberExplainIdenticalCUDAV2", "MojolearnMemberExplainFastCUDAV2",
            "MojolearnMemberExplainIdenticalHIPV2", "MojolearnMemberExplainFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_SPLIT:
        return _member_slots[
            "MojolearnMemberSplitIdenticalCPUV2", "MojolearnMemberSplitFastCPUV2",
            "MojolearnMemberSplitIdenticalMetalV2", "MojolearnMemberSplitFastMetalV2",
            "MojolearnMemberSplitIdenticalCUDAV2", "MojolearnMemberSplitFastCUDAV2",
            "MojolearnMemberSplitIdenticalHIPV2", "MojolearnMemberSplitFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_FORECAST_X:
        return _member_slots[
            "MojolearnMemberForecastXIdenticalCPUV2", "MojolearnMemberForecastXFastCPUV2",
            "MojolearnMemberForecastXIdenticalMetalV2", "MojolearnMemberForecastXFastMetalV2",
            "MojolearnMemberForecastXIdenticalCUDAV2", "MojolearnMemberForecastXFastCUDAV2",
            "MojolearnMemberForecastXIdenticalHIPV2", "MojolearnMemberForecastXFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_GRAPH:
        return _member_slots[
            "MojolearnMemberGraphIdenticalCPUV2", "MojolearnMemberGraphFastCPUV2",
            "MojolearnMemberGraphIdenticalMetalV2", "MojolearnMemberGraphFastMetalV2",
            "MojolearnMemberGraphIdenticalCUDAV2", "MojolearnMemberGraphFastCUDAV2",
            "MojolearnMemberGraphIdenticalHIPV2", "MojolearnMemberGraphFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_SIGNAL:
        return _member_slots[
            "MojolearnMemberSignalIdenticalCPUV2", "MojolearnMemberSignalFastCPUV2",
            "MojolearnMemberSignalIdenticalMetalV2", "MojolearnMemberSignalFastMetalV2",
            "MojolearnMemberSignalIdenticalCUDAV2", "MojolearnMemberSignalFastCUDAV2",
            "MojolearnMemberSignalIdenticalHIPV2", "MojolearnMemberSignalFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_FFT:
        return _member_slots[
            "MojolearnMemberFftIdenticalCPUV2", "MojolearnMemberFftFastCPUV2",
            "MojolearnMemberFftIdenticalMetalV2", "MojolearnMemberFftFastMetalV2",
            "MojolearnMemberFftIdenticalCUDAV2", "MojolearnMemberFftFastCUDAV2",
            "MojolearnMemberFftIdenticalHIPV2", "MojolearnMemberFftFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_BIOMED:
        return _member_slots[
            "MojolearnMemberBiomedIdenticalCPUV2", "MojolearnMemberBiomedFastCPUV2",
            "MojolearnMemberBiomedIdenticalMetalV2", "MojolearnMemberBiomedFastMetalV2",
            "MojolearnMemberBiomedIdenticalCUDAV2", "MojolearnMemberBiomedFastCUDAV2",
            "MojolearnMemberBiomedIdenticalHIPV2", "MojolearnMemberBiomedFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_SIGNAL_SPATIAL:
        return _member_slots[
            "MojolearnMemberSignalSpatialIdenticalCPUV2", "MojolearnMemberSignalSpatialFastCPUV2",
            "MojolearnMemberSignalSpatialIdenticalMetalV2", "MojolearnMemberSignalSpatialFastMetalV2",
            "MojolearnMemberSignalSpatialIdenticalCUDAV2", "MojolearnMemberSignalSpatialFastCUDAV2",
            "MojolearnMemberSignalSpatialIdenticalHIPV2", "MojolearnMemberSignalSpatialFastHIPV2",
            publish](mode, vendor, publisher, entry)
    comptime if family == MEMBER_FAMILY_COVARIANCE:
        return _member_slots[
            "MojolearnMemberCovarianceIdenticalCPUV2", "MojolearnMemberCovarianceFastCPUV2",
            "MojolearnMemberCovarianceIdenticalMetalV2", "MojolearnMemberCovarianceFastMetalV2",
            "MojolearnMemberCovarianceIdenticalCUDAV2", "MojolearnMemberCovarianceFastCUDAV2",
            "MojolearnMemberCovarianceIdenticalHIPV2", "MojolearnMemberCovarianceFastHIPV2",
            publish](mode, vendor, publisher, entry)
    raise Error("member table: unknown family")


def member_table_resolve(family: Int, mode: Int, vendor: Int, absent: NativeDescriptorCall) raises -> EntryRef:
    """`member_table[family, 0]` for a family number known only at run time
    (a caller that read it from the member's class). `absent` is any entry
    pointer; a resolution does not read it."""
    if family == MEMBER_FAMILY_LINEAR:
        return member_table[MEMBER_FAMILY_LINEAR, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_LOGISTIC:
        return member_table[MEMBER_FAMILY_LOGISTIC, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_XLINEAR:
        return member_table[MEMBER_FAMILY_XLINEAR, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_SGD:
        return member_table[MEMBER_FAMILY_SGD, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_CD:
        return member_table[MEMBER_FAMILY_CD, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_LINEAR_SVM:
        return member_table[MEMBER_FAMILY_LINEAR_SVM, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_KERNEL_SVM:
        return member_table[MEMBER_FAMILY_KERNEL_SVM, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_KERNEL_RIDGE:
        return member_table[MEMBER_FAMILY_KERNEL_RIDGE, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_KERNEL_APPROX:
        return member_table[MEMBER_FAMILY_KERNEL_APPROX, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_NAIVE_BAYES:
        return member_table[MEMBER_FAMILY_NAIVE_BAYES, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_DISCRIMINANT:
        return member_table[MEMBER_FAMILY_DISCRIMINANT, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_NEIGHBORS:
        return member_table[MEMBER_FAMILY_NEIGHBORS, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_XNEIGHBORS:
        return member_table[MEMBER_FAMILY_XNEIGHBORS, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_TREE:
        return member_table[MEMBER_FAMILY_TREE, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_FOREST:
        return member_table[MEMBER_FAMILY_FOREST, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_EXTRA_TREES:
        return member_table[MEMBER_FAMILY_EXTRA_TREES, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_GBDT:
        return member_table[MEMBER_FAMILY_GBDT, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_DART:
        return member_table[MEMBER_FAMILY_DART, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_ISOLATION_FOREST:
        return member_table[MEMBER_FAMILY_ISOLATION_FOREST, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_MLP:
        return member_table[MEMBER_FAMILY_MLP, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_SEQUENCE:
        return member_table[MEMBER_FAMILY_SEQUENCE, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_CNN:
        return member_table[MEMBER_FAMILY_CNN, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_PLS:
        return member_table[MEMBER_FAMILY_PLS, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_GP:
        return member_table[MEMBER_FAMILY_GP, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_KMEANS:
        return member_table[MEMBER_FAMILY_KMEANS, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_XCLUSTER:
        return member_table[MEMBER_FAMILY_XCLUSTER, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_MIXTURE:
        return member_table[MEMBER_FAMILY_MIXTURE, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_DENSITY:
        return member_table[MEMBER_FAMILY_DENSITY, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_HDBSCAN:
        return member_table[MEMBER_FAMILY_HDBSCAN, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_HIERARCHY:
        return member_table[MEMBER_FAMILY_HIERARCHY, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_SPECTRAL:
        return member_table[MEMBER_FAMILY_SPECTRAL, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_DECOMPOSITION:
        return member_table[MEMBER_FAMILY_DECOMPOSITION, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_XDECOMP:
        return member_table[MEMBER_FAMILY_XDECOMP, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_MANIFOLD:
        return member_table[MEMBER_FAMILY_MANIFOLD, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_SCALER:
        return member_table[MEMBER_FAMILY_SCALER, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_PREP:
        return member_table[MEMBER_FAMILY_PREP, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_SELECT:
        return member_table[MEMBER_FAMILY_SELECT, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_FORECAST:
        return member_table[MEMBER_FAMILY_FORECAST, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_CHOLESKY:
        return member_table[MEMBER_FAMILY_CHOLESKY, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_ENSEMBLE:
        return member_table[MEMBER_FAMILY_ENSEMBLE, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_SEARCH:
        return member_table[MEMBER_FAMILY_SEARCH, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_PIPELINE:
        return member_table[MEMBER_FAMILY_PIPELINE, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_TSNE:
        return member_table[MEMBER_FAMILY_TSNE, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_FORECAST_SEQ:
        return member_table[MEMBER_FAMILY_FORECAST_SEQ, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_SURVIVAL:
        return member_table[MEMBER_FAMILY_SURVIVAL, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_SURVX:
        return member_table[MEMBER_FAMILY_SURVX, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_SEQMC:
        return member_table[MEMBER_FAMILY_SEQMC, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_STATESPACE:
        return member_table[MEMBER_FAMILY_STATESPACE, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_MIXEDMODELS:
        return member_table[MEMBER_FAMILY_MIXEDMODELS, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_BAYES:
        return member_table[MEMBER_FAMILY_BAYES, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_NLME:
        return member_table[MEMBER_FAMILY_NLME, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_GEOSTAT:
        return member_table[MEMBER_FAMILY_GEOSTAT, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_COPULA:
        return member_table[MEMBER_FAMILY_COPULA, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_RANDSTREAM:
        return member_table[MEMBER_FAMILY_RANDSTREAM, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_CAUSAL:
        return member_table[MEMBER_FAMILY_CAUSAL, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_CONFORMAL:
        return member_table[MEMBER_FAMILY_CONFORMAL, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_EXPLAIN:
        return member_table[MEMBER_FAMILY_EXPLAIN, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_SPLIT:
        return member_table[MEMBER_FAMILY_SPLIT, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_FORECAST_X:
        return member_table[MEMBER_FAMILY_FORECAST_X, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_GRAPH:
        return member_table[MEMBER_FAMILY_GRAPH, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_SIGNAL:
        return member_table[MEMBER_FAMILY_SIGNAL, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_FFT:
        return member_table[MEMBER_FAMILY_FFT, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_BIOMED:
        return member_table[MEMBER_FAMILY_BIOMED, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_SIGNAL_SPATIAL:
        return member_table[MEMBER_FAMILY_SIGNAL_SPATIAL, 0](mode, vendor, 0, absent)
    if family == MEMBER_FAMILY_COVARIANCE:
        return member_table[MEMBER_FAMILY_COVARIANCE, 0](mode, vendor, 0, absent)
    raise Error("member table: unknown family number " + String(family))

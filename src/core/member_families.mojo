# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The member ABI's family record (core/member_abi.mojo): every family number,
its name in a refusal, and the rules read by number. A family's entry is named
by its route rows (`member_route_rows_*.mojo`), one per column.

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
route row names the entry directly. core/member_family_count.mojo's
MEMBER_FAMILY_COUNT is
raised with it (imported by no unit: the checks and the tools read it). The
tools read the record and the leaves together (tools/ops/capi_split.py
`family_record_texts`). Nothing an existing family reads changes: its number is
the compile-time constant it always was. A refusal that names a family by a
number known only at run time (`member_family_name`) names a leaf family by its
number ("family <n>").
"""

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
# lane wire-core (2026-12-07, docs/plans/WIRE_WAVE1_CONTRACT.md A1): the wave-1 parallel lanes, the C library's alone.
# CAUSAL keeps 54 (its lane's files use that constant).
# 76 is retired (lane w540-p4, NO_DUPLICATES P4): it was PARALLEL, lane P1b's four holder classes
# (the retired forest predictor holder, the retired parallel query holder, the retired reference-sharded k-NN holder, the retired distributed IVF holder), merged into the
# estimators' own `devices`; not reused, so no stale handle or route row of it can name another family
comptime MEMBER_FAMILY_CROSS_VENDOR = 77    # lane P1c: BatchFeed, LearningRateTable, Coordinator
# lane w550-a17 (2026-12-20): scikit-learn's text feature extraction and hashers (tokenizer/text_features_member.mojo),
# the C library's alone, in the tokenizer unit beside the code it reads
comptime MEMBER_FAMILY_TEXT_FEATURES = 78   # CountVectorizer, TfidfVectorizer, HashingVectorizer, TfidfTransformer,
                                            # FeatureHasher, DictVectorizer
# lane w550-a4 (2026-12-20, task A4 of ~/mojolearn-evidence/briefs-20261220b/w523-result.md): the C library's alone
# (route rows x_linear/member_route_rows_linext.mojo).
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

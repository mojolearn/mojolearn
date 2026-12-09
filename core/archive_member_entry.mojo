# SPDX-License-Identifier: Apache-2.0
"""THE MODEL FILE BODIES OF THE C LIBRARY (lane P3-S1 SAVE-LOAD, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md
section 6): the three bodies the C entries `mojolearn_model_save`, `mojolearn_model_load` and `mojolearn_model_format`
call (the entries themselves are the wiring lane's, capi/mojolearn_core_capi.mojo; their exact text is in
~/mojolearn-evidence/briefs-20261206/p3-s1-RESULT.md, WIRING LINES):

  archive_model_format(bytes, length) -> String
        the format tag of a model file ("mojolearn-kmeans-1", ...), without loading it
  archive_model_save(plan, record, state) -> List[UInt8]
        the model file's BYTES of a fitted state made by name: the file the Python package's `save` writes for
        the same fit (one writer: core/native_archive_writer.mojo and its siblings), framed as its ZIP
  archive_model_save_into(plan, record, state, buf, cap) -> Int
        mojolearn_model_save's two-call protocol over it: built once at the sizing call, kept, copied at the next
  archive_model_load(bytes, length, device) -> MemberNamed
        a fitted state from a model file of any format this library serves, saved by the Python package or by C
        (one reader: core/native_archive_reader.mojo and its siblings), made by name so that every attribute,
        method, digest and refusal of a state made by name holds for it; its fitted shape is kept (O3)

One format, one reader, one writer: a file saved by the Python package loads through C and predicts what the saved
model predicts; a file saved through C loads in the Python package. The per-format bodies are
core/archive_member_{cluster,linear,decomp,trees,neighbors}.mojo; the shared part core/archive_member_common.mojo.

THE FORMATS (40 tags, and the later ones each named below with its lane: the 33 the core's reader and writer name, and the 7 the spec listed as Python-only, which the
core's reader and writer already take by parameter: the two `-parallel-groves-1` forest tags by the groves word,
`mojolearn-iforest-1` by the reader's format-1 branch, the four ANN index tags by the reader's layout table):
  served here (save and load): kmeans-1, scaler-1, linear-1 (load) / linear-2, cd-1, logistic-1, cholesky-1, pca-1,
    tsvd-1, kernel-ridge-1, nystroem-1, rbf-sampler-1, randomforest-1 (+ groves), extratrees-1 (+ groves),
    iforest-1 (load) / iforest-2, dbscan-1, kde-1, gmm-1, agglomerative-1, spectral-1, knn-1, and (lane
    AUDIT-P3-S1) svc-1, svr-1 (core/archive_member_svm.mojo), umap-1 (core/archive_member_manifold.mojo), and (lane
    lack-a2) gbdt-1 (core/archive_member_gbdt.mojo: GradientBoosting, OrderedRMSE, ExperimentalTwoLevelFeatureFreq;
    the two scikit-learn adapters refuse save in the Python package's words), arima-1 / arima-2, gp-1,
    mojolearn.gpc.v1 (lane lack-a2) and holtwinters-1 (lane lack-a3, core/archive_member_forecast.mojo: the
    component file, no endog, no refit) and hdbscan-2 (lane lack-a3, core/archive_member_cluster.mojo: the owned
    state's read and write, no fit); radius-1, ivf-flat-1, cagra-2, ivf-pq-1, ivf-rabitq-1 and ivf-sq-1 (lane
    lack-b2, core/archive_member_neighbors.mojo)
  and (lane nn-graph2) embedding-1 (core/archive_member_embedding.mojo: Embedding, family 64 kind 16)
  and (lane verify-in-core round 3, P3-MF) module-1 (core/archive_member_module.mojo: Mamba1Block, Mamba2Block,
    Mamba3Block, TransformerBlock, Conv1d, Conv2d, BatchNorm1d, BatchNorm2d, BasicBlock and the six recurrent
    estimators by IMPORT of their blocks; GCNConv, SAGEConv and MoEBlock by their load_state_dict)
  refused in words, the owed work and its owner named (`archive_pending`): none today
  A loaded state refuses, in Python's words, every public attribute the file does not hold (`ArchiveLoad.not_held`)

THE TWO-CALL SAVE (`archive_model_save_into`): the sizing call builds the file once and keeps its bytes on the state's
record; the copy call takes them (lane AUDIT-P3-S1; was: built twice).

Python-free. Cost: once per save or load (the ZIP framing and decoding across the host's cores inside); nothing per
call or per row of any other operation.
"""
from std.memory import unsafe_memcpy
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.device_work_lock import DeviceWorkHold
from core.member_host_door import MemberNamed, member_host_adopt
# lane wire-core (lane LM2 W5): the byte language model's JSON checkpoint as its model file
from core.member_families import MEMBER_FAMILY_LM_BYTE
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT
# lane split-build round 2: the byte-LM bodies through core/seam_language.mojo (inlined direct calls in the single
# library; through the language unit in a split build)
from core.seam_language import (
    seam_byte_lm_model_save, seam_byte_lm_model_format_is, seam_byte_lm_trainer_from_checkpoint_bytes,
)

comptime _BYTE_LM_FORMAT = "mojolearn.small-byte-lm-json-checkpoint.v1"
from core.member_schema import schema_find
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import (
    archive_members_of, archive_saved_text, archive_zip_bytes, archive_load_state, ArchiveLoad,
)
from core.archive_member_cluster import (
    archive_save_kmeans, archive_load_kmeans, archive_save_dbscan, archive_load_dbscan, archive_save_kde,
    archive_load_kde, archive_save_gmm, archive_load_gmm, archive_save_agglomerative, archive_load_agglomerative,
    archive_save_spectral, archive_load_spectral,
)
from core.archive_member_cluster import archive_save_hdbscan, archive_load_hdbscan  # lane lack-a3
from core.archive_member_linear import (
    archive_save_standard, archive_load_standard, archive_save_minmax, archive_load_minmax, archive_save_linear,
    archive_load_linear, archive_save_cd, archive_load_cd, archive_save_logistic, archive_load_logistic,
    archive_save_cholesky, archive_load_cholesky,
)
from core.archive_member_decomp import (
    archive_save_decomposition, archive_load_decomposition, archive_save_kernel_ridge, archive_load_kernel_ridge,
    archive_save_kernel_approx, archive_load_kernel_approx,
)
from core.archive_member_trees import archive_save_forest, archive_load_forest, archive_save_iforest, archive_load_iforest
from core.archive_member_neighbors import (
    archive_save_knn, archive_load_knn, archive_save_radius, archive_load_radius, archive_save_ivf, archive_load_ivf,
    archive_save_ann, archive_load_ann, archive_ann_table,
)
from core.archive_member_svm import archive_save_svc, archive_save_svr, archive_load_svm
from core.archive_member_manifold import archive_save_umap, archive_load_umap
from core.archive_member_common import ArchiveBlock
from core.member_abi import MEMBER_U8
# lane NN2a2 (2026-12-07): Sequential's model file is the MLCKPT01 checkpoint (autograd/model_checkpoint.mojo), not a
# ZIP: saved and loaded through its member (sequence/sequential_member.mojo), told apart by its magic
from sequence.sequential_blocks import SEQ_BLOCK_CHECKPOINT
from core.seam_neural import seam_sequential_model_bytes, seam_scvi_file_bytes, seam_scvi_archive_load
from core.seam_neural import seam_scvi_publish_late
# lane nn-scvi (W6; applied by lane wire-core2): SCVI's model file (Python's model.npz bytes, "mojolearn-scvi-1") is
# written and read by its member's own bodies
from core.member_families import MEMBER_FAMILY_NN_SCVI
from core.member_abi import MEMBER_BLOCK_FAMILY
from autograd.scvi_schema import SCVI_FILE_FORMAT  # a words module (no model code)

#: the MLCKPT01 container's tag as mojolearn_model_format answers it (training/CHECKPOINT_FORMAT.md: its magic)
comptime ARCHIVE_SEQUENTIAL_TAG = "MLCKPT01"


def _is_mlckpt(bytes: Int, length: Int) -> Bool:
    """The bytes begin with the MLCKPT01 magic (4D 4C 43 4B 50 54 30 31). Eight compares, once per load."""
    if length < 8 or bytes == 0:
        return False
    var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=bytes)
    var magic: List[Int] = [0x4D, 0x4C, 0x43, 0x4B, 0x50, 0x54, 0x30, 0x31]
    for k in range(8):  # small-loop(8: the magic's bytes)
        if Int(p[k]) != magic[k]:
            return False
    return True


def _sequential_class(name: String) -> Bool:
    """A state made by Sequential or one of its named constructors (C56)."""
    return name == "Sequential" or name == "UNet" or name == "LanguageModel"
from core.archive_member_gbdt import archive_save_gbdt, archive_load_gbdt, archive_gbdt_class, archive_gbdt_adapter
from core.archive_member_forecast import archive_save_arima, archive_load_arima
from core.archive_member_forecast import archive_save_holtwinters, archive_load_holtwinters  # lane lack-a3
from core.archive_member_gp import archive_save_gpr, archive_load_gpr, archive_save_gpc, archive_load_gpc
from core.archive_member_embedding import archive_save_embedding, archive_load_embedding  # lane nn-graph2
# lane verify-in-core round 3 (P3-MF): the module classes' model file (blocks imported, or arrays delivered)
from core.archive_member_module import (
    ARCHIVE_MODULE_FORMAT, archive_module_class, archive_save_module, archive_load_module, archive_module_delivers,
    archive_load_module_deliver,
)
# lane old-python-core r2 F1: a `.npy` header's invalid escape raised as the old door's DeprecationWarning
from core.member_notice_text import member_npy_escape_text, MEMBER_NOTICE_CATEGORY_DEPRECATION


#: The refusal of a format whose member state is served through C but whose file is not yet: the exact owed work.
def archive_pending(tag: String) -> String:
    if tag == "mojolearn-gp-1" or tag == "mojolearn.gpc.v1":
        return ("NotImplementedError: mojolearn core C API: " + tag + " files are not read or written through the C "
            + "library yet: a saved Gaussian process carries its fitted kernel as a postfix node table (kinds, params, "
            + "ls_len, ls) that a construction by name cannot take until kernel objects are values of the C library "
            + "(core/schema/gp.json `kernel`: the GP pass, SCHEMA_READER_SPEC 4.2)")
    return ("NotImplementedError: mojolearn core C API: the model file is " + tag + ", whose estimator has no C "
        + "state yet (docs/plans/C_LIBRARY_PASS3_SPEC.md section 7: " + _owner(tag) + " serves the class and its "
        + "file through core/archive_member_entry.mojo)")


def _owner(tag: String) -> String:
    """The pass-3 lane (spec 7.1 / 7.2) whose class a not-yet-served format belongs to."""
    # (lane lack-a3) arima-1 / -2, gbdt-1 (lane lack-a2), holtwinters-1 and hdbscan-2 are served by `_load_of`: their
    # branches here, unreachable since, are removed (merge, wire-gen2: radius-1 / ivf-flat-1 are lane lack-b2's,
    # served too)
    if (tag == "mojolearn-cagra-2"
            or tag == "mojolearn-ivf-pq-1" or tag == "mojolearn-ivf-rabitq-1" or tag == "mojolearn-ivf-sq-1"):
        return String("lane M-NBR (RadiusNeighbors*, IVFIndex and the four ANN index kinds)")
    # (lane nn-graph2) embedding-1 is served by `_load_of` / `_save_members` (core/archive_member_embedding.mojo)
    return String("the lane that serves its class")


def archive_class_format(name: String) -> String:
    """The model file format tag the core WRITES for Python class `name` (`_save_members`'s classes; decision (m): the
    C library's mojolearn_estimator_model_format and GEN's manifest "model_format" read it), "" when the class has no
    file the core writes (its save is refused in words: `archive_pending` names the GP's). A forest fitted with the
    parallel-groves engine writes its `-parallel-groves-1` variant: the class's tag here is the format family's base.
    Pure; one compare chain, once per ask."""
    if name == "KMeans":
        return String("mojolearn-kmeans-1")
    if name == "SmallByteLanguageModelTrainer" or name == "LanguageModelTrainer":
        return String(_BYTE_LM_FORMAT)  # lane LM2 (W5): its JSON checkpoint
    if name == "StandardScaler" or name == "MinMaxScaler":
        return String("mojolearn-scaler-1")
    if name == "LinearRegression" or name == "Ridge":
        return String("mojolearn-linear-2")
    if name == "ElasticNet" or name == "Lasso":
        return String("mojolearn-cd-1")
    if name == "LogisticRegression":
        return String("mojolearn-logistic-1")
    if name == "Cholesky":
        return String("mojolearn-cholesky-1")
    if name == "PCA":
        return String("mojolearn-pca-1")
    if name == "TruncatedSVD":
        return String("mojolearn-tsvd-1")
    if name == "KernelRidge":
        return String("mojolearn-kernel-ridge-1")
    if name == "Nystroem":
        return String("mojolearn-nystroem-1")
    if name == "RBFSampler":
        return String("mojolearn-rbf-sampler-1")
    if (name == "RandomForestClassifier" or name == "RandomForestRegressor" or name == "DecisionTreeClassifier"
            or name == "DecisionTreeRegressor"):
        return String("mojolearn-randomforest-1")
    if name == "ExtraTreesClassifier" or name == "ExtraTreesRegressor":
        return String("mojolearn-extratrees-1")
    if name == "IsolationForest":
        return String("mojolearn-iforest-2")
    if name == "DBSCAN":
        return String("mojolearn-dbscan-1")
    if name == "KernelDensity":
        return String("mojolearn-kde-1")
    if name == "GaussianMixture":
        return String("mojolearn-gmm-1")
    if name == "AgglomerativeClustering":
        return String("mojolearn-agglomerative-1")
    if name == "SpectralClustering":
        return String("mojolearn-spectral-1")
    if name == "NearestNeighbors" or name == "KNeighborsClassifier" or name == "KNeighborsRegressor":
        return String("mojolearn-knn-1")
    if name == "RadiusNeighbors":
        return String("mojolearn-radius-1")  # lane lack-b2
    if name == "IVFIndex":
        return String("mojolearn-ivf-flat-1")  # lane lack-b2
    if name == "IVFPQIndex":
        return String("mojolearn-ivf-pq-1")  # lane lack-b2
    if name == "CagraIndex":
        return String("mojolearn-cagra-2")  # lane lack-b2
    if name == "IVFSQIndex":
        return String("mojolearn-ivf-sq-1")  # lane lack-b2
    if name == "IVFRaBitQIndex":
        return String("mojolearn-ivf-rabitq-1")  # lane lack-b2
    if name == "SVC":
        return String("mojolearn-svc-1")
    if name == "SVR":
        return String("mojolearn-svr-1")
    if name == "UMAP":
        return String("mojolearn-umap-1")
    if name == "GradientBoosting" or name == "OrderedRMSE" or name == "ExperimentalTwoLevelFeatureFreq":
        return String("mojolearn-gbdt-1")
    if _sequential_class(name):
        return String(ARCHIVE_SEQUENTIAL_TAG)
    if name == "ARIMA":
        return String("mojolearn-arima-1")  # (arima-2 when fitted with regressors: the same family)
    if name == "GaussianProcessRegressor":
        return String("mojolearn-gp-1")
    if name == "GaussianProcessClassifier":
        return String("mojolearn.gpc.v1")
    if name == "ExponentialSmoothing":
        return String("mojolearn-holtwinters-1")
    if name == "HDBSCAN":
        return String("mojolearn-hdbscan-2")
    if name == "SCVI":
        return String(SCVI_FILE_FORMAT)  # lane nn-scvi (W6; applied by lane wire-core2)
    if _embedding_class(name):
        return String("mojolearn-embedding-1")  # lane nn-graph2 (core/archive_member_embedding.mojo)
    if archive_module_class(name):
        return String(ARCHIVE_MODULE_FORMAT)  # lane verify-in-core r3 (core/archive_member_module.mojo)
    return String("")


def _embedding_class(name: String) -> Bool:
    """A state made by Embedding or its named constructor (C56)."""
    return name == "Embedding" or name == "Embedding.from_pretrained"


def _not_held(saved: String, tag: String) -> Error:
    return Error("ValueError: mojolearn: the model bytes were saved by " + saved + ", which " + tag + " does not hold")


def archive_model_format(bytes: Int, length: Int) raises -> String:
    """The format tag of the model file `bytes[0 .. length)` (borrowed for the call), without loading it."""
    if seam_byte_lm_model_format_is(bytes, length):
        return String(_BYTE_LM_FORMAT)  # lane LM2 (W5): a JSON checkpoint is no zip archive
    if _is_mlckpt(bytes, length):
        return String(ARCHIVE_SEQUENTIAL_TAG)
    var members = archive_members_of(bytes, length)
    var tag = archive_saved_text(members, String("format"))
    _ = members
    return tag^


def _save_members(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """The file's members of a fitted state, by its class (the Python class whose `save` writes the format)."""
    var name = record.name.copy()
    if name == "KMeans":
        return archive_save_kmeans(plan, record, state)
    if name == "StandardScaler":
        return archive_save_standard(plan, record, state)
    if name == "MinMaxScaler":
        return archive_save_minmax(plan, record, state)
    if name == "LinearRegression" or name == "Ridge":
        return archive_save_linear(plan, record, state)
    if name == "ElasticNet" or name == "Lasso":
        return archive_save_cd(plan, record, state)
    if name == "LogisticRegression":
        return archive_save_logistic(plan, record, state)
    if name == "Cholesky":
        return archive_save_cholesky(plan, record, state)
    if name == "PCA" or name == "TruncatedSVD":
        return archive_save_decomposition(plan, record, state, name == "PCA")
    if name == "KernelRidge":
        return archive_save_kernel_ridge(plan, record, state)
    if name == "Nystroem" or name == "RBFSampler":
        return archive_save_kernel_approx(plan, record, state, name == "Nystroem")
    if (name == "RandomForestClassifier" or name == "RandomForestRegressor" or name == "DecisionTreeClassifier"
            or name == "DecisionTreeRegressor"):
        return archive_save_forest(plan, record, state, False)
    if name == "ExtraTreesClassifier" or name == "ExtraTreesRegressor":
        return archive_save_forest(plan, record, state, True)
    if name == "IsolationForest":
        return archive_save_iforest(plan, record, state)
    if name == "DBSCAN":
        return archive_save_dbscan(plan, record, state)
    if name == "KernelDensity":
        return archive_save_kde(plan, record, state)
    if name == "GaussianMixture":
        return archive_save_gmm(plan, record, state)
    if name == "AgglomerativeClustering":
        return archive_save_agglomerative(plan, record, state)
    if name == "SpectralClustering":
        return archive_save_spectral(plan, record, state)
    if name == "NearestNeighbors":
        return archive_save_knn(plan, record, state, 0)
    if name == "KNeighborsClassifier":
        return archive_save_knn(plan, record, state, 1)
    if name == "KNeighborsRegressor":
        return archive_save_knn(plan, record, state, 2)
    if name == "RadiusNeighbors":
        return archive_save_radius(plan, record, state)  # lane lack-b2
    if name == "IVFIndex":
        return archive_save_ivf(plan, record, state)  # lane lack-b2
    if name == "IVFPQIndex" or name == "CagraIndex" or name == "IVFSQIndex" or name == "IVFRaBitQIndex":
        return archive_save_ann(plan, record, state)  # lane lack-b2
    if name == "SVC":
        return archive_save_svc(plan, record, state)
    if name == "SVR":
        return archive_save_svr(plan, record, state)
    if name == "UMAP":
        return archive_save_umap(plan, record, state)
    if (name == "GradientBoosting" or name == "OrderedRMSE" or name == "ExperimentalTwoLevelFeatureFreq"
            or name == "GradientBoostingClassifier" or name == "GradientBoostingRegressor"):
        return archive_save_gbdt(plan, record, state)  # lane lack-a2 (the two adapters refuse in Python's words)
    if name == "ARIMA":
        return archive_save_arima(plan, record, state)  # lane lack-a2 (arima-1, or arima-2 with regressors)
    if name == "GaussianProcessRegressor":
        return archive_save_gpr(plan, record, state)  # lane lack-a2 (was refused: kernels are C values now)
    if name == "GaussianProcessClassifier":
        return archive_save_gpc(plan, record, state)  # lane lack-a2
    if name == "ExponentialSmoothing":
        return archive_save_holtwinters(plan, record, state)  # lane lack-a3 (the component file, no endog)
    if name == "HDBSCAN":
        return archive_save_hdbscan(plan, record, state)  # lane lack-a3 (an owned state with prediction data)
    if _embedding_class(name):
        return archive_save_embedding(plan, record, state)  # lane nn-graph2 (the one writer's members)
    if archive_module_class(name):
        return archive_save_module(plan, record, state)  # lane verify-in-core r3 (mojolearn-module-1)
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_model_save(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[UInt8]:
    """The model file's bytes of the fitted `state` (made by name: its record names the class). The Python save's
    refusals in its words and order (an unfitted state first); a state made by mojolearn_member_new has no class to
    name the format and is refused in words."""
    if not record.named():
        raise Error("ValueError: mojolearn core C API: a state made by mojolearn_member_new has no estimator class, "
            + "whose save format the file is; make it with mojolearn_estimator_new_named")
    if plan.family == MEMBER_FAMILY_LM_BYTE:
        # lane LM2 (W5; applied by lane wire-core): the trainer's file is its JSON checkpoint (Python's
        # export_checkpoint bytes, format "mojolearn.small-byte-lm-json-checkpoint.v1"); the inference and the config
        # have none. One compare for every other family
        if record.kind != 0:
            raise Error("AttributeError: '" + record.name + "' object has no model file (save the trainer's checkpoint)")
        return seam_byte_lm_model_save(state)
    if _sequential_class(record.name):
        # THE DEVICE-WORK LOCK (lane concurrency): a float64 / float16 Sequential's save settles its open wide
        # session (seq_wide: a download, a wait and a device buffer dropped on the image's sequence context) outside
        # any member call; held here with the state's work address (0 on a CPU route: nothing taken)
        var hold = DeviceWorkHold(plan.member.work)
        var bytes = seam_sequential_model_bytes(plan.route, state)
        hold.give()
        return bytes^
    if plan.family == MEMBER_FAMILY_NN_SCVI:
        return seam_scvi_file_bytes(state)  # lane nn-scvi W6: one compare for every other family
    var members = _save_members(plan, record, state)
    var bytes = archive_zip_bytes(members)
    _ = members  # the members' borrowed words (the state's exported blocks) are read by the framing above
    return bytes^


def archive_model_save_into(plan: MemberPlan, mut record: MemberSchemaRecord, state: Int, buf: Int,
                            cap: Int) raises -> Int:
    """THE TWO-CALL PROTOCOL OF mojolearn_model_save, BUILDING THE FILE ONCE (lane AUDIT-P3-S1; was: the C entry
    built the bytes at the sizing call and again at the copy call). Returns the file's length.

      buf == 0   the bytes are built and KEPT on the state's record (`record.save_bytes`), the length answered
      buf != 0   the kept bytes (if any) are taken off the record and copied into buf, else built now; the record
                 keeps nothing after a copy. A buffer shorter than the file is refused in words, nothing written, and
                 the bytes stay kept for the retry

    WHY THE RECORD, AND WHY IT IS SAFE (capi/mojolearn_core.h THREADS): save names a state, and "ONE STATE IS USED
    FROM ONE THREAD AT A TIME: every call that names a state ... reads and writes the state's record without a
    lock", so the kept bytes are read and written under the same contract as every other record field (no lock,
    no second store, no process-wide table). STALENESS: every call that changes what the file would hold changes
    the record first: a fit (`keep_fit`), an import (`forget_fit`) and set_params (a new record swapped in) drop the
    kept bytes (SHARED NEED 1 of audit-p3-s1-RESULT.md), so a copy never answers an older fit; freeing the state
    frees them. Two C libraries (CPU and GPU columns) each own their states' records: nothing is shared. Cost: the
    bytes live from the sizing call to the copy (one file's size), never past the next fit, import or free."""
    var bytes = List[UInt8]()
    swap(bytes, record.save_bytes)  # the record keeps nothing unless put back below
    if buf == 0 or len(bytes) == 0:
        bytes = archive_model_save(plan, record, state)
    var n = len(bytes)
    if buf == 0:
        swap(bytes, record.save_bytes)  # kept for the copy call
        return n
    if cap < n:
        swap(bytes, record.save_bytes)  # kept for the retry with a buffer of the length answered
        raise Error("ValueError: mojolearn core C API: mojolearn_model_save: the model file needs " + String(n)
            + " bytes, buf holds " + String(cap))
    if n > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf), src=bytes.unsafe_ptr(),
            count=n)
    _ = bytes
    return n


def _load_of(members: List[NativeArchiveDecoded], tag: String, saved: String) raises -> ArchiveLoad:
    """The format's load body for `tag` and the class the file names."""
    var index = schema_find(saved)
    if tag == "mojolearn-kmeans-1":
        if saved != "KMeans":
            raise _not_held(saved, tag)
        return archive_load_kmeans(members, index)
    if tag == "mojolearn-scaler-1":
        if saved == "StandardScaler":
            return archive_load_standard(members)
        if saved == "MinMaxScaler":
            return archive_load_minmax(members)
        raise _not_held(saved, tag)
    if tag == "mojolearn-linear-2" or tag == "mojolearn-linear-1":
        if saved != "LinearRegression" and saved != "Ridge":
            raise _not_held(saved, tag)
        return archive_load_linear(members)
    if tag == "mojolearn-cd-1":
        if saved != "ElasticNet" and saved != "Lasso":
            raise _not_held(saved, tag)
        return archive_load_cd(members, index)
    if tag == "mojolearn-logistic-1":
        if saved != "LogisticRegression":
            raise _not_held(saved, tag)
        return archive_load_logistic(members)
    if tag == "mojolearn-cholesky-1":
        return archive_load_cholesky(members)
    if tag == "mojolearn-pca-1" or tag == "mojolearn-tsvd-1":
        var pca = tag == "mojolearn-pca-1"
        if saved != (String("PCA") if pca else String("TruncatedSVD")):
            raise _not_held(saved, tag)
        return archive_load_decomposition(members, pca)
    if tag == "mojolearn-kernel-ridge-1":
        if saved != "KernelRidge":
            raise _not_held(saved, tag)
        return archive_load_kernel_ridge(members, index)
    if tag == "mojolearn-nystroem-1" or tag == "mojolearn-rbf-sampler-1":
        var nystroem = tag == "mojolearn-nystroem-1"
        if saved != (String("Nystroem") if nystroem else String("RBFSampler")):
            raise _not_held(saved, tag)
        return archive_load_kernel_approx(members, index, nystroem)
    if tag.startswith("mojolearn-randomforest-1") or tag.startswith("mojolearn-extratrees-1"):
        var extra = tag.startswith("mojolearn-extratrees-1")
        var served = (saved == "ExtraTreesClassifier" or saved == "ExtraTreesRegressor") if extra else (
            saved == "RandomForestClassifier" or saved == "RandomForestRegressor" or saved == "DecisionTreeClassifier"
            or saved == "DecisionTreeRegressor")
        var groves = tag.endswith("-parallel-groves-1")
        var known = tag == "mojolearn-randomforest-1" or tag == "mojolearn-extratrees-1" or groves
        if not served or not known:
            raise _not_held(saved, tag)
        return archive_load_forest(members, tag)
    if tag == "mojolearn-iforest-2" or tag == "mojolearn-iforest-1":
        if saved != "IsolationForest" and saved != "HostIsolationForest":
            raise _not_held(saved, tag)
        return archive_load_iforest(members, tag == "mojolearn-iforest-2")
    if tag == "mojolearn-dbscan-1":
        if saved != "DBSCAN":
            raise _not_held(saved, tag)
        return archive_load_dbscan(members, index)
    if tag == "mojolearn-kde-1":
        if saved != "KernelDensity" and saved != "HostKernelDensity":
            raise _not_held(saved, tag)
        return archive_load_kde(members)
    if tag == "mojolearn-gmm-1":
        if saved != "GaussianMixture":
            raise _not_held(saved, tag)
        return archive_load_gmm(members)
    if tag == "mojolearn-agglomerative-1":
        if saved != "AgglomerativeClustering":
            raise _not_held(saved, tag)
        return archive_load_agglomerative(members, index)
    if tag == "mojolearn-spectral-1":
        if saved != "SpectralClustering":
            raise _not_held(saved, tag)
        return archive_load_spectral(members, index)
    if tag == "mojolearn-knn-1":
        if saved == "NearestNeighbors":
            return archive_load_knn(members, 0)
        if saved == "KNeighborsClassifier":
            return archive_load_knn(members, 1)
        if saved == "KNeighborsRegressor":
            return archive_load_knn(members, 2)
        raise _not_held(saved, tag)
    if tag == "mojolearn-radius-1":  # lane lack-b2
        if saved != "RadiusNeighbors":
            raise _not_held(saved, tag)
        return archive_load_radius(members)
    if tag == "mojolearn-ivf-flat-1":  # lane lack-b2
        if saved != "IVFIndex":
            raise _not_held(saved, tag)
        return archive_load_ivf(members)
    if (tag == "mojolearn-ivf-pq-1" or tag == "mojolearn-cagra-2" or tag == "mojolearn-ivf-sq-1"
            or tag == "mojolearn-ivf-rabitq-1"):  # lane lack-b2
        if archive_ann_table(saved).tag != tag:
            raise _not_held(saved, tag)
        return archive_load_ann(members, saved)
    if tag == "mojolearn-svc-1":
        if saved != "SVC":
            raise _not_held(saved, tag)
        return archive_load_svm(members, index, True)
    if tag == "mojolearn-svr-1":
        if saved != "SVR":
            raise _not_held(saved, tag)
        return archive_load_svm(members, index, False)
    if tag == "mojolearn-umap-1":
        if saved != "UMAP":
            raise _not_held(saved, tag)
        return archive_load_umap(members, index)
    if tag == "mojolearn-gbdt-1":
        if not archive_gbdt_class(saved):
            raise _not_held(saved, tag)
        return archive_load_gbdt(members, index, saved)
    if tag == "mojolearn-arima-1" or tag == "mojolearn-arima-2":
        if saved != "ARIMA":
            raise _not_held(saved, tag)
        return archive_load_arima(members, tag == "mojolearn-arima-2", saved)
    if tag == "mojolearn-gp-1":
        if saved != "GaussianProcessRegressor":
            raise _not_held(saved, tag)
        return archive_load_gpr(members, saved)
    if tag == "mojolearn.gpc.v1":
        if saved != "GaussianProcessClassifier":
            raise _not_held(saved, tag)
        return archive_load_gpc(members, saved)
    if tag == "mojolearn-holtwinters-1":
        if saved != "ExponentialSmoothing":
            raise _not_held(saved, tag)
        return archive_load_holtwinters(members, saved)  # lane lack-a3
    if tag == "mojolearn-hdbscan-2":
        if saved != "HDBSCAN":
            raise _not_held(saved, tag)
        return archive_load_hdbscan(members, saved)  # lane lack-a3
    if tag == "mojolearn-embedding-1":
        # lane nn-graph2: the reader checks the saving class (an Embedding subclass's file names its class)
        return archive_load_embedding(members)
    if tag == ARCHIVE_MODULE_FORMAT:
        # lane verify-in-core r3: the IMPORT form (a deliver file is loaded by `_made_of`, never reaches here)
        return archive_load_module(members, saved)
    raise Error(archive_pending(tag))


def _made_of(members: List[NativeArchiveDecoded], tag: String, saved: String, device: Int) raises -> MemberNamed:
    """The loaded state of a ZIP model file: a `mojolearn-module-1` file of the deliver form made and given its arrays
    by its load_state_dict (lane verify-in-core r3: its member has no IMPORT), every other file through its format's
    load body and the one tail. One compare for every other file."""
    if tag == ARCHIVE_MODULE_FORMAT and archive_module_delivers(members):
        return archive_load_module_deliver(members, saved, device)
    return archive_load_state(_load_of(members, tag, saved), device)


def archive_model_load(bytes: Int, length: Int, device: Int) raises -> MemberNamed:
    """A fitted state from the model file `bytes[0 .. length)` (borrowed for the call; nothing of it is kept: every
    block is copied in by its member's IMPORT), made on `device` (MOJOLEARN_DEVICE_*, as mojolearn_member_new takes
    it). The format's reader refuses a file in its words and order (a path's place in them taken by "mojolearn: the
    model bytes"). The caller (the C entry) mints the state's handle from the result, as a construction by name does."""
    if seam_byte_lm_model_format_is(bytes, length):
        # lane LM2 (W5; applied by lane wire-core): a byte-LM JSON checkpoint makes a SmallByteLanguageModelTrainer on
        # this library's column (its route resolved once), its record the class's by name with no values
        # (core/member_host_door.mojo `member_host_adopt`). One test of the first bytes for every other file
        var index = schema_find(String("SmallByteLanguageModelTrainer"))
        if index < 0:
            raise Error("RuntimeError: mojolearn core: SmallByteLanguageModelTrainer is not in this library's schema")
        var plan = member_route(MEMBER_FAMILY_LM_BYTE, 0, device, MEMBER_ROUTE_MODE_DEFAULT, -1)
        var trainer = seam_byte_lm_trainer_from_checkpoint_bytes(bytes, length, -1, plan.route)
        return member_host_adopt(index, plan^, trainer)
    if _is_mlckpt(bytes, length):
        # a Sequential checkpoint or export: a Sequential made by name, its whole file imported as one block (read by
        # the core's one MLCKPT01 reader in the member: autograd/model_checkpoint.mojo `model_checkpoint_read_bytes`)
        var load = ArchiveLoad(String("Sequential"))
        load.block(ArchiveBlock(SEQ_BLOCK_CHECKPOINT, bytes, 1, length, MEMBER_U8))
        return archive_load_state(load^, device)
    var members = archive_members_of(bytes, length)
    var tag = archive_saved_text(members, String("format"))
    if tag == SCVI_FILE_FORMAT:
        # lane nn-scvi W6: the member's reader (the door's checks) over the same bytes; one compare for every other file
        _ = members
        # the SCVI member entry is late-bound (core/member_late_entry.mojo; lane wire-core2): published before the
        # load's construction, as every construction path publishes it
        seam_scvi_publish_late()
        return archive_load_state(seam_scvi_archive_load(bytes, length, MEMBER_BLOCK_FAMILY), device)
    var saved = archive_saved_text(members, String("estimator"))
    var made = _made_of(members, tag, saved, device)
    # lane old-python-core r2 F1: the header literals' invalid escapes the reader collected (core/native_archive_read
    # .mojo, per member) raised as the old door's DeprecationWarnings (bindings/classical_archive_output_door.mojo
    # `archive_events_pack`: member by member, in order) on the loaded state's per-call notice channel, which the
    # adapter reads once after the load (mojolearn_estimator_notice). One length test per member of a file without one
    for m in range(len(members)):  # small-loop(the file's members, once per load)
        for w in range(len(members[m].warnings)):  # small-loop(a member's escapes: almost always none)
            made.record.add_call_notice(MEMBER_NOTICE_CATEGORY_DEPRECATION, member_npy_escape_text(
                members[m].warnings[w].kind, members[m].warnings[w].value))
    _ = members  # the import blocks borrow the decoded members' words: kept alive past the load
    return made^

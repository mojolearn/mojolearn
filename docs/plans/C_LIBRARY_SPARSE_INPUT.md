# THE C LIBRARY, PASS 3: SPARSE INPUT AND OUTPUT IN EVERY LANGUAGE (lane SPARSE0, 2026-12-06)

Andrew (2026-12-06): sparse matrices in every language adapter, R's `Matrix::dgCMatrix` first (gene counts, text
features, one-hot categories, Bioconductor count assays), and the scipy-free CSR the Python package accepts today.
This document is the design. It closes spec 9.6's open row "sparse X (spec 2.6) | M-MANI with R1 and W1 | no input
bit and no C form declared" (docs/plans/C_LIBRARY_PASS3_SPEC.md:2075) and gives the form spec 2.6 named in one line
("a CSR triple (indptr, indices, data) as X with MOJOLEARN_INPUT_SPARSE", :1334). Every fact below has its file:line
on lane/pass3 4af2c9c13b. "not traced" marks what reading did not establish. Nothing here was compiled or run.

Rules it is written under: AGENTS.md "Care" (:17-43; nothing new inside a loop, one conversion, paid only by callers
who pass sparse), "The core is Mojo only" (:212-232; input admission, dtype and layout conversion and every refusal
text are core's; an adapter translates and computes nothing), "Parameters are what people expect" (:140-162),
"Identity and bits" (:165-201).

---------------------------------------------------------------------------------------------------------------------

## 1. INVENTORY: WHAT THE PYTHON PACKAGE DOES WITH SPARSE INPUT TODAY

### 1.1 The three mechanisms

| mechanism | what it does | where |
|---|---|---|
| RECOGNISE | an exact SciPy container of seven formats (csr, csc, coo, bsr, dia, dok, lil; `_matrix` and `_array` classes), found from the loaded `scipy.sparse._<fmt>` modules without importing SciPy or calling a SciPy method | bindings/host_sparse_native_door.mojo:27-83 (`host_sparse_format`, the format list :55) |
| DENSIFY | the stored buffers (instance dictionary, no method or property of the container runs) expanded EXACTLY into a dense array of the data's own dtype, duplicates summed in stored order (Boolean data OR-ed), then the ordinary float32 cast; bound: rows x cols <= 2^31 - 1 ("X exceeds the native Int32 indexing bound") | door bindings/host_sparse_native_door.mojo:440-560 (bound :457-458); body core/host_sparse_impl.mojo:1-110 (`host_sparse_compressed` :49-75, `host_sparse_coo` :78-90, `host_sparse_dia` :93); the generic entry `admit_family_input(..., dense=True)` bindings/admitted_family_door.mojo:145-160 |
| REFUSE | scikit-learn's text, with the estimator's name: "TypeError: Sparse data was passed for X, but dense data is required. Use '.toarray()' to convert to a dense numpy array. (<Est> takes dense X only.)" | the common X admission bindings/admitted_input_unpack.mojo:579-591, called at :725 for every estimator admitting X through `admit_x`; the application-subclass check bindings/labels_admission_unpack.mojo:951-954; family copies of the same text: spectral_lifecycle_pyapi_unpack.mojo:17, host_iforest_fit_native_door.mojo:320, prep_transform_pyapi_pack.mojo:29, manifold_lifecycle_native_door.mojo:157, radius_public_lifecycle_pyapi_door.mojo:324, pls_boundary_unpack.mojo:148 |

The densify body is serial: `host_sparse_compressed` walks every stored entry in one loop (core/host_sparse_impl.mojo:61-75)
and writes the output, zero-initialised by the archive allocation (bindings/host_sparse_native_door.mojo:480). A
serial loop over independent rows is a defect under the hard rule "write code to run in parallel"; section 6 lane
SP1 makes it parallel by rows (each row's entries land in its own row of the output, so no two tasks write one word,
and duplicates within a row keep their stored order: bits unchanged).

Which classes say they take sparse: scikit-learn's `input_tags.sparse = True` is declared for the classes in
bindings/mojolearn/_sk_validate.py:57-68 (ClassicalMDS ComplementNB DictionaryLearning EllipticEnvelope FactorAnalysis
FastICA IncrementalPCA Isomap KernelDensity KernelPCA LatentDirichletAllocation LocallyLinearEmbedding MDS MinCovDet
MiniBatchDictionaryLearning MiniBatchSparsePCA MultinomialNB NMF OneClassSVM PCA PLSRegression SVC SVR SparsePCA
TruncatedSVD TotalCountNormalizer Log1pTransformer ClippedStandardScaler HighlyVariableGenes RegressOut Scrublet
ArcsinhTransformer), bindings/mojolearn/_digest_rows_neighbors.py:47-50 (AdditiveChi2Sampler KNNImputer
KNeighborsClassifier KNeighborsRegressor LocalOutlierFactor NearestCentroid NearestNeighbors PolynomialCountSketch
SkewedChi2Sampler) and bindings/mojolearn/_digest_rows_kernel.py:18 (KernelRidge Nystroem RBFSampler). The comment at
_sk_validate.py:52-56 says these "densify a scipy.sparse X exactly" and that scikit-learn's checks run them on CSR,
CSC, COO, DOK, LIL, DIA and BSR with 32- and 64-bit indices. Every other estimator refuses (the REFUSE row).

### 1.2 Truly sparse in core (a kernel reads the stored entries; never densified)

| estimator / function | layouts the door takes; dtypes; index widths | what the door does | the core entry that consumes it | columns and modes |
|---|---|---|---|---|
| TotalCountNormalizer, Log1pTransformer, ArcsinhTransformer, ClippedStandardScaler (fit any; transform only with zero_center=False, else refused, bindings/prep_scprep_native_door.mojo:417-420, :435), HighlyVariableGenes; RegressOut (sparse in, dense residuals out) | CSR only: an exact SciPy CSR, or any object with `indptr`, `indices`, `data`, `shape` (and `format == "csr"` when it names one); another layout with `indptr` is refused "a sparse X must be in CSR form; convert it with .tocsr() first" (bindings/prep_scprep_native_door.mojo:126-141, :175-178). indptr / indices int32 or int64 (narrowed once to int32, range-checked, bindings/prep_classify_common_door.mojo:278-323; an int32 C-contiguous buffer is borrowed :299-300); data any numeric dtype through `admit_x` (float32, :188) | structure checked once (core/csr_structure_check.mojo, called at prep_scprep_native_door.mojo:194-201); then the member under MEMBER_X_CSR with a four-word block [indptr, indices, data, nnz] (core/prep_member.mojo:4194-4198) | core/prep_member.mojo kinds 13 SC_POINTWISE, 14 SC_ROWTOTAL, 15 SC_SCALE, 16 SC_REGRESS, 17 SC_HVG (:484-532); units x_prep/sc_prep.mojo (dense MODE 0 / CSR MODE 1, :17-18) | host and every device column run the same unit ("CPU == GPU bit for bit by construction", x_prep/sc_prep.mojo:12-13); identical and fast (Metal, sm_80, sm_89, gfx942 not traced separately: one unit source) |
| Scrublet | CSR (the same door rule, prep_scprep_native_door.mojo:126) | read as CSR (bindings/prep_scrublet_run.mojo:102, :135, :151) | x_prep/scrublet.mojo `db_total_csr` :90, `db_row_csr` :191; device x_prep/scrublet_device.mojo :59, :110 | host and device; modes not traced |
| PCA (svd_solver auto / covariance_eigh / jacobi / randomized, whiten False, n_components None or int) and its transform | exact SciPy CSR only; a CSC or any other layout is DENSIFIED (bindings/pca_csr_fit_door.mojo:27-31); indptr / indices int32 read in place when contiguous native, else one parallel narrowing copy (core/decomp_csr_impl.mojo:29-59); values float32 in place, else one cast (bindings/decomp_csr_unpack.mojo:142-151); dimensions and nnz must fit int32 (:103-104, :117-120) | structure once (decomp_csr_unpack.mojo:152-155); a row storing a column twice or out of order is DENSIFIED (`csr_rows_ascending`, core/decomp_csr_impl.mojo:62-92; pca_csr_fit_door.mojo:28-29); then MEMBER_X_CSR with the TSVD_CSR_WORDS request block (core/tsvd_csr_api.mojo:21-32; core/member_abi.mojo:505-514) | core/decomposition_member.mojo `_fit_pca_csr` :644, `_query_pca_csr` :697, the rule `pca_csr_exact` / `pca_csr_plan` :593-624 (auto takes the covariance solver while d^2 <= 2^26 words, :152-155); kernels x_decomp/csr_pca.mojo (the dense randomized body with SPARSE True, :3-21) | host and device ("both columns", x_decomp/tsvd_native_decomp.mojo:43-44); identical and fast |
| TruncatedSVD (algorithm='randomized') and its transform | as PCA (bindings/tsvd_route_unpack.mojo:25-26); other algorithms densify (x_decomp/tsvd_run.mojo:69-71 `tsvd_csr_fit_route`: CSR and randomized and not the host class) | as PCA | core/decomposition_member.mojo `_fit_tsvd_csr` :831-847 (the caller keeps the route and the rows-ascending decisions, :835-837) | as PCA |
| MultinomialNB, ComplementNB (fit and scoring) | CSR (the door's `_csr_route_ready`, bindings/prep_classify_native_door.mojo:63-90) | sets NB_X_CSR and a six-word int64 record [indptr, indices, data, n, d, nnz] in `call.column_index` (core/naive_bayes_member.mojo:262, :1462-1492) | core/naive_bayes_member.mojo (:1010-1012 fit, :1343-1345 scoring); kernels x_prep/fastnb_csr.mojo | DEVICE COLUMNS ONLY: the host image exports no CSR entry and the host column refuses before the arms (core/naive_bayes_member.mojo:158-169, :229-231). identical: every device vendor (`IDN_NB_CSR`, x_prep/fastnb_csr.mojo:75); fast: Apple (`NB_TEXT_CSR` :49) and NVIDIA / AMD (CF_IDN_NB_CSR, :73-75). identical falls back to the dense program unless every value is a nonnegative integer below 2^24 and every row's columns ascend strictly (:50-65); CSR_DENSE (identical) builds the dense block on the device from the CSR (core/naive_bayes_member.mojo:209-212, :1502-1516) |
| SCVI (fit and the methods taking X) | CSR (scipy CSR or a duck CSR with `format == "csr"`); another layout refused, never densified (bindings/scvi_pyapi_door.mojo:17-21); int32 or int64 offsets and columns read as given (:129-134, `csr_structure_code_of` over the four width pairs) | structure once | autograd/scvi_model.mojo (a CSR entry carries its shape; "each minibatch is made dense on the device", bindings/mojolearn/_scvi.py:176-178) | not traced |
| rank_genes_groups (function) | CSR (duck CSR or scipy CSR; another format refused "must be in CSR form", bindings/prep_rank_logreg_door.mojo:146-160) | structure once (:173) | core/rank_logreg_rows.mojo `rank_csr_dense` :62: densified ONCE over the tested rows, split across host cores (door docstring :16) | host; device not traced |
| UMAP `fit(X, graph=...)` (a supplied fuzzy graph) | exact SciPy CSR or an `(indptr, indices, data)` tuple; int64 offsets, int32 columns, float32 values (`admit_typed`: borrowed or one conversion) (bindings/umap_graph_input_unpack.mojo:3-14) | square shape, first / last offsets, lengths checked; rows checked by the kernels | umap/supplied_graph.mojo, umap/supplied_graph_cells.mojo | not traced |
| graph functions and estimators: connected_components, Louvain, Leiden, PageRank, PAGA, PhenoGraph (graph input), shared_neighbors_graph (knn as sparse), spatial_autocorr and nhood_enrichment (connectivities) | a `(indptr, indices, n)` tuple (every edge weighs 1), an exact SciPy container of ANY format, or a duck CSR (`indptr`) / duck COO (`row`, `col`) object (bindings/neighbors_graph_native_door.mojo:231-254) | CSR read as stored; CSC / COO grouped by row with duplicates summed in core (`sparse_coo_to_csr_summed`, core/sparse_coo_csr_impl.mojo:205-213, via neighbors/neighbors_graph_run.mojo:118-123); BSR / DIA / DOK / LIL densified then compressed (:199-212) | neighbors/neighbors_graph_run.mojo, x_neighbors/* | not traced per function |
| SpectralClustering (affinity='precomputed'), DiffusionMap | SpectralClustering: an exact SciPy container read as COO triples, native nonzero scan (bindings/mojolearn/_spectral_impl.py:81-93); DiffusionMap: dense, duck CSR or SciPy sparse (:869-873); SpectralEmbedding REFUSES sparse (:685) | bindings/cfb_spectral_door.mojo, bindings/cfb_spectral_admit_unpack.mojo:120-221 (structure :495 of the door) | spectral/* | not traced |
| AgglomerativeClustering `connectivity` | sparse matrix (bindings/mojolearn/_hierarchy_impl.py:147), read natively (bindings/hierarchy_connectivity_pyapi_door.mojo:4) | | hierarchy/* | not traced |

### 1.3 Densified in the door (an exact dense copy, then the dense path)

| estimators | the densifying site |
|---|---|
| SVC, SVR (and OneClassSVM by the tag list) | bindings/host_svc_native_door.mojo:93, bindings/host_svr_native_door.mojo:104 (`as_f32_dense_c`, bindings/mojolearn/_svm_impl.py:267, :851) |
| PCA, TruncatedSVD outside their CSR rule; IncrementalPCA, KernelPCA, NMF, FactorAnalysis, FastICA, the dictionary learners, SparsePCA, LatentDirichletAllocation | bindings/decomp_inputs_unpack.mojo:19-43 `decomp_admit`; bindings/member_xdecomp_boundary_door.mojo:2642, :3265, :4277; bindings/kpca_native_door.mojo:381; bindings/ipca_native_door.mojo:85; bindings/decomp_kit_native_door.mojo:247 |
| KernelDensity | bindings/kde_public_native_unpack.mojo:118-127, bindings/host_kde_fit_native_door.mojo:310 |
| NearestNeighbors, KNeighborsClassifier / Regressor, LocalOutlierFactor, LabelPropagation / LabelSpreading, PolynomialCountSketch, SVGP inducing points, knn_graph / neighbors_graph (X) | bindings/neighbors_local_native_door.mojo:177, bindings/neighbors_semi_native_door.mojo:99, bindings/host_knn_predict_native_pack.mojo:59, bindings/xneighbors_public_door.mojo:2371-2439, :3105, bindings/neighbors_ann_native_door.mojo:1052, :1161 |
| PLSRegression | bindings/pls_boundary_unpack.mojo:149 |
| the manifold learners of the tag list (Isomap, LLE, MDS, ClassicalMDS) | bindings/manifold_lifecycle_native_door.mojo:150 |
| KernelRidge, Nystroem, RBFSampler, AdditiveChi2Sampler, SkewedChi2Sampler | bindings/host_kernel_inference_native_unpack.mojo:69, bindings/host_projection_native_door.mojo:64 |
| spatial_autocorr's X | bindings/neighbors_spatial_native_door.mojo:263-267 |
| EllipticEnvelope, MinCovDet, KNNImputer, NearestCentroid | in the tag list; the densifying line of each door: not traced |

### 1.4 Refused

Every estimator not in 1.2 or 1.3 refuses sparse X with the REFUSE text: among them KMeans, every linear model
(LinearRegression, Ridge, LogisticRegression, ElasticNet / Lasso: "Sparse input raises", bindings/mojolearn/_solver_impl.py:114,
:291), the forests and boosters, HDBSCAN (bindings/mojolearn/_hierarchy_impl.py:300), SpectralEmbedding, MaxAbsScaler,
IsolationForest, RadiusNeighbors. No linear model, no k-means and no tree has a sparse kernel today.

### 1.5 Sparse OUTPUT today

| output | form | where |
|---|---|---|
| the count-data transforms of a CSR X (TotalCountNormalizer, Log1p, Arcsinh, ClippedStandardScaler uncentred) | CSR with the INPUT'S structure, new values (x_prep/sc_prep.mojo:275, :299, :365) | bindings/prep_scprep_native_door.mojo:16-19 |
| HighlyVariableGenes.transform of a CSR X | CSR with a new structure (the kept columns); "runs in the caller's arena only (its result's size is the run's)", indptr word answered in `call.value` | core/prep_member.mojo:520-521 |
| radius_neighbors_graph (NearestNeighbors, RadiusNeighbors), fingerprint_radius_neighbors_graph, shared_neighbors_graph, spatial_neighbors, PhenoGraph.graph_, PAGA.connectivities_ / connectivities_tree_ | a record with `indptr`, `indices` (int32), `data` (float32), `shape`, `format == "csr"` (bindings/mojolearn/neighbors.py:476-480, :1294-1296; _neighbors_snn.py:49-52; _neighbors_spatial.py:103-108; _neighbors_phenograph.py:112-114; _neighbors_paga.py:36-41) | |
| knn_graph / neighbors_graph, UMAP.graph_ | `(indptr, indices, data)` tuples: indptr INT64, indices int32, data float32 (bindings/mojolearn/_ann_knn_graph.py:150-156; _umap_impl.py:166, :359) | |
| OneHotEncoder | `sparse_output` (default True) accepted and IGNORED: "the output is always dense" (bindings/mojolearn/_prep_encode.py:185-186; core/schema/prep.json:828 "type": "ignored") | |
| LabelBinarizer, MultiLabelBinarizer, SplineTransformer, RandomTreesEmbedding | `sparse_output=True` refused, NotImplementedError (_prep_encode.py:872-873, :963-964, :672-673; prep.json:619-620, :1300-1301; bindings/mojolearn/_trees_embedding.py:20-29) | |
| contingency_matrix | `sparse=True` raises NotImplementedError (bindings/mojolearn/_metrics_cluster.py:17-21) | |
| kneighbors_graph | not offered (no such method in bindings/mojolearn/neighbors.py) | |
| SparseRandomProjection | `dense_output` accepted and never read; output always dense (docs/plans/SCHEMA_READER_SPEC.md:1222 P2) | |

### 1.6 What the C library does today

Dense only. x is a dense matrix of MOJOLEARN_DTYPE_F32 / F64 / I32 / I64, optionally MOJOLEARN_LAYOUT_COLUMN_MAJOR (256),
cast once by the core (capi/mojolearn_core.h:51-56, :190-199; core/member_host_door.mojo:158-161, :192-229). No
input bit, no layout word, no descriptor names sparse (capi/mojolearn_core.h:333-347). UMAP's `metric='precomputed'`
and `graph=` are refused in C words (core/schema/manifold.json:76, :136); `graph_` is c_pending (:150). Yet the
core already holds every sparse body the Python doors use (1.2): only the C decoding and the per-estimator rule
are missing. The C route of PCA has no `second` entry (core/member_route_rows_fam2e.mojo:221-228), so a PCA CSR call
through C would be refused by `_csr_route` ("reads a CSR X only on a route with the CSR entry",
core/decomposition_member.mojo:637-639); TruncatedSVD's C route already carries it (:229-246).

---------------------------------------------------------------------------------------------------------------------

## 2. THE C FORM

### 2.1 One descriptor, passed where the dense pointer goes

A sparse matrix is one borrowed descriptor. Every field is 8 bytes, so it is also 12 int64 words for a language
whose FFI prefers words (R's `.Call` glue, Go's cgo, Julia's `ccall`, Rust's `#[repr(C)]` all take it as is):

```c
/* ABI 9 (W1): a sparse matrix, borrowed for the call. The LOGICAL matrix is rows x cols, samples x features. */
typedef struct mojolearn_sparse {
    int64_t layout;          /* MOJOLEARN_SPARSE_CSR 1, _CSC 2, _COO 3 */
    int64_t rows, cols;      /* the logical shape */
    int64_t nnz;             /* stored entries (CSR / CSC: must equal the last pointer word; COO: the triplet count) */
    const void *data;        /* nnz values of data_dtype; NULL: every stored value is 1 (a pattern matrix, an
                                unweighted graph: R's ngCMatrix, Python's (indptr, indices, n) tuple) */
    int64_t data_dtype;      /* MOJOLEARN_DTYPE_F32 / _F64 / _I32 / _I64 */
    const void *indices;     /* nnz minor indices: CSR column, CSC row, COO column */
    int64_t index_dtype;     /* MOJOLEARN_DTYPE_I32 / _I64 (unsigned 64-bit indices are passed as I64) */
    const void *pointers;    /* CSR: rows + 1 offsets; CSC: cols + 1 offsets; COO: the nnz row indices */
    int64_t pointer_dtype;   /* MOJOLEARN_DTYPE_I32 / _I64 */
    int64_t flags;           /* MOJOLEARN_SPARSE_ONE_BASED 1 (Julia, Fortran: indices and pointers count from 1);
                                MOJOLEARN_SPARSE_CANONICAL 2 (the caller promises strictly ascending minor indices
                                within each major line, no duplicates: R's dgCMatrix / dgRMatrix validity, SciPy's
                                has_canonical_format; the core then skips its ascending scan, never its bounds check) */
    int64_t reserved;        /* 0 */
} mojolearn_sparse;
#define MOJOLEARN_LAYOUT_SPARSE 1024   /* or-ed into x_dtype / an array dtype word: the pointer is a mojolearn_sparse */
#define MOJOLEARN_SPARSE_CSR 1
#define MOJOLEARN_SPARSE_CSC 2
#define MOJOLEARN_SPARSE_COO 3
#define MOJOLEARN_SPARSE_ONE_BASED 1
#define MOJOLEARN_SPARSE_CANONICAL 2
#define MOJOLEARN_INPUT_SPARSE 2048    /* a method's inputs mask: its X may be sparse (section 2.4 says how) */
#define MOJOLEARN_SPARSE_WORDS 12
```

Where it goes (no new entry point; ABI 9 is one bump, NN0 6.2 and spec 2.6):
- `mojolearn_member_fit` / `mojolearn_member_call` (ABI 8 signatures, capi/mojolearn_core.h:431-462) and
  `mojolearn_member_call_named` (NN0 6.3, C_LIBRARY_NN_SURFACE.md:419-431): `x` = the descriptor's address,
  `x_dtype` = MOJOLEARN_LAYOUT_SPARSE, `rows` / `cols` = the descriptor's (both given so the existing shape checks
  read them; a mismatch is refused in words).
- the ABI 9 array block (NN0 D2, C_LIBRARY_NN_SURFACE.md:379-397) and `mojolearn_function_call`
  (p3-reconcile-RESULT.md:51-57): `arrays[i]` = the descriptor, `ranks[i]` = 2, `shapes[i]` = {rows, cols},
  `array_dtypes[i]` = MOJOLEARN_LAYOUT_SPARSE. A graph parameter (Leiden's adjacency, UMAP's `graph=`, a
  connectivity) uses this form.
- MOJOLEARN_LAYOUT_SPARSE takes the free bit 1024 of the dtype word (256 is COLUMN_MAJOR, capi/mojolearn_core.h:199;
  512 is ARRAY_INOUT, C_LIBRARY_NN_SURFACE.md:393). MOJOLEARN_INPUT_SPARSE takes the free input bit 2048 (the bits
  end at SCALARS 1024, capi/mojolearn_core.h:347; tools/ops/gen_member_schema.py:132-133). The core's mirrors:
  core/member_host_door.mojo `MEMBER_LAYOUT_SPARSE = 1024` beside :161, core/member_schema_types.mojo
  `SCHEMA_INPUT_SPARSE = 2048` beside :202; tools/ops/check_capi_header.py checks both pairs as it checks the others.

Why a descriptor and not three more argument groups: the member and function signatures stay as they are (no
cost to a dense caller: one bit test of x_dtype, once per call, before any loop), the same form serves X, a keyword
array and a function array, and the core reads it once per call.

### 2.2 What the core does with it: ONE admission, in core, once per call

New core file core/sparse_admit.mojo (lane SP1), called by core/member_host_door.mojo where `member_host_cast` is
called today (once per public call), and by the function call body for a sparse array:

1. READ the descriptor (12 words). Refuse in words: an unknown layout; rows or cols < 1 ("X is empty", the Python
   text, bindings/host_sparse_native_door.mojo:455-456); a dtype outside the lists; data / indices NULL with nnz > 0
   (data NULL is the pattern form); rows / cols differing from the call's.
2. STRUCTURE, once, split across host cores: `csr_structure_code_of[IP, IX]` (core/csr_structure_check.mojo:51-112,
   already generic over int32 / int64 offsets and columns) on the major-line pointers (CSR rows, CSC columns; COO:
   every row and column in range, one parallel pass). Refusal texts `csr_structure_words` (:115-124), word for word
   what the Python doors raise today. Never skipped: a C caller's buffers are not trusted.
3. THE ESTIMATOR'S RULE (section 2.4, from its schema, resolved at construction, read once per call) picks one of:
   - KERNEL: hand the member its form. The member forms today are int32 offsets, int32 columns, float32 values, CSR
     (MEMBER_X_CSR's block, core/member_abi.mojo:505-514; NB's six words, core/naive_bayes_member.mojo:1462-1492;
     the prep block, core/prep_member.mojo:4194-4198). The core builds the block in memory it owns (the PCA / TSVD
     members WRITE words 4..7 of the block, core/decomposition_member.mojo:627-634, so the caller's descriptor is
     never handed in).
       * BORROWED, no copy: CSR, int32 pointers, int32 indices, float32 data, zero-based. The block points at the
         caller's three buffers.
       * ONE PASS otherwise, in core, parallel, producing exactly the member form: an int64 or one-based index
         buffer narrowed / shifted (`csr_index_words`, core/decomp_csr_impl.mojo:29-59, gains the base shift); a
         float64 or integer data buffer cast (`scaler_cast`, as bindings/decomp_csr_unpack.mojo:149-151); a CSC
         transposed into CSR by a stable counting sort over the minor index that writes the narrowed indices and
         the cast values in the same pass (new `sparse_csc_to_csr` beside `sparse_coo_to_csr`,
         core/sparse_coo_csr_impl.mojo:26-33: the same two-pass histogram body; a stable sort of a canonical CSC
         gives a canonical CSR, so no sort inside a row is needed); a COO grouped by row with duplicates summed
         (`sparse_coo_to_csr_summed`, :205-213, the graph doors' rule today). Several conversions of one input
         (a float64 CSC with int64 indices) are still ONE pass: the scatter reads the source words and writes the
         member's words. The conversion is the only copy; its bytes are the CSR's, never rows x cols.
       * int64 pointers whose last word exceeds 2^31 - 1, or dimensions above 2^31 - 1: refused in words naming the
         bound ("<Est>: the sparse route indexes at most 2^31 - 1 stored entries (int32 offsets)", the PCA door's
         text, bindings/decomp_csr_unpack.mojo:119-120) until the kernels take int64 offsets (Q-S3).
   - DENSIFY: the exact dense float32 row-major array (the Python densify: duplicates summed in stored order),
     under the same bound as Python (rows x cols <= 2^31 - 1, "X exceeds the native Int32 indexing bound",
     bindings/host_sparse_native_door.mojo:457-458), then the dense path at its cost. Made parallel by rows (lane
     SP1): a CSR row is one task; a CSC / COO input is first grouped by row (the same one pass), then filled row by
     row. Bits equal the serial densify's (each output word receives its row's entries in stored order).
   - REFUSE: the estimator's text (2.5).
4. CANONICAL ORDER, only where a kernel needs it (2.3): one parallel scan (`csr_rows_ascending`,
   core/decomp_csr_impl.mojo:62-92), skipped when the descriptor carries MOJOLEARN_SPARSE_CANONICAL or the core's own
   conversion produced the CSR from a canonical source.

Cost (Care): a dense call pays one bit test of x_dtype per call (`member_host_cast` already reads that word,
core/member_host_door.mojo:201). A sparse call pays the structure scan (once, parallel; the Python doors pay the
same) plus at most one conversion pass. Nothing is added inside any kernel loop. The resolved rule is a word of the
schema record, read once per call.

### 2.3 Sorted and duplicate entries: what each kernel requires, and who checks

| kernel | requires | checked by (today) | C: the core's rule |
|---|---|---|---|
| every CSR kernel | offsets start at 0, end at nnz, never decrease; every column in [0, d) | core/csr_structure_check.mojo, called once by the door | step 2, always |
| PCA / TruncatedSVD CSR (x_decomp/csr_pca.mojo) | strictly ascending columns per row (the centring is exact only when a row stores a column once) | the door, `csr_rows_ascending`; a non-canonical CSR is DENSIFIED (bindings/pca_csr_fit_door.mojo:28-29; core/decomposition_member.mojo:836-837) | the same: densify a non-canonical input, so a C fit and a Python fit of the same input give the same bits (pass3-common.md:34-36). A CSC converted by the core from a canonical CSC is canonical |
| MultinomialNB / ComplementNB identical CSR | strictly ascending columns and nonnegative integer values below 2^24, else the dense program | the kernel itself raises the fallback flag (x_prep/fastnb_csr.mojo:50-65, `CSR_FLAG_FALLBACK` :78) | nothing extra: the member's own fallback |
| the count-data prep units | structure only; stored order is the fold order of a row sum (x_prep/sc_prep.mojo:192-211: "columns ascending (dense) or in stored order (CSR)") | the door's structure check | structure only; duplicates and unsorted rows are taken as stored, as Python takes them |
| graph functions | any order; duplicates summed when grouped from CSC / COO | core/sparse_coo_csr_impl.mojo:205-213 | the same |

### 2.4 THE SCHEMA KEY (grammar C60) and the manifest

Grammar C1..C51 are SCHEMA_READER_SPEC.md / spec 3.3's, C52..C59 NN0's (C_LIBRARY_NN_SURFACE.md:469-480). C60:

```json
{"name": "fit", "op": "FIT", "inputs": ["X:F32[n,d]"], "output": "self",
 "sparse": {"rule": "kernel" | "kernel_or_densify" | "densify",
            "when": "<file>.mojo <function>",   /* kernel_or_densify only: the typed core hook deciding per call */
            "sorted": true,                      /* the kernel needs canonical rows (else: densify) */
            "output": "same" | "result" | "dense"}}
```

- No `sparse` key: the method refuses sparse X with the text of 2.5 (the default for every method; the existing
  schemas need no edit to keep today's behaviour).
- `"rule": "kernel"`: the member reads MEMBER_X_CSR (the count-data kinds, Scrublet). `"kernel_or_densify"`: the
  hook (a typed core function over the record's words and the shape, called once per call) answers kernel or
  densify: PCA (`pca_csr_eligible`'s rule, bindings/pca_csr_fit_door.mojo:53-62, moved into core/decomposition_member.mojo
  beside `pca_csr_plan`: whiten False, the solver set, n_components None or int; then `pca_csr_plan`'s answer 0 =
  densify), TruncatedSVD (`tsvd_csr_fit_route`, x_decomp/tsvd_run.mojo:69-71), MultinomialNB / ComplementNB (the
  route's NB_ROUTE_CSR bit: device columns kernel, host column densify, core/naive_bayes_member.mojo:247-252).
  `"densify"`: the estimators of 1.3.
- `"output"`: `"same"`: a transform whose result has the input's structure writes nnz values (2.6); `"result"`: a
  new sparse matrix in a RESULT handle (2.6); `"dense"` (default): a dense dst, as today (RegressOut's residuals,
  every transform of a densified X).
- The reader (R1's files: core/member_schema_types.mojo `SchemaMethod` gains `sparse_rule: Int` (0 refuse, 1 kernel,
  2 kernel_or_densify, 3 densify), `sparse_hook: Int` (a C16-style hook number), `sparse_sorted: Bool`,
  `sparse_output: Int`; core/member_schema.mojo reads C60; the generator (R2's files) emits the fields, refuses an
  unknown rule or a hook name that does not resolve, and sets MOJOLEARN_INPUT_SPARSE in the method's inputs mask
  when the key is present.
- The MANIFEST (capi/mojolearn_api.json, generated): each method gains `"sparse": {"rule": "...", "output": "..."}`
  so every generator and adapter knows which wrappers pass a sparse object through and what comes back.
  `mojolearn_estimator_method`'s `*inputs` carries INPUT_SPARSE for the same purpose at run time.
- A function's array (core/function_call.mojo `FunctionArraySpec`, :134-150) gains the same `sparse` key on the
  array (`{"name": "adjacency", ..., "sparse": {"rule": "kernel"}}`); `FunctionView` (:380-392) gains the admitted
  CSR's three addresses and nnz when the array was given sparse.

### 2.5 The refusal text

A method without C60, given sparse X, is refused by the core with scikit-learn's sentence, kept word for word so the
Python adapter loses nothing when it moves onto C (bindings/admitted_input_unpack.mojo:591): "TypeError: Sparse data
was passed for X, but dense data is required. Use '.toarray()' to convert to a dense numpy array. (<Est> takes dense
X only.)". The text is generated from one core constant with `{estimator}` filled (core/member_schema_text.mojo
style); an estimator may override it with `"sparse_text"` (C60) where Python's own words differ (the count-data
kinds' CSC refusal, bindings/prep_scprep_native_door.mojo:139, becomes moot: the core converts CSC). A method whose
rule is `densify` and whose input exceeds the bound is refused in the Python bound's words.

### 2.6 Sparse OUTPUT

- `"same"` (TotalCountNormalizer, Log1p, Arcsinh, ClippedStandardScaler uncentred transforms of a sparse X): the
  dst is a `mojolearn_sparse` (dst_dtype MOJOLEARN_LAYOUT_SPARSE) whose `data` is the caller's buffer of nnz values
  (F32 or F64) and whose `pointers` / `indices` are either the caller's buffers for a copy of the structure or NULL
  (the caller keeps its input's structure, which is the result's: x_prep/sc_prep.mojo:275). With NULL the core
  writes nnz values and nothing else. R: the result dgCMatrix shares @i and @p with the input (R copies on modify;
  the adapter builds a new S4 object around the same slots and the new @x). Python (later, on C): a CSR built on the
  input's indptr / indices. Whether the prep member can write the values without its arena's structure copy
  (core/prep_member.mojo:4199-4207 sizes the host words as n + 1 + nnz + nnz under CSR): not traced; lane SP-PREP
  states it and keeps the copy if the member needs it.
- `"result"` (HighlyVariableGenes.transform of a sparse X, radius_neighbors_graph, shared_neighbors_graph,
  knn_graph, PAGA, UMAP `graph_`): a RESULT handle (spec 2.6 :1332, core/result_store.mojo ResultArray :72-84) holding
  three fields `<name>.indptr` (I64, rows + 1), `<name>.indices` (I32), `<name>.data` (F32), and the logical shape
  in `<name>.shape` (I64 [2]). One new reader, `mojolearn_result_sparse(result, name, mojolearn_sparse *out)`, fills
  a descriptor pointing at the core-owned arrays (borrowed until `mojolearn_result_free`): a language that can wrap
  foreign memory reads it with no copy; R copies each array once into its own vectors (`mojolearn_result_get`, the
  one copy R needs). A fitted attribute in CSR (UMAP `graph_`, PhenoGraph `graph_`, PAGA `connectivities_`) is a
  D12 list attribute of three items (spec 9.1 D12) plus the same shape rule.
- `sparse_output=True` of OneHotEncoder, LabelBinarizer, MultiLabelBinarizer, SplineTransformer,
  RandomTreesEmbedding and contingency_matrix(sparse=True): no kernel writes a sparse result today (1.5); in C they
  keep Python's behaviour exactly (OneHotEncoder ignores it, the others refuse in Python's words). A sparse result
  for them is new capability: Q-S4.

---------------------------------------------------------------------------------------------------------------------

## 3. ADAPTER MAPPING

### 3.1 R (Matrix package)

The slot facts below are the Matrix package's documented class definitions (not in this repository; not traced by
file:line): `dgCMatrix` = CSC, `@i` 0-based row indices (R integer: int32), `@p` 0-based column pointers (int32,
ncol + 1), `@x` double, `@Dim` integer; validity requires strictly increasing row indices within each column.
`dgRMatrix` = CSR (`@j` columns, `@p` row pointers, `@x`). `dgTMatrix` = triplets (`@i`, `@j`, `@x`), duplicates
allowed and summed. `ngCMatrix` / `lgCMatrix`: no `@x` / logical `@x`.

| R object | descriptor | copies |
|---|---|---|
| dgCMatrix, samples x features (rows are samples) | CSC: pointers = @p, indices = @i, data = @x (F64), I32 / I32, CANONICAL | slots borrowed; the core's ONE pass transposes to CSR and casts the doubles to float32 (a kernel rule) or densifies (a densify rule). R makes no copy |
| dgCMatrix, genes x cells (Bioconductor `counts(sce)`) | CSR of the cells x genes matrix: layout CSR, rows = ncol (cells), cols = nrow (genes), pointers = @p, indices = @i, data = @x, CANONICAL | THE TRANSPOSE IS FREE: a CSC of the G x C matrix M stores, per column j (a cell), the rows i (genes) and values of that column; that is exactly, per row j of X = M^T, the columns and values of that row, i.e. X's CSR with indptr = @p (C + 1 words), indices = @i, data = @x. No word moves. The only conversion left is the double -> float32 cast of @x (nnz words) |
| dgRMatrix | CSR: @p, @j, @x | borrowed, plus the cast of @x |
| dgTMatrix | COO: pointers = @i (rows), indices = @j, data = @x | one pass (group by row, duplicates summed) |
| ngCMatrix / lgCMatrix | as dgCMatrix with data NULL (pattern) / `@x` logical passed as I32 | the pattern form reads every value as 1 |
| DelayedArray / HDF5 assays | not a Matrix class: realised by the R adapter block by block is a language-level read; not designed here (not traced whether the R-SCE helpers' `as.matrix` path should stay for them) | |

R limits: R integer vectors are int32, so @i / @p cap nnz and each dimension at 2^31 - 1; the C form's I32
pointers are exactly R's. The double data are cast once per call (nnz words); for an assay reused across calls (a
fit then a transform) that cast happens per call, as the dense path's cast does today (Q-S7 asks whether to keep a
float32 copy in the fitted state).

### 3.2 Python (the Python pass, 7.4: the generated ctypes glue)

scipy.sparse csr / csc / coo `_matrix` and `_array`: their stored `indptr` / `indices` / `data` (or `coords`) map
one to one (int32 or int64 indices, any numeric data; `has_canonical_format` -> CANONICAL). bsr / dia / dok / lil:
the Python adapter cannot hand them as CSR / CSC / COO without computing; today they are densified natively
(bindings/host_sparse_native_door.mojo:440-560). On C: their stored arrays have no C form; the adapter refuses them
naming `.tocsr()`, or the core gains BSR / DIA words (Q-S6). The duck CSR objects (`indptr`, `indices`, `data`,
`shape`), the `(indptr, indices, n)` tuple (data NULL) and the `(indptr, indices, data)` tuple map directly; a duck
COO (`row`, `col`, `data`) maps to COO.

### 3.3 Other languages, one line each

- Rust: `sprs::CsMatI<f32|f64, i32|i64|usize>` (CSR or CSC by `storage()`) and `nalgebra_sparse::CsrMatrix` /
  `CscMatrix` borrow their indptr / indices / data slices; `usize` passes as I64.
- Go: gonum has no CSR; `github.com/james-bowman/sparse` `CSR` / `CSC` (`RawMatrix()`: Indptr, Ind, Data as int and
  float64) pass as I64 / F64.
- C++: `Eigen::SparseMatrix<T, RowMajor|ColMajor, int|int64_t>` in compressed mode passes `outerIndexPtr()`,
  `innerIndexPtr()`, `valuePtr()` as CSR / CSC; an uncompressed one is refused by the adapter naming
  `makeCompressed()` (a language object state the core cannot see).
- Julia: `SparseMatrixCSC{Tv,Ti}` passes `colptr`, `rowval`, `nzval` as CSC with MOJOLEARN_SPARSE_ONE_BASED (the core
  shifts the base in its one pass; the adapter subtracts nothing).

---------------------------------------------------------------------------------------------------------------------

## 4. IDENTITY

The contract is the same bits on Apple, NVIDIA and AMD (and the host column) for the same call within one version
(AGENTS.md:167-178). A sparse call and a dense call of the same numbers are different calls (a different input form,
often a different algorithm); nothing requires them to agree bit for bit. What IS required: the same sparse call on
every column, and (during pass 3) a C call and a Python call of the same input on the same column (pass3-common.md:34-36).

| estimator | sparse vs dense of the same data today | sparse across columns |
|---|---|---|
| densified estimators (1.3) | the same bits: the dense copy is exact (core/host_sparse_impl.mojo:2-4) | as dense |
| PCA / TruncatedSVD CSR | NOT the same bits: a different fold order; agreement to a tolerance (x_decomp/csr_pca.mojo:28-31; checks/native_tests/csr_pca_check.mojo:5, :14 "1e-5 rel", :86-87) | the same words on every vendor and the host ("The host column runs the same cells", csr_pca.mojo:27-28) |
| MultinomialNB / ComplementNB identical CSR | the same words as the dense program when every count is an integer below 2^24 (integer counts, one rounding; scoring is matmul_unit's chain without zero terms, x_prep/fastnb_csr.mojo:50-68); from 2^24 the device words are the correctly rounded count and the host column (which densifies) may differ (:62-64) | device columns: the same; host column: densified, equal below 2^24 (DOUBT 1) |
| MultinomialNB / ComplementNB fast CSR | not the same (float32 atomic adds, a new fold order, :27-30) | fast promises nothing |
| Log1p / Arcsinh (pointwise) | the same bits per stored value; implicit zeros stay zero in both (x_prep/sc_prep.mojo:299, :365) | the same (one unit, :12-13) |
| TotalCountNormalizer row totals | by reading `sp_row_sum_unit` (x_prep/sc_prep.mojo:192-211): a sequential fold, dense over every column ascending, CSR over stored entries; adding a zero leaves a float sum unchanged, so a CANONICAL CSR folds the same nonzero sequence and should give the dense words; an unsorted row folds in another order. Not tested; signed-zero rows not traced | the same (one unit) |
| ClippedStandardScaler, HighlyVariableGenes, Scrublet, SCVI, rank_genes_groups, graph functions | not traced | not traced |
| CSC input vs CSR input of the same matrix (the core's conversion) | must be the same bits: the conversion moves words and casts each value once (float64 -> float32 is the same rounding whichever layout carried it); a canonical CSC becomes a canonical CSR. This is the property lane SP1's suite pins | |

Recommendation: no requirement that sparse equal dense. Each sparse kernel states its relation to the dense path
(bits or a tolerance, with its check) beside the kernel, as csr_pca.mojo already does.

---------------------------------------------------------------------------------------------------------------------

## 5. THE FIRST ESTIMATORS TO SERVE SPARSE THROUGH C (ordered by value for R / single-cell / text)

| order | estimator | true sparse kernel today | the deciding test | notes |
|---|---|---|---|---|
| 1 | TotalCountNormalizer, Log1pTransformer, ArcsinhTransformer, ClippedStandardScaler (zero_center=False), HighlyVariableGenes, RegressOut | yes (1.2) | capi/tests/smoke_sp_prep.h: a stored CSR fixture's transform through C equals the Python door's CSR output on the same column (digests, bits); the same matrix given as a genes x cells CSC (the R form, no transpose) and as CSR gives the same bits; Log1p sparse equals Log1p dense on the stored values (bits); ClippedStandardScaler zero_center=True refuses a sparse transform / fit_transform in the Python words ("zero_center=True makes a sparse X dense ...", prep_scprep_native_door.mojo:417-420, :435) | the core of single-cell normalisation; R-SCE's `sce_normalize` / `sce_variable_genes` switch to it |
| 2 | TruncatedSVD (randomized), PCA | yes, host and device | smoke_sp_decomp: C CSR fit digest equals the Python CSR fit digest on the same column; sparse vs dense within checks/native_tests/csr_pca_check.mojo's tolerances; a non-canonical CSR takes the dense route (the Python rule); PCA's C route gains `second` and a dense PCA call is unchanged (its digest before and after) | the dimension reduction before neighbours / clustering; text LSA |
| 3 | Scrublet | yes | smoke_sp_prep (Scrublet case): C equals Python on a CSR fixture | doublet scoring, single-cell QC |
| 4 | MultinomialNB, ComplementNB | yes, device columns only | smoke_sp_nb on the L40S (identical: digest equals Python's; equals the dense fit below 2^24); host column: densified, digest equals the dense host fit | text classification |
| 5 | UMAP (`graph=`, `metric='precomputed'`), the graph functions (Leiden, Louvain, connected_components, PageRank, DiffusionMap, shared_neighbors_graph, PAGA) | yes (graph kernels) | M-MANI's smoke_p3mani and the F lanes' function_conformance cases with a sparse adjacency fixture | the single-cell clustering chain after PCA |
| 6 | the densified estimators of 1.3 (NearestNeighbors, KNeighbors*, SVC / SVR, KernelPCA, NMF, LDA, ...) | no: exact densify | one case per family: sparse equals the densified dense input (bits); above 2^31 - 1 elements refused in the bound's words | correctness of the convenience path; no memory win |
| 7 | the linear models in every method where scikit-learn 1.9.1 takes a sparse X (lane w858, 2026-12-25) | no: exact densify | member_cases_w858.json, verify tests identity.sparse-linear.* | a sparse kernel for them is still Q-S5 |
| - | KMeans | NO sparse kernel (1.4) | refusal text case only | k-means on sparse is a new kernel: Q-S5 |

MEMORY TEST PLAN (run on the CPU box at all cores; never the laptop): a synthetic count matrix written by a Mojo
fixture generator (Philox, each stored entry a Poisson count, row blocks in parallel), never a board dataset.
- Single-cell shape: 200,000 rows x 30,000 columns, density 0.05: nnz = 3.0e8 (fits int32). CSR bytes: data float32
  1.2 GB + indices int32 1.2 GB + indptr 0.8 MB = 2.4 GB; as R gives it (float64 data) 3.6 GB. Dense float32: 6.0e9
  elements = 24 GB and above the densify bound (2^31 - 1), so a densify rule is refused and a kernel rule must never
  allocate rows x cols. Fit TotalCountNormalizer -> Log1pTransformer -> TruncatedSVD(n_components=50) through C from
  the genes x cells CSC form. Pass: peak RSS (getrusage in the smoke) below input bytes + one float32 data copy
  (1.2 GB) + the conversion's index copy (1.2 GB) + TruncatedSVD's CSC form built per fit (2.4 GB,
  x_decomp/csr_pca.mojo:15-16) + 1 GB of working set; that is 3.6 + 1.2 + 1.2 + 2.4 + 1 = 9.4 GB against 24 GB dense.
  Each term is from the arithmetic above; the smoke prints the measured peak and the bound.
- Text shape: 1,000,000 rows x 2^20 columns, about 150 stored entries per row (density 1.4e-4, nnz 1.5e8): CSR 1.2 GB;
  dense is 1.0e12 elements (impossible). Fit MultinomialNB on the L40S (identical) and TruncatedSVD on the host.
  Pass: completes, peak RSS below 3 x the CSR bytes.
- Above int32: 1,000,000 x 30,000 at density 0.08 (nnz 2.4e9): refused in the bound's words (until Q-S3), never a
  crash or a wrapped offset.

---------------------------------------------------------------------------------------------------------------------

## 6. LANES

Ownership per spec 7.0 (docs/plans/C_LIBRARY_PASS3_SPEC.md:1759-1766). W1 already lists "sparse X" in its scope
(:1850) and has no branch yet, so the C form rides the one ABI 9 bump. R1 and R2 are merged (lane/pass3 9e15d4c85f
merges p3-reconcile after R1, R2): their files are free for SP2 / SP3 in wave 1, then pass to NN1 in wave 2 (Q-S9).

| lane | scope | owns | depends on | deciding test | size |
|---|---|---|---|---|---|
| SP1 SPARSE-CORE (wave 1) | core/sparse_admit.mojo (2.2 steps 1-4); `sparse_csc_to_csr` and the one-pass narrow / shift / cast scatter in core/sparse_coo_csr_impl.mojo; the base shift in `csr_index_words` (core/decomp_csr_impl.mojo); the densify made parallel by rows (core/host_sparse_impl.mojo, bits unchanged); core/tests/sparse_admit_suite.mojo | the new file and those three core files (no 7.0 owner) | this document | the suite: CSR / CSC / COO x I32 / I64 x F32 / F64 x zero / one-based give the same member words as a stored fixture CSR; CSC and CSR of one matrix give identical words; the parallel densify equals the serial one's words; each structure refusal's text | M |
| SP2 SPARSE-READ (wave 1, R1's files) | C60 in the reader; `SchemaMethod.sparse_*`; core/member_host_door.mojo: at X admission, LAYOUT_SPARSE -> `sparse_admit` by the method's rule, MEMBER_X_CSR block (owned by the call), densify, refusal 2.5; the `same` / `result` outputs; FunctionView's sparse fields with F0's owner (core/function_call.mojo is F0's: SHARED NEED there) | R1's files of 7.0 | SP1's contract | core/tests/core_member_smoke.mojo: one case per rule (kernel, kernel_or_densify both ways, densify, refuse, the bound) | M |
| SP3 SPARSE-GEN (wave 1, R2's files) | C60 in tools/ops/gen_member_schema.py and gen_function_schema.py (fields, refusal of an unknown rule or hook), INPUT_SPARSE 2048 in INPUT_BITS, the manifest `sparse` key; the R template: a generated wrapper whose method has `sparse` passes a Matrix object to the runtime's sparse marshal | R2's files | SP2's fields | `pytest tools/tests/test_gen_member_schema.py` and the generators' `--check` (orchestrator) | S |
| W1 ABI9-WIRE (its existing row, plus) | the `mojolearn_sparse` struct and constants in capi/mojolearn_core.h and capi/capi_abi.mojo; check_capi_header.py pairs; capi decoding: x_dtype / array dtype LAYOUT_SPARSE -> the descriptor's address to member_host / the function body; `mojolearn_result_sparse`; the R runtime: r/mojolearn/R/model.R recognises dgCMatrix / dgRMatrix / dgTMatrix / ngCMatrix and src/mojolearn_glue.c builds the descriptor from the S4 slots (R_do_slot), no copy | W1's files | SP1-SP3 contracts | capi_smoke: one sparse fit through each entry point; the R test `sparse input equals dense` for a densify estimator | adds S to W1 |
| SP-PREP (wave 2; M-PREP's files after M-PREP) | prep.json C60 keys for the six count-data kinds and Scrublet (`kernel`, output `same` / `result` / `dense` as 1.5); state whether the member can write values without the structure copy (2.6) | core/prep_member.mojo, prep.json, smoke_sp_prep.h | W1, SP2 | smoke_sp_prep (section 5 row 1) | M |
| SP-DECOMP (wave 2) | decomposition.json keys (PCA / TruncatedSVD `kernel_or_densify`, `sorted`); `pca_csr_eligible`'s rule into core/decomposition_member.mojo as the hook; PCA's C route row gains `second` (core/member_route_rows_fam2e.mojo:221-228: the TSVD decomp provider as the TSVD row takes it, :234-242), read only by a CSR call | decomposition.json, the Decomposition rows of member_route_rows_fam2e.mojo, core/decomposition_member.mojo, smoke_sp_decomp.h | W1, SP2 | smoke_sp_decomp (row 2) | M |
| SP-NB (wave 2; M-NB's files after M-NB) | naive_bayes.json keys; the member accepts the MEMBER_X_CSR block beside NB_X_CSR's six words (one admission form for C; NB_X_CSR stays for the Python door until the Python pass deletes it) | core/naive_bayes_member.mojo, naive_bayes.json, smoke_sp_nb.h | W1, SP2 | smoke_sp_nb on the L40S (row 4) | S |
| M-MANI (its wave-1 row) | UMAP `graph=` and `metric='precomputed'` as sparse arrays (C60 on the keyword array), `graph_` as a D12 list attribute + shape | its files | SP2 (the contract) | smoke_p3mani | (in its M) |
| F lanes of the graph functions | the `sparse` key on their adjacency / connectivity arrays | their function files | SP2 | their function_conformance cases with a sparse fixture | (in theirs) |
| SP-DENSE (wave 2) | the `densify` key on every estimator of 1.3 (one line per method in each family's schema) | wave-2 owners of those schema files: listed as SHARED NEEDS for each | SP2 | one case per family (row 6) | S |
| SP-MEM (after the wave-2 merge) | the memory test plan of section 5: the Mojo fixture generator and the three C smoke cases | new files | everything above | the three passes of section 5 on the CPU box and the L40S | S |

What the R lanes then switch on:
- R-SCE (r-sce-RESULT.md:51-53, SHARED NEED C :96-99): `sce_normalize` and `sce_variable_genes` hand `counts(sce)` as
  the genes x cells CSR descriptor (no `t()`, no `as.matrix`); `.sce_densify_limit` and `options(mojolearn.densify_limit)`
  are DELETED (the core's rule decides; one implementation); `sce_reduce` passes the sparse assay to
  TruncatedSVD / PCA; a CSR result (`same`) is stored back as a dgCMatrix of genes x cells sharing @i / @p.
- R-FRAMES: the generated wrappers accept a Matrix object wherever the manifest's method has `sparse`; the parsnip
  engine sets `allow_sparse_x = TRUE` only for models whose fit method has a `kernel` or `kernel_or_densify` rule
  (none of rand_forest, linear_reg, logistic_reg, nearest_neighbor today: 1.4 / 1.3). `sparse.model.matrix` one-hot
  output (dgCMatrix) then reaches only those.

### 6.1 QUESTIONS FOR ANDREW (each with a recommendation)

| Q | question | recommendation |
|---|---|---|
| Q-S1 | A sparse X given to an estimator with no sparse kernel: densify in core (as Python does for the 1.3 list) or refuse? | Densify in core for exactly the estimators Python densifies, under Python's bound, so every language behaves as Python; refuse the rest with scikit-learn's text. |
| Q-S2 | A non-canonical CSR for PCA / TruncatedSVD: Python densifies it. Keep that, or have the core sum duplicates and sort rows (one pass) and take the sparse kernel? | Keep Python's rule now (a C fit and a Python fit of one input must give the same bits); revisit in the Python pass, when both adapters change together. |
| Q-S3 | Matrices above 2^31 - 1 stored entries (a million cells at 8 percent): the kernels index with int32 offsets. | Accept I64 in the C form now (narrowed when it fits, refused in words above), and open a kernel lane for int64 offsets in the count-data units and x_decomp/csr_pca.mojo; the cell counts of current atlases already cross it. |
| Q-S4 | Sparse results for OneHotEncoder (whose `sparse_output=True` default is ignored today), LabelBinarizer, MultiLabelBinarizer, SplineTransformer, RandomTreesEmbedding, contingency_matrix: new kernels? | Yes, as one later lane writing the RESULT form of 2.6; OneHotEncoder first (one-hot categories are a named use). Until then C keeps Python's behaviour exactly. |
| Q-S5 | Text and single-cell users want LogisticRegression / SGD and KMeans on sparse X; there is no sparse kernel. Add them? | Yes, as new kernel lanes after this wiring (a new capability, so your call): a CSR SpMV-based logistic regression and k-means on CSR rows. |
| Q-S6 | The DIA / BSR / DOK / LIL SciPy formats: today densified natively in Python; they have no C form. | Python adapter refuses them naming `.tocsr()` once Python is on C; no core words for them (rare in practice). |
| Q-S7 | R passes double counts; the core casts @x to float32 on every call (fit, then transform). Keep a float32 copy in the fitted state? | No: the cast is nnz words per call, the same rule the dense path follows; a copy held in the state costs memory for every model. |
| Q-S8 | OUTPUT ownership: should `mojolearn_result_sparse` lend core-owned arrays (zero copy for Rust / C++ / Julia) or only copy out? | Lend (borrowed until `mojolearn_result_free`), and keep `mojolearn_result_get` for languages that copy. |
| Q-S9 | R1's and R2's files are free after their merge; SP2 / SP3 take them in wave 1, then they pass to NN1 in wave 2. | Yes, one owner at a time, as 7.0 does for W1 / W2. |

---------------------------------------------------------------------------------------------------------------------

## 7. WHAT THIS REMOVES, AND DOUBTS

Removed when the lanes land (AGENTS.md "remove what a change made unnecessary"):
- R-SCE's interim densify (`.sce_densify_limit`, `options(mojolearn.densify_limit)`, the `as.matrix` of a sparse
  assay; r-sce-RESULT.md:51-53): the core's rule replaces it.
- The per-door copies of the sparse rules (the count-data door's CSR test, the PCA / TSVD eligibility and
  rows-ascending decisions, the NB `_csr_route_ready`, the graph doors' grouping): moved into core by SP1 / SP2 and
  the family lanes; the Python doors keep theirs until the Python pass deletes the doors (pass3-common.md: no
  bindings/ edit before it).
- NB_X_CSR's six-word record (core/naive_bayes_member.mojo:262, :1482-1492): a second CSR convention beside
  MEMBER_X_CSR; deleted with the NB Python door in the Python pass, once the member reads only the block.
- bindings/prep_classify_common_door.mojo:344-351 `csr_input` (and struct `CsrIn` :326) has no caller (rg
  `csr_input(` finds only its definition) and calls the user's `tocsr()` method (a Python call on a user object):
  dead code for the Python pass to delete.

DOUBTS (file:line):
1. x_prep/fastnb_csr.mojo:62-64 says that from 2^24 counts the device CSR words "may differ" from the host column's
   (densified) digest and that "host digests are recorded, not required", while AGENTS.md:175-178 says the CPU column
   is required and the GPU columns are checked against it. Not decided here; SP-NB states which holds.
2. Whether ClippedStandardScaler, HighlyVariableGenes, Scrublet and the graph kernels give the dense words on a
   canonical CSR: not traced (section 4).
3. Whether the prep member can write a `same` output's values without its arena's structure copy
   (core/prep_member.mojo:4199-4207): not traced (2.6).
4. Metal: every column statement above for Metal follows from one unit source (x_prep/sc_prep.mojo:12-13) or the
   DevExec instantiation (x_decomp/tsvd_native_decomp.mojo:43-44); no Metal build of a CSR route was read.
5. The densifying line of EllipticEnvelope, MinCovDet, KNNImputer and NearestCentroid (1.3): not traced.

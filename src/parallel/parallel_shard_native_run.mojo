# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed rules of the seven shard drivers (RUN): the numeric-mode, fitted,
width, feature-count and shape refusals of the RBFSampler, scaler, Gaussian
process classifier, forest, reference-shard, parallel-query and distributed
IVF drivers, the reference shard width plan under the signed-int32 shape
contract, and the status words of the native merges.
`bindings/parallel_shard_native_door.mojo` unpacks the Python values into
these arguments, runs the shards on the process pool (one worker per device)
and packs the result; no Python object reaches this file. Every function is
a word or text comparison made once per driver call or once per shard reply;
the partition, the device index admission and the block copies are in
`parallel_shard_common_run.mojo`."""

from core.hotpath_impl import HP_I32, HP_U32

comptime SHARD_INT32_LIMIT = 2147483647


# ------------------------------------------------------------ shared rules
def shard_mode_identical(present: Bool, exact: Bool, word: String) -> Bool:
    """An estimator's own numeric-mode word admits the identical drivers when
    it is absent or the exact text `identical`."""
    return not present or (exact and word == "identical")


def shard_identical_admit(identical: Bool, refusal: String) raises:
    if not identical:
        raise Error("ValueError: " + refusal)


def shard_fitted_admit(fitted: Bool, refusal: String) raises:
    if not fitted:
        raise Error("ValueError: " + refusal)


def shard_positive_admit(exact: Bool, value: Int, refusal: String) raises:
    """`exact`: the value is an exact int (`value` is read only then)."""
    if not exact or value < 1:
        raise Error("ValueError: " + refusal)


def shard_features_admit(given: Int, fitted: Int) raises:
    if given != fitted:
        raise Error("ValueError: input feature count differs from fit")


def shard_member_host(says_cpu: Bool, has_key: Bool, vendor_word: Int) -> Bool:
    """The driver's route (typed-core L6b; was the door's `_member_host` body):
    True (a host pool and the CPU images' merges) when the member says
    device='cpu' in a process whose base image is not the CPU-only one.
    `has_key` / `vendor_word` are the recorded base table key and its vendor
    word, read by the door only when the member says 'cpu'."""
    if not says_cpu:
        return False
    if has_key and vendor_word == 0:
        return False
    return True


def shard_store_once(blocks: Int, workers: Int) -> Bool:
    """N452 (lane ne2-i-j): with more blocks than workers, the call's shared
    operands go to each worker once (`shard_run_stored`), not once per block.
    One rule for the RBFSampler, GPC fit / predict and forest drivers (each
    door had `blocks > n_devices` inline)."""
    return blocks > workers


def shard_envelope_admit(exact: Bool, fields: Int) raises:
    """A request's payload record: the exact tuple `(state, args)`."""
    if not exact or fields != 2:
        raise Error("parallel shards: invalid worker request envelope")


# ------------------------------------------------------------ RBFSampler
def rbf_features_admit(given: Int, fitted: Int) raises:
    if given != fitted:
        raise Error("ValueError: X has " + String(given) + " features, the fit had " + String(fitted))


def rbf_part_admit(rank: Int, columns: Int, components: Int) raises:
    """One worker block (`columns` is read only for a rank of 2)."""
    if rank != 2 or columns != components:
        raise Error("ValueError: RBFSampler worker returned an invalid result shape")


# ------------------------------------------------------------ scalers
def scaler_result_method(inverse: Bool) -> String:
    """The public-result method word of a column-sharded scaler transform
    (it picks the result rule in `parallel_public_result`)."""
    return String("inverse_transform") if inverse else String("transform")


def scaler_input_admit(listed: Bool, dtype: String, rank: Int, rows: Int, columns: Int) raises:
    """`rows` and `columns` are read only for a rank of 2."""
    # float64 is converted to float32 once by the shared admission cast
    # (admit_family_cast: round-to-nearest-even, out-of-range refused).
    if not listed and dtype != "<f4" and dtype != "<f8":
        raise Error("TypeError: Scaler input must have dtype float32 or float64")
    if rank != 2 or rows == 0 or columns == 0:
        raise Error("ValueError: Scaler requires a nonempty two-dimensional input")
    if rows * columns > SHARD_INT32_LIMIT:
        raise Error("ValueError: Scaler exceeds the native Int32 indexing bound")


# (lane w520-d2a: `scaler_weight_admit`, the scalers' multi-device refusal of sample_weight, deleted: the column blocks
# carry StandardScaler's weights, parallel/parallel_devices_shard.mojo `devices_fit_scaler`)


def scaler_fit_mode_admit(exact: Bool, word: String) raises:
    """The fitted mode word is present, exact text and `identical`."""
    if not exact or word != "identical":
        raise Error("ValueError: parallel scaler transforms require an IDENTICAL fit")


def scaler_block_admit(rows: Int, columns: Int, expected_rows: Int, expected_columns: Int) raises:
    """`columns` is read only when the rows agree."""
    if rows != expected_rows or columns != expected_columns:
        raise Error("ValueError: scaler worker returned an invalid block shape")


# ------------------------------------------------------------ Gaussian process classifier
def gpc_mode_kind_admit(absent: Bool, exact: Bool) raises:
    if not absent and not exact:
        raise Error("ValueError: parallel GPC requires IDENTICAL numeric mode")


def gpc_mode_defaults(absent: Bool, word: String) -> Bool:
    """An absent or empty own word takes the process default mode."""
    return absent or word == ""


def gpc_mode_admit(exact: Bool, word: String) raises:
    if not exact or word != "identical":
        raise Error("ValueError: parallel GPC requires IDENTICAL numeric mode")


def gpc_labels_admit(codes: Int, rows: Int, classes: Int) raises:
    if codes != rows:
        raise Error("ValueError: y length differs from X rows")
    if classes < 2:
        raise Error("ValueError: GaussianProcessClassifier requires at least two classes")


def gpc_method_admit(exact: Bool, method: String) raises:
    if not exact or (method != "predict" and method != "predict_proba"):
        raise Error("ValueError: method must be predict or predict_proba")


def gpc_features_admit(given: Int, fitted: Int) raises:
    if given != fitted:
        raise Error("ValueError: GaussianProcessClassifier: X has " + String(given) + " features, fit saw " + String(fitted))


def gpc_ovr_columns(n_classes: Int) -> List[Int]:
    """The one-vs-rest class columns a fit runs, one binary Laplace fit each:
    class 1 alone for two classes, every class otherwise."""
    var columns = List[Int]()
    if n_classes == 2:
        columns.append(1)
    else:
        for k in range(n_classes):  # small-loop(the one-vs-rest classes)
            columns.append(k)
    return columns^


@fieldwise_init
struct GpcPredictPlan(ImplicitlyCopyable, Movable):
    """The worker words and the result route of a sharded GPC predict.
    `proba`: the caller asked predict_proba; `binary`: two fitted classes (the
    one fit's column is the answer, decoded or not); `want_proba`: the worker
    returns probabilities; `out_kind`: the worker's binary output word
    (0 none, 1 decoded codes, 2 [1 - p, p] rows)."""
    var proba: Bool
    var binary: Bool
    var want_proba: Bool
    var out_kind: Int


def gpc_predict_plan(proba: Bool, n_classes: Int) -> GpcPredictPlan:
    var binary = n_classes == 2
    var out_kind = 0
    if binary:
        out_kind = 2 if proba else 1
    return GpcPredictPlan(proba, binary, proba or n_classes > 2, out_kind)


def gpc_rows_admit(rows: Int, expected: Int) raises:
    if rows != expected:
        raise Error("ValueError: GPC worker returned an invalid row count")


# ------------------------------------------------------------ forest
def forest_count_admit(count: Int) raises:
    if count < 1:
        raise Error("ValueError: n_estimators must be positive")


def forest_rebased_length(raw: Int, parts: Int) -> Int:
    """Entries of the joined node-offset table: every shard's table starts at
    0, so one leading 0 stands for all of them."""
    return 1 + raw - parts


def forest_offsets_admit(dtype: String) raises:
    if dtype != "<i4":
        raise Error("ValueError: forest worker returned non-int32 node offsets")


# ------------------------------------------------------------ reference shards
def query_ranges_nonempty(mut ranges: List[Int]):
    """A the retired parallel query holder call over zero rows still sends one empty block."""
    if len(ranges) == 0:
        ranges.append(0)
        ranges.append(0)


def reference_algorithm_admit(exact: Bool, algorithm: String) raises:
    if not exact or (algorithm != "auto" and algorithm != "brute"):
        raise Error("ValueError: reference sharding requires the IDENTICAL brute-force arm")


# (audit deleted-doors-audit, 2026-12-09: `reference_knn_admit`, the identical-only KNN admission of the reference
# shards, deleted: fast-refusals (2026-12-07) lifted it and left it with no caller; recoverable at 1dcf96d112.)


def reference_k_admit(exact: Bool, k: Int, rows: Int) raises:
    """`exact`: k is an exact int (`k` is read only then)."""
    if not exact or k < 1 or k > rows:
        raise Error("ValueError: n_neighbors must be an integer in [1, reference rows]")


def reference_cell_limit(rows: Int, features: Int) raises -> Int:
    """The most rows one shard may hold so that rows * features stays a
    signed int32 (the native shape contract of the brute-force kernels)."""
    if rows > SHARD_INT32_LIMIT:
        raise Error("ValueError: reference row count exceeds the native signed-int32 shape contract")
    var cell_limit = SHARD_INT32_LIMIT // features
    if cell_limit < 1:
        raise Error("ValueError: feature count exceeds the native signed-int32 shape contract")
    return cell_limit


def reference_width(cell_limit: Int, rows: Int, devices: Int, given: Bool, width: Int) raises -> Int:
    """Rows per reference shard: the caller's width, or an even split over
    the devices capped by the cell limit; a shard above the limit is refused."""
    var chosen = width if given else min(cell_limit, (rows + devices - 1) // devices)
    if min(chosen, rows) > cell_limit:
        raise Error("ValueError: reference shard exceeds the native signed-int32 cell-count contract")
    return chosen


def reference_ids_admit(dtype: String) raises:
    """A shard's ids that are not int64 are widened from int32 or uint32."""
    if dtype != "<i4" and dtype != "<u4":
        raise Error("ValueError: reference shard ids require int32, uint32 or int64, got " + dtype)


def reference_ids_code(dtype: String) -> Int:
    """The element code an admitted non-int64 id block is widened from
    (`reference_ids_admit` refused every other dtype)."""
    return HP_I32 if dtype == "<i4" else HP_U32


def reference_block_k(k: Int, start: Int, stop: Int) -> Int:
    """Candidates asked of one reference block: k, or the block's rows when fewer."""
    return min(k, stop - start)


def reference_block_bytes(start: Int, stop: Int, features: Int) -> Int:
    """A reference block's float32 bytes (the diagnostic record's word)."""
    return (stop - start) * features * 4


def reference_merge_admit(status: Int) raises:
    if status == 1:
        raise Error("RuntimeError: reference worker returned an invalid neighbor index")
    if status == 2:
        raise Error("RuntimeError: reference shards returned too few neighbors")


# ------------------------------------------------------------ distributed IVF
struct IvfShardMaps(Movable):
    """The coordinating process's typed state of one distributed IVF index:
    the words a search decides on (closed, the feature and neighbor counts,
    the metric code) and the shard plan's global-id map, ONE owned int32
    buffer of the index's rows (shard p's map is its words [start_p,
    start_p + rows_p)), written once by the plan at construction
    (`parallel_ivf_shard_plan`) and read by every merge
    (`parallel_ivf_merge_shards`). Audit lane AMG, 2026-12-04: these maps were
    Python Arrays (a per-shard copy of the plan's map) pinned in a list by the
    door's owner; they are derived state the result depends on, so they live
    here, Python-free, and the door's owner keeps only its transport pins."""
    var closed: Bool
    var n_features: Int
    var n_neighbors: Int
    var metric: Int
    var map_rows: List[Int]
    var map_starts: List[Int]
    var map: List[Int32]

    def __init__(out self, n_features: Int, n_neighbors: Int, metric: Int, rows: Int):
        self.closed = False
        self.n_features = n_features
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.map_rows = List[Int]()
        self.map_starts = List[Int]()
        # At least one word, so the plan always receives a valid address.
        self.map = List[Int32](length=max(rows, 1), fill=0)


def ivf_maps_address(mut maps: IvfShardMaps) -> Int:
    """The address of the whole global-id map, where the plan writes it."""
    return Int(maps.map.unsafe_ptr())


def ivf_maps_add_shard(mut maps: IvfShardMaps, start: Int, rows: Int):
    """Record stored shard [start, start + rows) of the map."""
    maps.map_starts.append(start)
    maps.map_rows.append(rows)


def ivf_maps_shard_address(mut maps: IvfShardMaps, shard: Int) -> Int:
    """Shard `shard`'s global-id map address (0 for an empty shard, as the
    per-shard copy's address was recorded)."""
    if maps.map_rows[shard] < 1:
        return 0
    return Int(maps.map.unsafe_ptr()) + maps.map_starts[shard] * 4


def ivf_open_admit(closed: Bool) raises:
    if closed:
        raise Error("RuntimeError: distributed IVF index is closed")


def ivf_offsets_admit(status: Int) raises:
    if status == 1:
        raise Error("ValueError: IVF original IDs must be a permutation of stored row IDs")
    if status != 0:
        raise Error("ValueError: invalid global IVF list offsets")


def ivf_parts_count(devices: Int, rows: Int) -> Int:
    """Stored shards of a distributed index: one per device, never more than rows."""
    return min(devices, rows)


def ivf_part_start(part: Int, rows: Int, parts: Int) -> Int:
    """Shard `part`'s first stored row (shard `part + 1`'s start is its end):
    contiguous, balanced to one row."""
    return part * rows // parts


def ivf_map_address(rows: Int, map_address: Int, counts_address: Int) -> Int:
    """A shard's global-id map address for the merge: an empty map passes the
    counts address, so the merge never sees a null pointer."""
    return map_address if rows > 0 else counts_address


def ivf_cosine_finalize(metric: Int) -> Bool:
    """Metric code 1 (cosine) finalizes the merged distances natively."""
    return metric == 1


def ivf_receipt_admit(stored: Int, rows: Int) raises:
    if stored != rows:
        raise Error("ValueError: IVF storage receipts differ from shard sizes")


def ivf_queries_admit(rows: Int) raises:
    if rows < 1:
        raise Error("ValueError: at least one query is required")


def ivf_features_admit(given: Int, fitted: Int) raises:
    if given != fitted:
        raise Error("ValueError: query features differ from index")


def ivf_parts_admit(parts: Int, shards: Int) raises:
    if parts != shards:
        raise Error("ValueError: incomplete IVF result shards")


def ivf_merge_admit(status: Int) raises:
    if status == 0:
        return
    if status == 1:
        raise Error("ValueError: invalid IVF candidate count")
    if status == 2:
        raise Error("ValueError: invalid IVF local row id")
    if status == 4:
        raise Error("ValueError: NaN distance in an IVF shard result")
    raise Error("ValueError: IVF shard merge failed")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE REWRITE OF A VERIFY LANE (lane w507, 2026-12-19): every `devices` value a lane names (its construction,
its makes, its fit keywords, its calls) set to a given list. One body for the two callers: the core verify's
multi-driver check (core/verify_run.mojo THE MULTI-DRIVER CHECK: the lane's device for two ranks on one GPU) and the
one-time cross-vendor test's roles (core/multi_gpu_evidence.mojo: a worker on its own machine's device). Verify is
started and judged through the exported C functions (`mojolearn_verify_run`); this file only rewrites a lane before it
runs. Small loops over a lane's few values, once per lane run: nothing to split across cores."""
from core.verify_types import VerifyLane, VerifyArray
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT
from core.member_schema import schema_find  # lane w520-d2a: row 3's estimators with the drivers' devices
from core.member_devices import member_devices_class


def _device_value(ids: List[Int]) -> SchemaValue:
    """The NUMBERS value of the device list `ids`."""
    var words = List[Float64](capacity=len(ids))
    for d in range(len(ids)):  # small-loop(the device ids: a few)
        words.append(Float64(ids[d]))
    return SchemaValue(words^)


def _set_devices(keys: List[String], mut values: List[SchemaValue], ids: List[Int]) -> Int:
    """Every value named "devices" among `keys` / `values` set to `ids`; the number set. A value given as INTEGERS (the
    function lanes' `"kind": "integers"`: exact int64 words beside the float views) stays INTEGERS."""
    var n = 0
    for k in range(min(len(keys), len(values))):  # small-loop(one call's values: a handful)
        if keys[k] == "devices":
            var integral = len(values[k].exact) > 0
            var v = _device_value(ids)
            if integral:
                var words = List[Int64](capacity=len(ids))
                for d in range(len(ids)):  # small-loop(the device ids: a few)
                    words.append(Int64(ids[d]))
                v.exact = words^
            values[k] = v^
            n += 1
    return n


def _restores(method: String) -> Bool:
    return method == "load_distributed" or method == "load_partitioned"


def verify_devices_rewrite(mut lane: VerifyLane, before: List[Int], after: List[Int]) -> Int:
    """Every `devices` value of `lane` set to `before`, and from its first restoring call (load_distributed /
    load_partitioned) on to `after`. The number of values set (0: the lane names no devices)."""
    # the keys are copied first: one borrow of the lane's names and one mutable borrow of its values never overlap
    var n = _set_devices(lane.keys.copy(), lane.values, before)
    n += _set_devices(lane.fit_keys.copy(), lane.fit_values, before)
    n += _set_devices(lane.call_keys.copy(), lane.call_values, before)
    for m in range(len(lane.makes)):  # small-loop(the lane's makes: a few)
        n += _set_devices(lane.makes[m].keys.copy(), lane.makes[m].values, before)
    var restored = False
    for c in range(len(lane.calls)):  # small-loop(the lane's calls: a dozen)
        if _restores(lane.calls[c].method):
            restored = True
        n += _set_devices(lane.calls[c].keys.copy(), lane.calls[c].values, after if restored else before)
    return n


# ---------------------------------------------------------------- THE TABLE OF THE MULTI-DRIVER CHECK (2026-12-20)
# Which lanes the core verify's multi-driver check reruns with N ranks on the lane's one device (core/verify_run.mojo
# THE MULTI-DRIVER CHECK), decided BEFORE the rerun by a stated fact about the driver and the column, never by the
# words of a refusal afterwards. A lane that no row names is rerun, and a refusal of that rerun fails the lane on
# every column. The first Mac run of the check (2026-12-20, 73 lanes refused) and the first CPU run (job cpc1-0002)
# are where the rows come from; each row says why the driver has no N-rank form.
#
#   row  where                         the fact
#   1    every column                  AN OFFLOADED REPLAY IS ONE DEVICE BY DEFINITION. The byte LM trainer's `offload`
#                                      schedule replays the shards on one device and offloads to the host between
#                                      them (parallel/parallel_byte_native_run.mojo byte_devices_admit: "exactly one
#                                      device"). There is no second owner to give a rank to.
#   2    every column                  A SHARD-MAPPED DRIVER TAKES AT MOST ONE RANK PER LOGICAL SHARD OR STAGE.
#                                      DistributedProgram and Sequential's devices (ranks <= logical_shards),
#                                      PartitionedProgram (ranks <= stages) and the byte LM trainer's `replica`
#                                      schedule (ranks <= logical_shards) refuse more ranks than the lane's own
#                                      shard or stage count, and that count is part of the arithmetic (the reduction
#                                      order), so the check cannot raise it without changing the lane's bits. A lane
#                                      whose count is under N (the count its `devices` value sits beside; where the
#                                      door's default applies, 1 for the programs and the trainer, the device count
#                                      for Sequential) has no N-rank form. Lanes with a count of N or more are rerun.
#                                      (The byte LM `model_pool` schedule places layers, not shards, on its devices:
#                                      it is rerun.)
#   3    the CPU column                THE CPU LIBRARY HAS ONE DEVICE, THE HOST. DistributedProgram and
#                                      PartitionedProgram (opened or restored) and a fit plan's devices (Sequential)
#                                      run there as ONE replay over their logical shards, which is the lane's own
#                                      run; their doors admit devices=(0,) only (autograd/owned_program_member.mojo
#                                      `_devices`, autograd/model_descriptor.mojo). The drivers whose host form does
#                                      take ranks (the optimizer's all-reduce: host workers) are rerun there. And an
#                                      estimator's own `devices` (lane w520-d2a): the CPU library does not read it
#                                      (core/member_devices.mojo), so its lane is the estimator's ordinary fit on the
#                                      CPU column and is not rerun there.
#   4    every column                  THE LANE'S OWN REQUEST LIES UNDER ITS COOPERATIVE DRIVER'S SPLIT, by a fact of
#                                      the request that is read here (the second Mac run, 2026-12-20: six lanes of
#                                      the functions' eight-row conformance case). A cooperative driver binds the
#                                      ranks and the FAMILY splits its own work over them; where the family has
#                                      nothing to split for this request, a second rank would get no work and equal
#                                      digests would prove nothing (the check's SPREAD RULE says so after the run;
#                                      these four facts say it before, each from the family's own code):
#                                      (lane w520-d2, 2026-12-20: the drivers are the estimators' own fit and methods
#                                      with `devices` set; each fact reads the lane's estimator and its calls)
#                                      4a  the boosting estimators' fit (GradientBoosting*, OrderedRMSE,
#                                          ExperimentalTwoLevelFeatureFreq): a rank owns WHOLE PACKED FEATURE GROUPS,
#                                          four features at the least (gbdt/methods/pointwise_multi_gpu.mojo
#                                          pointwise_feature_shards: count = min(ranks, groups)); an X of fewer than N
#                                          such groups has no N-rank form.
#                                      4b  (gone with the functions: a score over a state the plain fit placed on one
#                                          device cannot arise, since the fit of an estimator with devices is itself
#                                          the multi-device fit)
#                                      4c  AgglomerativeClustering's fit: THE DISTANCE ROWS ARE SPLIT ON THE
#                                          SINGLE-LINKAGE SOLVER ROUTE ONLY (hierarchy/hierarchy_member.mojo: every
#                                          other linkage is the x_cluster tree route, one device).
#                                      4d  UMAP's transform: A TRANSFORM OF THE FITTED ROWS ANSWERS THE STORED EMBEDDING
#                                          (umap/manifold_member.mojo `_transform_rows`: the same-input reuse), so no
#                                          neighbor search runs and there are no query rows to split.
#                                      A lane of these estimators outside its fact (twelve features, linkage 'single',
#                                      new rows) is rerun, and the spread rule still judges it.
#   5    every column                  A LAYER PLACEMENT IS NOT RANKS (lane w540-p4, NO_DUPLICATES P4). CausalLM's
#                                      `devices` (and CausalLM.load's) name ONE DEVICE PER LAYER of its model
#                                      (transformer/causal_member.mojo `_parallel_place`; was the retired layer-placed causal LM class's
#                                      `layer_devices`, which the check never rewrote): the list's length is the model's
#                                      layer count, so the check cannot give it two ranks without changing the model.
#
# NOT IN THE TABLE, because they do run N ranks on one device: every plan-door driver (the estimators' `devices` fits
# and methods, the neighbors' query row blocks and reference blocks, the forests' groves predict, IVFIndex's parts
# (lane w540-p4: were the retired parallel query holder, the retired reference-sharded k-NN holder, the retired forest predictor holder and the retired distributed IVF holder),
# resample's and cross_val_score's `devices`), on CUDA, HIP and Metal. Metal has one GPU, so its doors admit only device 0; on the check's
# thread they admit device 0 repeated (parallel/parallel_plan_run.mojo plan_vendor_admit and its two siblings), and
# each rank opens its own context on that device (core/driver_device_ctx.mojo).

#: the fewest features one packed group of the boosting family holds (gbdt/methods/pointwise_multi_gpu.mojo
#: `pointwise_feature_shards`: 32, 8 or 4 by the packing policy; a rank owns whole groups)
comptime _GBDT_SMALLEST_GROUP = 4
comptime _SHARD_KEYS_SHARDS = "logical_shards"
comptime _SHARD_KEYS_STAGES = "stages"


def _named_int(keys: List[String], values: List[SchemaValue], name: String) -> Int:
    """The integer value named `name` among `keys` / `values`, -1 when there is none."""
    for k in range(min(len(keys), len(values))):  # small-loop(one call's values: a handful)
        if keys[k] == name:
            if values[k].kind == SCHEMA_VALUE_INT:
                return Int(values[k].integer)
            if values[k].kind == SCHEMA_VALUE_FLOAT:
                return Int(values[k].number)
    return -1


def _named_text(keys: List[String], values: List[SchemaValue], name: String) -> String:
    """The text value named `name` among `keys` / `values`, "" when there is none."""
    for k in range(min(len(keys), len(values))):  # small-loop(one call's values: a handful)
        if keys[k] == name and values[k].kind == SCHEMA_VALUE_TEXT:
            return values[k].text.copy()
    return String("")


def _names_devices(keys: List[String]) -> Bool:
    for k in range(len(keys)):  # small-loop(one call's values: a handful)
        if keys[k] == "devices":
            return True
    return False


def _shard_mapped(owner: String, method: String) -> Int:
    """The shard-mapped doors (row 2): 0 not one of them; 1 the door's default count is 1 (DistributedProgram,
    PartitionedProgram, the byte LM trainer); 2 the default is the device count (Sequential). A restoring call takes
    its count from the checkpoint, not from its own values: 0. (Lane w540-p4: LanguageModelTrainer.from_checkpoint
    takes logical_shards as its constructor does, default 1, and the base checkpoint holds no shard count: 1, as the
    constructor; the retired the retired multi-device byte LM trainer class.from_checkpoint read its count from its envelope.)"""
    if method == "load_distributed" or method == "load_partitioned":
        return 0
    if method == "from_checkpoint":
        return 1 if owner == "LanguageModelTrainer" or owner == "LanguageModelTrainer.from_checkpoint" else 0
    if method == "distribute" or method == "partition":
        return 1
    # (lane w540-p4: the retired multi-device byte LM trainer class is LanguageModelTrainer(devices=), the one byte LM trainer name)
    if owner == "DistributedProgram" or owner == "PartitionedProgram" or owner == "LanguageModelTrainer":
        return 1
    if owner == "Sequential":
        return 2
    return 0


def _list_fact(owner: String, method: String, keys: List[String], values: List[SchemaValue], ranks: Int,
               schedule: String) -> String:
    """Rows 1 and 2 for one list of values that names `devices` ("" when neither applies). `schedule`: the lane's
    byte LM schedule word ("" none), wherever the lane names it."""
    if not _names_devices(keys):
        return String("")
    if schedule == "offload":
        return String("row 1: an offloaded replay is one device by definition")
    if schedule == "model_pool":
        return String("")
    var shards = _named_int(keys, values, String(_SHARD_KEYS_SHARDS))
    var stages = _named_int(keys, values, String(_SHARD_KEYS_STAGES))
    var count = shards if shards >= 0 else stages
    var word = String(_SHARD_KEYS_SHARDS) if shards >= 0 else String(_SHARD_KEYS_STAGES)
    if count < 0:
        var door = _shard_mapped(owner, method)
        if door == 0 or door == 2:
            # (2: Sequential's count, unnamed, is its device count: two ranks are two shards, so it is rerun)
            return String("")
        count = 1
        word = String("default count (the door's)")
    if count < ranks:
        return ("row 2: the lane's " + word + " is " + String(count) + ", and a shard-mapped driver takes at most "
                + "one rank per logical shard or stage")
    return String("")


def _host_fact(lane: VerifyLane) -> String:
    """Row 3 (the CPU column): "" unless the lane's `devices` value is at one of the CPU library's one-device doors."""
    var owner = lane.estimator.copy() if lane.estimator.byte_length() > 0 else lane.name.copy()
    if lane.estimator.byte_length() > 0 and _names_devices(lane.keys) and member_devices_class(schema_find(owner)):
        # lane w520-d2a (item 7): the CPU library does not read an estimator's own `devices` (core/member_devices.mojo
        # resolves it to nothing there): the lane IS the estimator's ordinary fit and calls, recorded on the CPU column
        # like any other lane, and a rerun with two ranks would run the same ordinary fit again and prove nothing
        return String("row 3: the CPU library does not read ") + owner + "'s devices: the lane is its ordinary fit"
    for k in range(len(lane.makes)):  # small-loop(the lane's makes: a few)
        # (a nested estimator's devices: a Pipeline step's, made as a make; the same fact)
        if _names_devices(lane.makes[k].keys) and member_devices_class(schema_find(lane.makes[k].estimator)):
            return (String("row 3: the CPU library does not read ") + lane.makes[k].estimator
                    + "'s devices: the lane is its ordinary fit")
    if (owner == "DistributedProgram" or owner == "PartitionedProgram" or owner == "Sequential") and (
            _names_devices(lane.keys) or _names_devices(lane.fit_keys) or _names_devices(lane.call_keys)):
        return String("row 3: the CPU library runs ") + owner + " as one replay over its logical shards"
    for c in range(len(lane.calls)):  # small-loop(the lane's calls: a dozen)
        var method = lane.calls[c].method.copy()
        if not _names_devices(lane.calls[c].keys):
            continue
        if method == "distribute" or method == "partition" or _restores(method) or owner == "Sequential":
            return (String("row 3: the CPU library runs this driver as one replay over its logical shards (")
                    + method + ")")
    for k in range(len(lane.makes)):  # small-loop(the lane's makes: a few)
        var made = lane.makes[k].estimator.copy()
        if (made == "DistributedProgram" or made == "PartitionedProgram" or made == "Sequential") and _names_devices(
                lane.makes[k].keys):
            return String("row 3: the CPU library runs ") + made + " as one replay over its logical shards"
    return String("")


def multi_driver_fact(lane: VerifyLane, ranks: Int, host: Bool) -> String:
    """THE TABLE (the section's note): "" when `lane` is rerun with `ranks` ranks on its one device on this column
    (`host`: the CPU column), else the row and the fact by which the driver has no such form. Reads the lane's few
    names and values, once per lane run."""
    var owner = lane.estimator.copy() if lane.estimator.byte_length() > 0 else lane.name.copy()
    if (owner == "CausalLM" or owner == "CausalLM.load") and _names_devices(lane.keys):
        # row 5 (lane w540-p4): the model's layers placed one device each, not ranks
        return String("row 5: CausalLM's devices name one device per layer of its model, a placement and not ranks")
    # the byte LM schedule word, wherever the lane names it (its own construction or a make's)
    var schedule = _named_text(lane.keys, lane.values, String("schedule"))
    for k in range(len(lane.makes)):  # small-loop(the lane's makes: a few)
        if schedule.byte_length() == 0:
            schedule = _named_text(lane.makes[k].keys, lane.makes[k].values, String("schedule"))
    if schedule == "model_pool":
        # row 2 for the layer pool: its ranks are LAYER owners (training/byte_lm_layer_pool.mojo: at most one device
        # per layer, plus the head's when it has its own), so a model with fewer layers than ranks has no such form
        var layers = _named_int(lane.keys, lane.values, String("n_layers"))
        for k in range(len(lane.makes)):  # small-loop(the lane's makes: a few)
            if layers < 0:
                layers = _named_int(lane.makes[k].keys, lane.makes[k].values, String("n_layers"))
        if layers >= 0 and layers < ranks:
            return ("row 2: the lane's model has " + String(layers) + " layer(s), and the layer pool takes at most one "
                    + "rank per layer")
    var fact = _list_fact(owner, String(""), lane.keys, lane.values, ranks, schedule)
    if fact.byte_length() == 0:
        fact = _list_fact(owner, lane.fit_method, lane.fit_keys, lane.fit_values, ranks, schedule)
    if fact.byte_length() == 0:
        fact = _list_fact(owner, lane.call_method, lane.call_keys, lane.call_values, ranks, schedule)
    for k in range(len(lane.makes)):  # small-loop(the lane's makes: a few)
        if fact.byte_length() == 0:
            fact = _list_fact(lane.makes[k].estimator, String(""), lane.makes[k].keys, lane.makes[k].values, ranks,
                              schedule)
    for c in range(len(lane.calls)):  # small-loop(the lane's calls: a dozen)
        if fact.byte_length() == 0:
            fact = _list_fact(owner, lane.calls[c].method, lane.calls[c].keys, lane.calls[c].values, ranks, schedule)
    if fact.byte_length() == 0 and host:
        fact = _host_fact(lane)
    if fact.byte_length() == 0:
        fact = _split_fact(lane, ranks)
    return fact^


def _array_named(arrays: List[VerifyArray], name: String) -> Int:
    """The index of the array keyed `name`, -1 when there is none."""
    for k in range(len(arrays)):  # small-loop(a lane's arrays: a handful)
        if arrays[k].key == name:
            return k
    return -1


def _same_rows(a: VerifyArray, b: VerifyArray) -> Bool:
    """Whether two lane arrays are the same rows (dtype, shape and bytes). A few hundred bytes of a small fixture,
    once per lane run."""
    if a.dtype != b.dtype or len(a.shape) != len(b.shape) or len(a.bytes) != len(b.bytes):
        return False
    for k in range(len(a.shape)):  # small-loop(an array's rank: one or two)
        if a.shape[k] != b.shape[k]:
            return False
    for k in range(len(a.bytes)):  # small-loop(a verify fixture's bytes: a few hundred)
        if a.bytes[k] != b.bytes[k]:
            return False
    return True


def _split_fact(lane: VerifyLane, ranks: Int) -> String:
    """Row 4 (every column): "" unless the lane's own request lies under its cooperative driver's split, by a fact
    read from the lane (the section's table, row 4)."""
    # lane w520-d2 (2026-12-20): the drivers are the ESTIMATORS' own fit and methods with `devices` set (the
    # parallel_* functions are gone), so each fact reads the lane's estimator, its construction and its calls. (Row 4b,
    # a score over a state the plain fit had placed on one device, cannot arise any more: the fit of an estimator with
    # devices is itself the multi-device fit.)
    var owner = lane.estimator.copy() if lane.estimator.byte_length() > 0 else lane.name.copy()
    var fit_x = _call_array(lane, String("fit"), String("X"))
    if (owner == "GradientBoosting" or owner == "GradientBoostingClassifier" or owner == "GradientBoostingRegressor"
            or owner == "OrderedRMSE" or owner == "ExperimentalTwoLevelFeatureFreq"):
        # 4a: the boosting family's ranks are whole packed feature groups, four features at the least
        if fit_x.found and len(fit_x.array.shape) == 2:
            var features = Int(fit_x.array.shape[1])
            var groups = (features + _GBDT_SMALLEST_GROUP - 1) // _GBDT_SMALLEST_GROUP
            if groups < ranks:
                return ("row 4a: the lane's X has " + String(features) + " feature(s), " + String(groups)
                        + " packed feature group(s), and the boosting family gives a rank whole groups")
        return String("")
    if owner == "AgglomerativeClustering":
        # 4c: AgglomerativeClustering's distance rows are split on its single-linkage solver route only
        var linkage = _named_text(lane.keys, lane.values, String("linkage"))
        if linkage != "single":
            var shown = String("'ward' (the default)")
            if linkage.byte_length() > 0:
                shown = linkage.copy()
            return (String("row 4c: the lane's AgglomerativeClustering has linkage ") + shown
                    + ", the tree route, which has one device; the distance rows are split on the single-linkage "
                    + "route")
        return String("")
    if owner == "UMAP":
        # 4d: a transform of the rows the state was fitted on answers the stored embedding: no neighbor search runs
        var tx = _call_array(lane, String("transform"), String("X"))
        if tx.found and (not fit_x.found or _same_rows(fit_x.array, tx.array)):
            return String("row 4d: the lane transforms the rows its UMAP was fitted on, which answers the stored "
                          + "embedding: no neighbor search runs, so there are no rows to split")
        return String("")
    return String("")


struct _Found(Copyable, Movable):
    """An array a lane names (`found` False: none)."""
    var found: Bool
    var array: VerifyArray

    def __init__(out self, found: Bool, var array: VerifyArray):
        self.found = found
        self.array = array^


def _call_array(lane: VerifyLane, method: String, key: String) -> _Found:
    """The array `key` of the lane's first call of `method` (its calls form), else of its own fit arrays when
    `method` is "fit", else of the lane's arrays when the lane's own call is `method`; not found otherwise. Once per
    lane run, a few compares."""
    for c in range(len(lane.calls)):  # small-loop(the lane's calls: a dozen)
        if lane.calls[c].method == method:
            var k = _array_named(lane.calls[c].arrays, key)
            if k >= 0:
                return _Found(True, lane.calls[c].arrays[k].copy())
    if method == "fit":
        var f = _array_named(lane.fit_arrays, key)
        if f >= 0:
            return _Found(True, lane.fit_arrays[f].copy())
    if lane.call_method == method:
        var a = _array_named(lane.arrays, key)
        if a >= 0:
            return _Found(True, lane.arrays[a].copy())
    return _Found(False, VerifyArray(String(""), 0, List[Int64](), List[UInt8]()))


def _first_device(keys: List[String], values: List[SchemaValue]) -> Int:
    """The first device of the first `devices` value among `keys` / `values`, -1 when none."""
    for k in range(min(len(keys), len(values))):  # small-loop(one call's values: a handful)
        if keys[k] == "devices":
            if len(values[k].exact) > 0:
                return Int(values[k].exact[0])
            if len(values[k].numbers) > 0:
                return Int(values[k].numbers[0])
    return -1


def verify_lane_device(lane: VerifyLane) -> Int:
    """The device the lane names first (its one device: every verify lane names one), -1 when it names no `devices`
    value."""
    var d = _first_device(lane.keys, lane.values)
    if d < 0:
        d = _first_device(lane.fit_keys, lane.fit_values)
    if d < 0:
        d = _first_device(lane.call_keys, lane.call_values)
    for m in range(len(lane.makes)):  # small-loop(the lane's makes: a few)
        if d < 0:
            d = _first_device(lane.makes[m].keys, lane.makes[m].values)
    for c in range(len(lane.calls)):  # small-loop(the lane's calls: a dozen)
        if d < 0:
            d = _first_device(lane.calls[c].keys, lane.calls[c].values)
    return d

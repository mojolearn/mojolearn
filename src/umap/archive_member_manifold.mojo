# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILE OF THE UMAP MEMBER (lane AUDIT-P3-S1, 2026-12-06; was refused in words by lane P3-S1:
docs/plans/C_LIBRARY_PASS3_SPEC.md section 6): `mojolearn-umap-2`. SAVE through the ONE writer Python's save calls
(core/native_archive_writer.mojo `native_archive_umap_members`), LOAD through the ONE reader Python's load calls
(core/native_archive_reader.mojo `native_archive_umap_plan`) into core/archive_member_common.mojo `ArchiveLoad`.

THE TWO MAPS, each the composition of two the Python package already makes:
  state -> file   the Python fit's fields from the member (bindings/member_manifold_boundary_door.mojo
                  `manifold_member_pack` :311-330: `_transform_training` / `_transform_embedding` the two blocks,
                  `_transform_config` the NEW words 1 .. 15 with the exact words 30 .. 32 (`_config_tuple` :277-291),
                  `_transform_mode` the mode word), then the Python save's members (bindings/archive_schema_native_door.mojo
                  `_typed_save_umap` :2286-2322: extras = config 11 .. 14, meta = config 0, 1, 2, 7, 10 + [n_epochs is
                  None, input_copied_], controls = config 3, 4, 5, 6, 8, 9 as float32)
  file -> state   the Python load's fields (bindings/host_archive_native_door.mojo `host_archive_umap` :1223-1301), then
                  the Python package's import of them (`manifold_member_state` :333-370: the rows, then the embedding
                  with MEMBER_IMPORT_DONE)

The member (core/manifold_member.mojo): NEW words [1] n_neighbors .. [11] negative_sample_rate, [12] metric code,
[13] p, [14] a, [15] b, [19] the mode word, [20] init code, [30 .. 32] the exact n_neighbors, n_epochs, seed; blocks
FAMILY the training rows float32 n x d, FAMILY + 1 the embedding float32 n x n_components; FAMILY + 3 THE GRAPH
RECORD float64 1 x 5 and FAMILY + 4 its target float32 n x dims, or a supplied graph's graph_ as FAMILY + 5 .. + 7.

Once per save or load; nothing per row (the blocks are views in place, the import copies each once). Python-free.
"""
from std.memory import bitcast
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_umap_plan, ARCHIVE_UMAP_HAVE_A, ARCHIVE_UMAP_HAVE_B,
    ARCHIVE_UMAP_MINKOWSKI_KWDS, ARCHIVE_UMAP_INIT_ARRAY, ARCHIVE_UMAP_TRAINING, ARCHIVE_UMAP_EMBEDDING,
)
from core.native_archive_writer import native_archive_umap_members
from core.native_archive_writer import archive_add_named  # audit w530-t16a: the graph members at their names' place
from core.native_archive_writer import archive_f64_words
from core.native_archive_reader import archive_exact, archive_f64, archive_has
from core.native_archive_reader import (
    ARCHIVE_UMAP_GRAPH, ARCHIVE_UMAP_GRAPH_TARGET, ARCHIVE_UMAP_GRAPH_INDPTR, ARCHIVE_UMAP_GRAPH_INDICES,
    ARCHIVE_UMAP_GRAPH_DATA,
)
from core.native_archive_write import NativeArchiveMember, archive_string
from core.abi.abi_core import MemberPlan, MemberMatrix, MEMBER_BLOCK_FAMILY
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE
from umap.output_metric_words import (
    OM_COUNT, OM_MAHALANOBIS, om_keyword, om_name, om_scalar_keyword, om_values_count,
)
from core.archive_member_common import (
    ArchiveLoad, archive_block, archive_view_member, archive_named_value, archive_word, archive_word_int,
    archive_word_bits, archive_is_fast, archive_fitted, archive_c_refusal, archive_saved_text, archive_block_of,
    archive_mode_of_plan, archive_value_int, archive_value_float, archive_value_text, archive_value_none,
    archive_enum_table, archive_c_ancestry, archive_value_bool, ARCHIVE_C_WHERE,
)

comptime _ROWS = MEMBER_BLOCK_FAMILY
comptime _EMBEDDING = MEMBER_BLOCK_FAMILY + 1
# audit w530-t16a (`mojolearn-umap-2`): umap/manifold_member.mojo MF_BLOCK_GRAPH (THE GRAPH RECORD, float64 1 x 5),
# MF_BLOCK_GRAPH_TARGET (its target, float32 n x dims) and `graph_`'s three CSR blocks MF_BLOCK_GRAPH_INDPTR .. _DATA
comptime _GRAPH = MEMBER_BLOCK_FAMILY + 3
comptime _GRAPH_TARGET = MEMBER_BLOCK_FAMILY + 4
comptime _GRAPH_INDPTR = MEMBER_BLOCK_FAMILY + 5
comptime _GRAPH_INDICES = MEMBER_BLOCK_FAMILY + 6
comptime _GRAPH_DATA = MEMBER_BLOCK_FAMILY + 7
# umap/manifold_member.mojo MF_BLOCK_RAD_ORIG and MF_BLOCK_RAD_EMB (float32 1 x n), and MF_DENS_WORD, the first of the
# five density words of a state's NEW words (densmap, dens_lambda, dens_frac, dens_var_shift, output_dens)
comptime _RAD_ORIG = MEMBER_BLOCK_FAMILY + 13
comptime _RAD_EMB = MEMBER_BLOCK_FAMILY + 14
comptime _DENS_WORD = 62
#: the first word of the file's `density` member: a file of a later layout of it is refused by number
comptime _DENSITY_VERSION = Float64(1.0)
# umap/manifold_member.mojo MF_OUTPUT_METRIC_WORD and MF_OUTPUT_COUNT_WORD (the values after it, when the metric has any)
comptime _OUTPUT_WORD = 67
comptime _OUTPUT_COUNT = 76
#: umap/manifold_member.mojo MF_RECURSIVE_WORD: the ratio, 'fuzzy_union', coarsen_on_layout_weights
comptime _RECURSIVE = 73
#: umap/manifold_member.mojo MF_UNIQUE_WORD, MF_BLOCK_INVERSE and MF_BLOCK_EMBEDDING_DISTINCT
comptime _UNIQUE = 72
comptime _INVERSE = MEMBER_BLOCK_FAMILY + 15
comptime _EMBEDDING_DISTINCT = MEMBER_BLOCK_FAMILY + 16
#: umap/manifold_member.mojo MF_CUT_WORD (0: None)
comptime _CUT = 71
#: umap/manifold_member.mojo MF_TRANSFORM_SEED_WORD, and the seed no file states (umap-learn's default; lane w1289c)
comptime _TRANSFORM_SEED = 70
comptime _TRANSFORM_SEED_DEFAULT = 42
#: the first word of the file's `output_space` member, as `density`'s
comptime _OUTPUT_VERSION = Float64(1.0)
comptime _F64View = MutPointer[Float64, MutUntrackedOrigin]


def _one_table(var table: List[String]) -> List[List[String]]:
    var tables = List[List[String]]()
    tables.append(table^)
    return tables^


def archive_save_umap(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """UMAP.save's members from a fitted C state (`_typed_save_umap`, in its order): embedding, init (the init name,
    or 'array'), metric (as given), numeric_mode (the fit's mode text), training; extras, meta, controls."""
    archive_fitted(plan, state, String("ValueError: UMAP save requires a successful fit"))
    var est = record.name.copy()
    var training = archive_block(plan, state, _ROWS, est)
    # (unique=True over rows with equals: the file holds the distinct rows, their coordinates and `unique_inverse`)
    var inverse = MemberMatrix()
    if archive_word(record, _UNIQUE) != 0.0:
        inverse = _held_block(plan, state, _INVERSE, est)
    var embedding = archive_block(plan, state, _EMBEDDING_DISTINCT if inverse.rows > 0 else _EMBEDDING, est)
    var init = archive_named_value(record, String("init"))
    var start = init.text.copy() if init.kind == SCHEMA_VALUE_TEXT else String("array")
    var metric = archive_named_value(record, String("metric"))
    if metric.kind != SCHEMA_VALUE_TEXT:
        raise Error("ValueError: mojolearn UMAP.save: metric holds a value whose saved text the format does not give")
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_view_member(String("embedding"), embedding, [embedding.rows, embedding.cols]))
    admitted.append(archive_string(String("init"), start))
    admitted.append(archive_string(String("metric"), metric.text))
    admitted.append(archive_string(String("numeric_mode"),
                                   String("fast") if archive_is_fast(plan) else String("identical")))
    admitted.append(archive_view_member(String("training"), training, [training.rows, training.cols]))
    # config words 11 .. 14 (NEW 12 .. 15: the metric code, p, a, b) as Python floats
    var extras: List[Float64] = [archive_word(record, 12), archive_word(record, 13), archive_word(record, 14),
                                 archive_word(record, 15)]
    # config words 0, 1, 2, 7, 10: n_neighbors, n_components, n_epochs, the seed (their exact words 30 .. 32) and
    # negative_sample_rate; then n_epochs is None, then input_copied_ (False: a member fit reads the caller's view,
    # `manifold_member_pack` :325; a C state never copies X)
    var epochs_none = archive_named_value(record, String("n_epochs")).kind == SCHEMA_VALUE_NONE
    var meta: List[Int] = [archive_word_bits(record, 30), archive_word_int(record, 2), archive_word_bits(record, 31),
                           archive_word_bits(record, 32), archive_word_int(record, 11), 1 if epochs_none else 0, 0]
    # config words 3, 4, 5, 6, 8, 9 (NEW 4, 5, 6, 7, 9, 10): min_dist, spread, set_op_mix_ratio, local_connectivity,
    # learning_rate, repulsion_strength (written as float32 by the writer)
    var controls: List[Float64] = [archive_word(record, 4), archive_word(record, 5), archive_word(record, 6),
                                   archive_word(record, 7), archive_word(record, 9), archive_word(record, 10)]
    # `mojolearn-umap-2` (audit w530-t16a): what graph_ and the graph's _knn_indices, _knn_dists, _sigmas and _rhos are
    # built from, so a loaded model answers them as the fitted one did: THE GRAPH RECORD (five float64 words) and its
    # target (float32 codes n x 1 or an l2 target n x dims) when the state keeps one, else a supplied graph's graph_
    # itself (its three CSR blocks); a state with neither (a fold fit, a door fit that keeps no record) saves none.
    # No graph is built here: the record is five words, a supplied graph_ is already held.
    var graph_record = _held_block(plan, state, _GRAPH, est)
    if graph_record.rows > 0:
        var kind = _F64View(unsafe_from_address=graph_record.data)[unsafe_offset=1]
        var target = MemberMatrix()
        if kind != 0.0:
            target = _held_block(plan, state, _GRAPH_TARGET, est)
        if kind == 0.0 or target.rows > 0:
            # (the members stay in name order: each placed at its name's place)
            archive_add_named(admitted, archive_view_member(String("graph"), graph_record, [5]))
            if target.rows > 0:
                archive_add_named(admitted, archive_view_member(String("graph_target"), target,
                                                                [target.rows, target.cols]))
    else:
        var indptr = _held_block(plan, state, _GRAPH_INDPTR, est)
        if indptr.rows > 0:
            var indices = archive_block(plan, state, _GRAPH_INDICES, est)
            var data = archive_block(plan, state, _GRAPH_DATA, est)
            archive_add_named(admitted, archive_view_member(String("graph_data"), data, [data.rows * data.cols]))
            archive_add_named(admitted, archive_view_member(String("graph_indices"), indices,
                                                            [indices.rows * indices.cols]))
            archive_add_named(admitted, archive_view_member(String("graph_indptr"), indptr,
                                                            [indptr.rows * indptr.cols]))
    # THE DENSITY SETTINGS AND THE RADII, only for a model with densmap or output_dens (any other file is what it was):
    # `density` <f8 (6): the member's version word, then NEW words 62 .. 66; `rad_orig` and `rad_emb` <f4 (n each)
    # when the fit computed them
    var rad_orig = _held_block(plan, state, _RAD_ORIG, est)
    if archive_word(record, _DENS_WORD) != 0.0 or archive_word(record, _DENS_WORD + 4) != 0.0 or rad_orig.rows > 0:
        var density: List[Float64] = [_DENSITY_VERSION, archive_word(record, _DENS_WORD),
                                      archive_word(record, _DENS_WORD + 1), archive_word(record, _DENS_WORD + 2),
                                      archive_word(record, _DENS_WORD + 3), archive_word(record, _DENS_WORD + 4)]
        archive_add_named(admitted, archive_f64_words("density", density))
        if rad_orig.rows > 0:
            var rad_emb = archive_block(plan, state, _RAD_EMB, est)
            archive_add_named(admitted, archive_view_member(String("rad_orig"), rad_orig, [rad_orig.cols]))
            archive_add_named(admitted, archive_view_member(String("rad_emb"), rad_emb, [rad_emb.cols]))
    # THE OUTPUT METRIC, only for a model whose embedding space is not euclidean (any other file is what it was):
    # `output_space` <f8: the member's version word, the metric's code, its argument (NEW words 67, 68), then its values
    if archive_word(record, _OUTPUT_WORD) != 0.0:
        var space: List[Float64] = [_OUTPUT_VERSION, archive_word(record, _OUTPUT_WORD),
                                    archive_word(record, _OUTPUT_WORD + 1)]
        if len(record.words) > _OUTPUT_COUNT:
            for k in range(archive_word_int(record, _OUTPUT_COUNT)):  # small-loop(the metric's own values, a save)
                space.append(archive_word(record, _OUTPUT_COUNT + 1 + k))
        archive_add_named(admitted, archive_f64_words("output_space", space))
    # transform_seed, only when it is not the default: `transform_seed` <f8 (1), the word as it is packed (exact int64 bits)
    if archive_word_bits(record, _TRANSFORM_SEED) != _TRANSFORM_SEED_DEFAULT:
        var seed: List[Float64] = [archive_word(record, _TRANSFORM_SEED)]
        archive_add_named(admitted, archive_f64_words("transform_seed", seed))
    # unique, only when it is True: `unique` <f8 (1), and `unique_inverse` <i4 (n), each row's distinct row, when rows were equal
    if archive_word(record, _UNIQUE) != 0.0:
        var one: List[Float64] = [1.0]
        archive_add_named(admitted, archive_f64_words("unique", one))
        if inverse.rows > 0:
            archive_add_named(admitted, archive_view_member(String("unique_inverse"), inverse, [inverse.cols]))
    # THE METRIC'S OWN NUMBERS, only for a seuclidean or mahalanobis metric that was given them: `metric_values` <f8
    var tail = _OUTPUT_COUNT + 1
    if len(record.words) > _OUTPUT_COUNT:
        tail += archive_word_int(record, _OUTPUT_COUNT)
    if len(record.words) > tail:
        var numbers = List[Float64]()
        for k in range(archive_word_int(record, tail)):  # small-loop(the metric's own values, a save)
            numbers.append(archive_word(record, tail + 1 + k))
        if len(numbers) > 0:
            archive_add_named(admitted, archive_f64_words("metric_values", numbers))
        tail += 1 + len(numbers)
    # precomputed_knn, when given: `precomputed_knn` <f8: its rows, its columns, the row numbers, the distances
    if len(record.words) > tail + 1:
        var knn = List[Float64](capacity=len(record.words) - tail)
        for k in range(tail, len(record.words)):  # small-loop(the given k-NN's words, a save)
            knn.append(archive_word(record, k))
        archive_add_named(admitted, archive_f64_words("precomputed_knn", knn))
    # disconnection_distance, only when it is not None: `disconnection_distance` <f8 (1)
    if archive_word(record, _CUT) != 0.0:
        var cut: List[Float64] = [archive_word(record, _CUT)]
        archive_add_named(admitted, archive_f64_words("disconnection_distance", cut))
    # init='recursive''s settings, for that start alone: `recursive` <f8 (3), the words as they are packed
    if start == "recursive":
        var levels: List[Float64] = [archive_word(record, _RECURSIVE), archive_word(record, _RECURSIVE + 1),
                                     archive_word(record, _RECURSIVE + 2)]
        archive_add_named(admitted, archive_f64_words("recursive", levels))
    return native_archive_umap_members(admitted^, est, extras, meta, controls)


def _load_output(members: List[NativeArchiveDecoded], components: Int, mut load: ArchiveLoad) raises:
    """The output metric out of a file that holds one (`archive_save_umap`): the two constructor values, checked by
    the construction; an array keyword as the flat dict that names its elements ('sigma.0', 'vinv.0.1':
    umap/manifold_schema.mojo THE FORMS). A file without the member (every euclidean model) sets nothing. Once per
    load."""
    if not archive_has(members, "output_space"):
        return
    ref space = members[archive_exact(members, "output_space", "<f8")]
    var count = space.layout.count
    var code = Int(archive_f64(space, 1)) if count >= 3 else -1
    if (code <= 0 or code >= OM_COUNT or archive_f64(space, 0) != _OUTPUT_VERSION
            or count != 3 + om_values_count(code, components)):
        raise Error("ValueError: " + String(ARCHIVE_C_WHERE) + " holds an output metric of another layout ("
            + String(count) + " words)")
    load.put(String("output_metric"), archive_value_text(om_name(code)))
    var keys = List[String]()
    var numbers = List[Float64]()
    var scalar_key = om_scalar_keyword(code)
    if scalar_key.byte_length() > 0:
        keys.append(scalar_key.copy())
        numbers.append(archive_f64(space, 2))
    var array_key = om_keyword(code)
    for k in range(count - 3):  # small-loop(the metric's own values, once per load)
        if code == OM_MAHALANOBIS:
            keys.append(array_key + "." + String(k // components) + "." + String(k % components))
        else:
            keys.append(array_key + "." + String(k))
        numbers.append(archive_f64(space, 3 + k))
    if len(keys) > 0:
        load.put(String("output_metric_kwds"), SchemaValue(SCHEMA_VALUE_DICT, numbers^, 0, keys^))


def _held_block(plan: MemberPlan, state: Int, block: Int, est: String) -> MemberMatrix:
    """Block `block` of the state when it holds it, else an empty view (the member refuses a block the state does
    not keep: a state without a graph record, or a record without a target)."""
    try:
        return archive_block(plan, state, block, est)
    except:
        return MemberMatrix()


def _load_density(members: List[NativeArchiveDecoded], n: Int, mut load: ArchiveLoad) raises:
    """The density settings and the radii out of a file that holds them (`archive_save_umap`): the five constructor
    values, whose ranges the construction checks, and the two radii as blocks, imported after the rows and the graph
    (whose imports drop them) and before the embedding, which completes the state. A file without `density` (every
    model fitted without densmap or output_dens, and every file written before the member existed) sets nothing: the
    two parameters keep their defaults. Once per load."""
    var orig_held = archive_has(members, "rad_orig")
    if orig_held != archive_has(members, "rad_emb"):
        raise Error("ValueError: " + String(ARCHIVE_C_WHERE) + " holds one of rad_orig and rad_emb without the other")
    if not archive_has(members, "density"):
        if orig_held:
            raise Error("ValueError: " + String(ARCHIVE_C_WHERE) + " holds the radii without its density settings")
        return
    ref density = members[archive_exact(members, "density", "<f8")]
    if density.layout.count != 6 or archive_f64(density, 0) != _DENSITY_VERSION:
        raise Error("ValueError: " + String(ARCHIVE_C_WHERE) + " holds density settings of another layout ("
            + String(density.layout.count) + " words); this library reads 6 words of layout 1")
    load.put(String("densmap"), archive_value_bool(archive_f64(density, 1) != 0.0))
    load.put(String("dens_lambda"), archive_value_float(archive_f64(density, 2)))
    load.put(String("dens_frac"), archive_value_float(archive_f64(density, 3)))
    load.put(String("dens_var_shift"), archive_value_float(archive_f64(density, 4)))
    load.put(String("output_dens"), archive_value_bool(archive_f64(density, 5) != 0.0))
    if orig_held:
        # (`archive_block_of` refuses a member of other than n values)
        load.block(archive_block_of(_RAD_ORIG, members[archive_exact(members, "rad_orig", "<f4")], 1, n))
        load.block(archive_block_of(_RAD_EMB, members[archive_exact(members, "rad_emb", "<f4")], 1, n))


def archive_load_umap(members: List[NativeArchiveDecoded], index: Int) raises -> ArchiveLoad:
    """UMAP.load through C: the reader's checks in Python's order (the metric table is the schema's spellings, the
    one the Python door connects), the constructor's values as the Python load publishes them, then the training
    rows and the embedding. A minkowski file's p other than 2 comes back as metric_kwds."""
    var metric_names = List[String]()
    var metric_codes = List[Int]()
    archive_enum_table(index, String("metric"), metric_names, metric_codes)
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_umap_plan(members, False, 0, metric_names, metric_codes, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, _one_table(metric_names^)))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    ref w = plan.ints
    var automatic_epochs = w[5] != 0
    if (plan.flags & ARCHIVE_UMAP_MINKOWSKI_KWDS) != 0 and plan.reals[10] != 2.0:
        # metric_kwds={'p': p} (umap/manifold_schema.mojo `umap_metric_kwds_hook` takes it: lane w1039; the load refused
        # every p but 2 in the words of a construction that took no metric_kwds)
        var power: List[Float64] = [plan.reals[10]]
        var power_key: List[String] = [String("p")]
        load.put(String("metric_kwds"), SchemaValue(SCHEMA_VALUE_DICT, power^, 0, power_key^))
    load.put(String("n_neighbors"), archive_value_int(w[0]))
    load.put(String("n_components"), archive_value_int(w[1]))
    load.put(String("min_dist"), archive_value_float(plan.reals[0]))
    load.put(String("spread"), archive_value_float(plan.reals[1]))
    load.put(String("n_epochs"), archive_value_none() if automatic_epochs else archive_value_int(w[2]))
    load.put(String("random_state"), archive_value_int(w[3]))
    load.put(String("set_op_mix_ratio"), archive_value_float(plan.reals[2]))
    load.put(String("local_connectivity"), archive_value_float(plan.reals[3]))
    load.put(String("metric"), archive_value_text(archive_saved_text(members, String("metric"))))
    # a saved init 'array' is published as 'spectral' (the reader's ARCHIVE_UMAP_INIT_ARRAY)
    if (plan.flags & ARCHIVE_UMAP_INIT_ARRAY) != 0:
        load.put(String("init"), archive_value_text(String("spectral")))
    else:
        load.put(String("init"), archive_value_text(archive_saved_text(members, String("init"))))
    load.put(String("learning_rate"), archive_value_float(plan.reals[4]))
    load.put(String("repulsion_strength"), archive_value_float(plan.reals[5]))
    load.put(String("negative_sample_rate"), archive_value_int(w[4]))
    var have_a = (plan.flags & ARCHIVE_UMAP_HAVE_A) != 0
    var have_b = (plan.flags & ARCHIVE_UMAP_HAVE_B) != 0
    load.put(String("a"), archive_value_float(plan.reals[8]) if have_a else archive_value_none())
    load.put(String("b"), archive_value_float(plan.reals[9]) if have_b else archive_value_none())
    ref training = members[plan.blocks[ARCHIVE_UMAP_TRAINING]]
    ref embedding = members[plan.blocks[ARCHIVE_UMAP_EMBEDDING]]
    # the reader checked both are rank 2, the embedding n x n_components (`native_archive_umap_plan` :2007-2011)
    var n = training.layout.shape[0]
    var d = training.layout.shape[1]
    load.block(archive_block_of(_ROWS, training, n, d))
    # audit w530-t16a (`mojolearn-umap-2`): after the rows (whose import drops every graph word), THE GRAPH RECORD and
    # its target, or a supplied graph's graph_ (umap/manifold_member.mojo `_import_graph`); the embedding completes
    ref gb = plan.blocks
    var record_held = gb[ARCHIVE_UMAP_GRAPH] >= 0
    var csr_held = gb[ARCHIVE_UMAP_GRAPH_INDPTR] >= 0
    if record_held:
        load.block(archive_block_of(_GRAPH, members[gb[ARCHIVE_UMAP_GRAPH]], 1, 5))
        if gb[ARCHIVE_UMAP_GRAPH_TARGET] >= 0:
            ref target = members[gb[ARCHIVE_UMAP_GRAPH_TARGET]]
            load.block(archive_block_of(_GRAPH_TARGET, target, n, target.layout.shape[1]))
    elif csr_held:
        ref indptr = members[gb[ARCHIVE_UMAP_GRAPH_INDPTR]]
        ref indices = members[gb[ARCHIVE_UMAP_GRAPH_INDICES]]
        ref data = members[gb[ARCHIVE_UMAP_GRAPH_DATA]]
        load.block(archive_block_of(_GRAPH_INDPTR, indptr, 1, n + 1))
        load.block(archive_block_of(_GRAPH_INDICES, indices, 1, indices.layout.count))
        load.block(archive_block_of(_GRAPH_DATA, data, 1, data.layout.count))
    # (before the radii, which such a file holds a row of the caller's each)
    var whole = n
    if archive_has(members, "unique"):
        load.put(String("unique"), archive_value_bool(True))
        if archive_has(members, "unique_inverse"):
            ref inverse = members[archive_exact(members, "unique_inverse", "<i4")]
            whole = inverse.layout.count
            load.block(archive_block_of(_INVERSE, inverse, 1, whole))
    _load_density(members, whole, load)
    _load_output(members, w[1], load)
    if archive_has(members, "transform_seed"):
        ref held = members[archive_exact(members, "transform_seed", "<f8")]
        if held.layout.count != 1:
            raise Error("ValueError: " + String(ARCHIVE_C_WHERE) + " holds a transform_seed of another layout")
        load.put(String("transform_seed"), archive_value_int(Int(bitcast[DType.int64](archive_f64(held, 0)))))
    if archive_has(members, "metric_values"):
        # (the construction checks them; a mahalanobis matrix comes back element by element, as `_load_output`'s)
        ref numbers = members[archive_exact(members, "metric_values", "<f8")]
        var held = numbers.layout.count
        var matrix = archive_saved_text(members, String("metric")) == "mahalanobis"
        var side = 1
        while matrix and side * side < held:  # small-loop(the matrix's side)
            side += 1
        var keys = List[String]()
        var values = List[Float64]()
        for k in range(held):  # small-loop(the metric's own values, once per load)
            keys.append("vinv." + String(k // side) + "." + String(k % side) if matrix else "sigma." + String(k))
            values.append(archive_f64(numbers, k))
        load.put(String("metric_kwds"), SchemaValue(SCHEMA_VALUE_DICT, values^, 0, keys^))
    if archive_has(members, "precomputed_knn"):
        # (the row numbers above the distances, one matrix: umap/manifold_schema.mojo `umap_precomputed_knn_hook`)
        ref knn = members[archive_exact(members, "precomputed_knn", "<f8")]
        var held = knn.layout.count
        var knn_cols = Int(archive_f64(knn, 1)) if held > 2 else 0
        if knn_cols < 1 or 2 * n * knn_cols != held - 2:
            raise Error("ValueError: " + String(ARCHIVE_C_WHERE) + " holds a precomputed_knn of another layout")
        var both = List[Float64](capacity=held)
        for k in range(2, held):  # small-loop(the given k-NN's words, once per load)
            both.append(archive_f64(knn, k))
        load.put(String("precomputed_knn"), SchemaValue(SCHEMA_VALUE_ARRAY, both^, knn_cols, List[String]()))
    if archive_has(members, "disconnection_distance"):
        ref given = members[archive_exact(members, "disconnection_distance", "<f8")]
        if given.layout.count != 1:
            raise Error("ValueError: " + String(ARCHIVE_C_WHERE) + " holds a disconnection_distance of another layout")
        load.put(String("disconnection_distance"), archive_value_float(archive_f64(given, 0)))
    if archive_has(members, "recursive"):
        ref levels = members[archive_exact(members, "recursive", "<f8")]
        if levels.layout.count != 3:
            raise Error("ValueError: " + String(ARCHIVE_C_WHERE) + " holds settings of init='recursive' of another layout")
        load.put(String("recursive_coarsening_ratio"), archive_value_int(Int(archive_f64(levels, 0))))
        load.put(String("coarse_layout_weights"), archive_value_text(
            String("fuzzy_union") if archive_f64(levels, 1) != 0.0 else String("transition")))
        load.put(String("coarsen_on_layout_weights"), archive_value_bool(archive_f64(levels, 2) != 0.0))
    load.block(archive_block_of(_EMBEDDING, embedding, n, w[1]))
    # the Python load sets no a_ / b_ (`host_archive_umap` sets the parameters a and b, not the fitted curve):
    # refused in its words after the load, never the placeholder zeros the import leaves in the curve words
    load.not_held(String("a_"))
    load.not_held(String("b_"))
    # the file of a state that keeps a graph record holds it (audit w530-t16a), and the loaded model builds graph_ and
    # the graph's k-NN, sigmas and rhos (lane w530-t16) from the saved rows on the first read, as the fitted one did; a
    # state without one (a fold fit, an imported embedding) saves none, so its loaded model has none of the five. A
    # supplied graph's graph_ comes back whole; the four were never held by such a state (umap-learn sets them only
    # after its own search).
    if not record_held and not csr_held:
        load.not_held(String("graph_"))
    if not record_held:
        load.not_held(String("_knn_indices"))
        load.not_held(String("_knn_dists"))
        load.not_held(String("_sigmas"))
        load.not_held(String("_rhos"))
    load.fitted_shape(d, w[1], 0)
    return load^

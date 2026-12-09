# SPDX-License-Identifier: Apache-2.0
"""THE ROUTES OF THE PREP (35) AND SELECT (36) MEMBER FAMILIES ON THIS LIBRARY'S COLUMN (lane fam2-f, family wave
pass 2, 2026-12-06): RobustScaler, MaxAbsScaler, the stateless, encoder, count-data and label classes (Prep) and
VarianceThreshold, SelectKBest (Select), on the CPU column and on every GPU vendor, in `identical` and `fast`.

Two entry points with exactly the meaning of core/member_route_resolve.mojo `member_route_serves` /
`member_route` (the resolver dispatches to them for these two families), and the route WORDS the members read from
their NEW words (`fam2f_route_words`, called once per construction by name, core/member_host_door.mojo
`member_host_new_named`, after the schema packed the words and before NEW).

THE ROUTE (one row, both families, the Python door's: bindings/member_prep_route_unpack.mojo `prep_route_admit`,
`prep_route_flags`): `second` the x_prep program transport, `has_second`, the device of the vendor, the library's
mode and vendor words, `flags` the PREP_ROUTE_* words of the transport the column has; no `entry` (the members read
`second` and `flags` only: core/prep_member.mojo, core/select_member.mojo).

  column     transport (Python-free, named directly)              flags (what the Python image exports)
  CPU        x_prep/transport_host.mojo x_prep_transport_host_v1  0: bindings/_mojolearn_x_prep_host.mojo exports
                                                                     none of x_prep_run_out / _scratch / _ranges /
                                                                     dev_put (py2mojo_host_members.mojo:11 likewise)
  GPU (any)  x_prep/transport_device.mojo                         OUT | SCRATCH | RANGES | DEV_PUT | TAKE_ROWS
             x_prep_transport_device_v1                           (bindings/_mojolearn_x_prep.mojo:367-379 exports
                                                                     them on every GPU image), and for Prep
                                                                     MAXABS_DIRECT where PREP3_MAXABS (the image's
                                                                     x_prep_maxabs_fit_direct, :380; read by the
                                                                     MaxAbsScaler fit only, core/prep_member.mojo:1716)

The member entries: core/prep_member.mojo `prep_member_v2`, core/select_member.mojo `select_member_v2` (the same
source the Python images publish or compile in: bindings/member_prep_route_unpack.mojo `prep_member_local`). Every
vendor has the transport (bindings/merged_groups.json: `_mojolearn_x_prep` in the fast and identical GPU groups and
in darwin_metal1): no vendor is refused. `fast`: a fast library compiles the same transport and members in fast
mode (the FAST_PASS_CLASSICAL rows are compile-time relaxations inside them); an identical library answers `fast`
with its identical kernels (core/member_route_rule.mojo). Nothing here substitutes a CPU route for a GPU one.

THE ROUTE WORDS (schema `route_words`, spec C20): the NEW words the Python door fills from the image it selected
(its `x_prep_*` probes) and from three process switches. A C library IS one image: each word is computed here from
the same compile-time switches the image's probe returns, for this library's column and mode, so a C fit packs what
a Python fit on the same column packs (the same bits). Per word, its Python source:

  R3        xprep_r3("work")                         every door (core/x_prep_native_owner_run.mojo:16; env, once)
  IDN_FAM   x_prep_idn_fam on an identical image      bindings/prep_stateless_words_unpack.mojo:61 `_fam`;
            (0 on fast)                              the bits of bindings/_mojolearn_x_prep{,_host}.mojo
                                                     `idn_fam_binding` (checks/native_tests/py2mojo_host_members.mojo
                                                     `host_idn_fam`: the same formula)
  C08       x_prep_c08_routes on an identical image   bindings/prep_encode_cats_unpack.mojo:96 `_c08_route`; published
                                                     with idn_fam (same condition), value Int(C08_TARGET_CODES)
  PT        x_prep_ptimpute_flags on a fast image     bindings/prep_stateless_words_unpack.mojo:68 `_pt_flags`; GPU
                                                     image only (bindings/_mojolearn_x_prep.mojo:409), PTIMPUTE_FLAGS
  HOST      x_prep_host_column present               the host image only (bindings/_mojolearn_x_prep_host.mojo:158)
  QSELECT   MOJOLEARN_X_PREP_FAST_QSELECT == "1"      bindings/robust_native_unpack.mojo:149, prep_encode_words_unpack
            and fast and not HOST and vendor metal   .mojo:87 (the env read once, bindings/mojolearn/_prep_common.py:141)
  FUSED     x_prep_spline_fused (fast, Apple GPU)     bindings/prep_encode_words_unpack.mojo:244; published under
                                                     SPLINE_FAST_FUSED (bindings/_mojolearn_x_prep.mojo:214, :388)
  CATROUTE  `_encoder_route`: x_prep_fast_unique and  bindings/member_prep_route_unpack.mojo:916; X_PREP_FAST_UNIQUE
            x_prep_cls2_cat on a fast image          (bindings/_mojolearn_x_prep.mojo:201), CAT_CLS2_PACK / _PRESENT
                                                     (:227, :403); the label words: prep_labels_native_door.mojo:749
  TSCRATCH  x_prep_target_scratch on a fast image     bindings/prep_target_unpack.mojo:33; published under fast, Apple,
                                                     not MOJOLEARN_TARGET_SCRATCH_OFF (bindings/_mojolearn_x_prep.mojo:397)
  MIWORK    MOJOLEARN_MI_WORK == "1" and fast         bindings/member_select_route_unpack.mojo:126 (the env read once,
                                                     bindings/mojolearn/_prep_encode.py:1571)

Every image word and switch is read from ONE body, x_prep/image_words.mojo (audit lane afam2-f: X_PREP_FAST_UNIQUE,
SPLINE_FAST_FUSED, X_PREP_TARGET_SCRATCH, the x_prep_idn_fam / x_prep_c08_routes / x_prep_cls2_cat words and their
publication condition), which the Python images are to import in place of their own copies (the Python pass; until
then bindings/_mojolearn_x_prep{,_host}.mojo hold equal copies); PTIMPUTE_FLAGS and PREP3_MAXABS are their x_prep
modules' own. This file adds only WHICH column publishes a word (the GPU image alone for the fast-only probes and
the PT flags) and the doors' mode gates (`_fam`: identical only; `_pt_flags`, `_cls2_cat`, `_fast_unique`: fast
only).

COST: the route is resolved once per member construction (C) and per C call (`_plan`), as `member_route`: a few
word writes and compile-time constants, nothing looked up or allocated, no loop. The route words: once per
construction by name, at most six word writes; the three env switches are read once per process (core/env_int_once
slots). Serial by nature: metadata only.
"""
from core.device_route import DeviceRoute, VENDOR_METAL
from core.entry_table import EntryRef, entry_ref_word
from core.env_int_once import env_is_once
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT, MEMBER_FAMILY_COUNT, member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal, member_route_column_name,
)
from core.member_route_rows import member_route_row_device
from x_prep.prep_x_record import (
    PREP_ROUTE_OUT, PREP_ROUTE_SCRATCH, PREP_ROUTE_RANGES, PREP_ROUTE_DEV_PUT, PREP_ROUTE_TAKE_ROWS,
    PREP_ROUTE_MAXABS_DIRECT,
)
from core.prep_member import (
    prep_member_v2, PREP_KIND_ROBUST, PREP_KIND_MAXABS, PREP_KIND_QUANTILE, PREP_KIND_POWER, PREP_KIND_IMPUTER,
    PREP_KIND_KBINS, PREP_KIND_SPLINE, PREP_KIND_ORDINAL, PREP_KIND_ONEHOT, PREP_KIND_TARGET,
    PREP_KIND_SC_POINTWISE, PREP_KIND_SC_ROWTOTAL, PREP_KIND_SC_SCALE, PREP_KIND_SC_REGRESS, PREP_KIND_SC_HVG,
    PREP_KIND_LABEL,
)
from core.select_member import select_member_v2, SELECT_KIND_VARIANCE, SELECT_KIND_KBEST
<<<<<<< HEAD
from x_prep.x_prep_native_owner_run import xprep_r3
from x_prep.prep_encode_cats_run import CAT_FIT_UNIQUE, CAT_FIT_SCAN, CAT_FIT_PACK_SORT, CAT_FIT_PACK_PRESENT
from x_prep.prep_encode_imputer_run import IMP_MEDIAN
from x_prep.transport_host import x_prep_transport_host_v1
from x_prep.transport_device import x_prep_transport_device_v1
=======
from core.x_prep_native_owner_run import xprep_r3
from core.prep_encode_cats_run import CAT_FIT_UNIQUE, CAT_FIT_SCAN, CAT_FIT_PACK_SORT, CAT_FIT_PACK_PRESENT
from core.prep_encode_imputer_run import IMP_MEDIAN
# the transport and the Scrublet table (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a
# split build)
from x_prep.seam_prep import seam_xp_transport_host, seam_xp_transport_device, seam_scrublet_ops_publish
>>>>>>> origin/lane/split-build
from x_prep.transport_abi import XP_OP_COUNT
from x_prep.prep3 import PREP3_MAXABS
from x_prep.cat_cls2 import CAT_CLS2_PACK
from x_prep.fastpt import PTIMPUTE_FLAGS
from x_prep.image_words import (
    X_PREP_FAST_UNIQUE, SPLINE_FAST_FUSED, X_PREP_TARGET_SCRATCH, X_PREP_IDN_FAM_PUBLISHED, X_PREP_IDN_FAM,
    X_PREP_C08_ROUTES, X_PREP_CLS2_CAT,
)
# Scrublet (Prep kind 19, lane M-PREP): the three tables its RUN reads, published by this library once
from core.prep_member import PREP_KIND_SCRUBLET
<<<<<<< HEAD
from neighbors.neighbors_entry_table import NeighborsEntryKey, neighbors_ops_publish, neighbors_ops_entry
from x_decomp.decomp_entry_table_pca import pca_ops_publish, pca_ops_entry
from x_prep.scrublet_table import db_ops_publish, db_ops_entry
from x_prep.host.scrublet_host import SCRUBLET_OPS_HOST_API, scrublet_ops_host_v1
from x_prep.scrublet_device import SCRUBLET_OPS_DEVICE_API, scrublet_ops_device_v1
=======
from core.neighbors_entry_table import NeighborsEntryKey, neighbors_ops_publish, neighbors_ops_entry
from core.decomp_entry_table_pca import pca_ops_publish, pca_ops_entry
>>>>>>> origin/lane/split-build
from decomposition.pca_ops_entry_host import PCA_OPS_HOST_API, pca_ops_host_v1
from decomposition.pca_ops_entry_device import PCA_OPS_DEVICE_API, pca_ops_device_v1
from neighbors.ops_entry_host import NEIGHBORS_OPS_HOST_API, neighbors_ops_host_v1
from neighbors.ops_entry_device import NEIGHBORS_OPS_DEVICE_API, neighbors_ops_device_v1

#: The families this file routes, for the resolver's refusal words (core/member_route_resolve.mojo
#: MEMBER_ROUTE_FAMILIES gains them: RESULT "wiring").
comptime FAM2F_ROUTE_FAMILIES = "Prep (35), Select (36)"

# ---------------------------------------------------------------- the column's image words (compile time)
comptime _FAST = MEMBER_ROUTE_MODE == 0
comptime _IDENTICAL = MEMBER_ROUTE_MODE == 1
comptime _GPU_COLUMN = not MEMBER_ROUTE_COLUMN_HOST
#: The x_prep_idn_fam bit of IDN_STATS_BLOCKED (bindings/prep_encode_words_unpack.mojo:24).
comptime _IDN_BIT_STATS = 1
#: `_fam`: the identical image's x_prep_idn_fam (`idn_fam_binding`; both images, under X_PREP_IDN_FAM_PUBLISHED),
#: 0 on fast (the door reads it on the identical tier only; an unpublished word reads 0).
comptime FAM2F_IDN_FAM = X_PREP_IDN_FAM if (_IDENTICAL and X_PREP_IDN_FAM_PUBLISHED) else 0
#: `_c08_route`'s word: the identical image's x_prep_c08_routes (`c08_routes_binding`, same publication).
comptime FAM2F_C08 = X_PREP_C08_ROUTES if (_IDENTICAL and X_PREP_IDN_FAM_PUBLISHED) else 0
#: `_pt_flags`: the fast GPU image's x_prep_ptimpute_flags (PTIMPUTE_FLAGS; the host image publishes none).
comptime FAM2F_PT_FLAGS = PTIMPUTE_FLAGS if (_FAST and _GPU_COLUMN) else 0
#: x_prep_host_column: the host image's alone.
comptime FAM2F_HOST_COLUMN = 1 if MEMBER_ROUTE_COLUMN_HOST else 0
#: The Metal vendor (the QSELECT routes' last condition).
comptime _METAL = _GPU_COLUMN and MEMBER_ROUTE_VENDOR == VENDOR_METAL
#: `_fast_unique`: the fast GPU image exports x_prep_fast_unique under X_PREP_FAST_UNIQUE (fast and Apple GPU; the
#: host image never).
comptime _FAST_UNIQUE = _FAST and _GPU_COLUMN and X_PREP_FAST_UNIQUE
#: `_cls2_cat`: the fast GPU image's x_prep_cls2_cat (`cls2_cat_binding`, under CAT_CLS2_PACK; the host image never).
comptime FAM2F_CLS2 = X_PREP_CLS2_CAT if (_FAST and _GPU_COLUMN and CAT_CLS2_PACK) else 0
#: `_encoder_route`: the packed route on a fast image with x_prep_cls2_cat PACK and x_prep_fast_unique, the scan
#: with unique scans, else the sort (CAT_FIT_UNIQUE).
comptime FAM2F_ENC_ROUTE = (
    (Int(CAT_FIT_PACK_PRESENT) if (FAM2F_CLS2 & 2) != 0 else Int(CAT_FIT_PACK_SORT))
    if ((FAM2F_CLS2 & 1) != 0 and _FAST_UNIQUE) else (Int(CAT_FIT_SCAN) if _FAST_UNIQUE else Int(CAT_FIT_UNIQUE)))
#: LabelEncoder / LabelBinarizer (kind 18) `_le_words`: the packed route + 1 (0: none) and the fallback route.
comptime FAM2F_LABEL_PACKED = (
    ((Int(CAT_FIT_PACK_PRESENT) if (FAM2F_CLS2 & 2) != 0 else Int(CAT_FIT_PACK_SORT)) + 1)
    if ((FAM2F_CLS2 & 1) != 0 and _FAST_UNIQUE) else 0)
comptime FAM2F_LABEL_FALLBACK = Int(CAT_FIT_SCAN) if _FAST_UNIQUE else Int(CAT_FIT_UNIQUE)
#: `_spline_fused`: the fast GPU image exports x_prep_spline_fused under SPLINE_FAST_FUSED (the host image never).
comptime FAM2F_SPLINE_FUSED = 1 if (_FAST and _GPU_COLUMN and SPLINE_FAST_FUSED) else 0
#: `prep_target_scratch`: the fast GPU image's x_prep_target_scratch under X_PREP_TARGET_SCRATCH (the host never).
comptime FAM2F_TARGET_SCRATCH = 1 if (_FAST and _GPU_COLUMN and X_PREP_TARGET_SCRATCH) else 0
#: The GPU column's PREP_ROUTE_* words (`prep_route_flags` over the GPU image's exports).
comptime FAM2F_GPU_FLAGS = (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH | PREP_ROUTE_RANGES | PREP_ROUTE_DEV_PUT
                            | PREP_ROUTE_TAKE_ROWS)
#: PREP_ROUTE_MAXABS_DIRECT where the GPU transport ships XP_MAXABS_FIT_DIRECT. The bit is a CAPABILITY of the route's
#: transport (core/prep_x_record.mojo:30 "the image ships MaxAbsScaler's direct fit", as OUT / SCRATCH / RANGES /
#: DEV_PUT / TAKE_ROWS are, which the Python door sets on every Prep and Select route whether its kind reads them or
#: not), so it is set on every Prep route of such a column: the C route is per family (capi `_plan(family)`, no kind)
#: and cannot be told the kind. Its one reader is the MaxAbsScaler fit (core/prep_member.mojo:1716, and
#: `prep_fit_dst_arena` for PREP_KIND_MAXABS only); no other kind tests bit 32 (audit afam2-f, rg). The Python door
#: sets it on the MaxAbsScaler route only (bindings/member_prep_boundary_door.mojo:168): the Python pass moves it into
#: `prep_route_flags` so both adapters build the same flags (afam2-f-RESULT.md "bindings/ edits").
comptime FAM2F_MAXABS_DIRECT = PREP_ROUTE_MAXABS_DIRECT if PREP3_MAXABS else 0


def _qselect_env() -> Bool:
    """MOJOLEARN_X_PREP_FAST_QSELECT == "1" (bindings/mojolearn/_prep_common.py:141, exact, unstripped), once per
    process."""
    return env_is_once["MojolearnEnvXprepFastQselectV1"]("MOJOLEARN_X_PREP_FAST_QSELECT", "1", False)


def _mi_work_env() -> Bool:
    """MOJOLEARN_MI_WORK == "1" (bindings/mojolearn/_prep_encode.py:1571, exact, unstripped), once per process."""
    return env_is_once["MojolearnEnvMiWorkV1"]("MOJOLEARN_MI_WORK", "1", False)


def _qselect() -> Bool:
    """The radix quantile selection of RobustScaler (x_prep/robust_native_run.mojo `robust_select_route`) and of
    SimpleImputer's median (`_qselect`): fast, the env switch, not the host column, the Metal vendor. The env is read
    only when the column's words allow it (the doors' lazy order)."""
    comptime if _FAST and _METAL:
        return _qselect_env()
    return False


# ---------------------------------------------------------------- the route
@always_inline
def prep_route_row(mode: Int, vendor: Int, transport: EntryRef, flags: Int) -> DeviceRoute:
    """The Prep / Select member route (bindings/member_prep_route_unpack.mojo `prep_route_admit`'s words): the x_prep
    transport in `second`, the PREP_ROUTE_* `flags`, the mode and vendor words, the vendor's device."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.second = transport
    route.has_second = True
    route.flags = flags
    return route^


def fam2f_route_serves(family: Int) -> Bool:
    """Whether this file routes `family` (Prep and Select, on either column)."""
    return family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT


def fam2f_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """`member_route_refusal` for these families: the request rule's texts in its order (device, vendor, mode), ""
    when routed. No state, no call; the success path builds nothing."""
    if family < 0 or family >= MEMBER_FAMILY_COUNT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if not fam2f_route_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") has no route in this file (" + member_route_column_name() + "); routed here: "
            + FAM2F_ROUTE_FAMILIES)
    return String("")


def fam2f_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """`member_route` for Prep and Select: `plan.family`, `plan.member` (the family's member entry, capabilities 0)
    and `plan.route` (the column's x_prep transport, the library's mode and vendor, the column's flags). Raises the
    request rule's words otherwise. The route's mode is the library's."""
    var refusal = fam2f_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route = prep_route_row(m, v, EntryRef(seam_xp_transport_host(), entry_ref_word(m, v, XP_OP_COUNT)), 0)
    else:
        var flags = FAM2F_GPU_FLAGS
        if family == MEMBER_FAMILY_PREP:
            flags |= FAM2F_MAXABS_DIRECT
        route = prep_route_row(m, v, EntryRef(seam_xp_transport_device(), entry_ref_word(m, v, XP_OP_COUNT)), flags)
    if family == MEMBER_FAMILY_PREP:
        plan.member = MemberRef(EntryRef(prep_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(select_member_v2, 0), 0)
    plan.route = route
    return plan^


# ---------------------------------------------------------------- the route words
def _put(mut words: List[Float64], at: Int, value: Float64, family: Int, kind: Int) raises:
    """One route word into the NEW words; a word outside them is the schema's defect, refused in words."""
    if at < 0 or at >= len(words):
        raise Error("RuntimeError: mojolearn core: route word " + String(at) + " of " + member_family_name(family)
            + " kind " + String(kind) + " is outside its " + String(len(words)) + " NEW words")
    words[at] = value


def fam2f_route_words(family: Int, kind: Int, mut words: List[Float64]) raises:
    """THE ROUTE WORDS of a Prep / Select member made by name (schema `route_words`, spec C20): each word the Python
    door fills from its selected image, from this library's own compile-time switches (module note), over the
    placeholder the schema's "fixed" packed. Every other family: nothing. Once per construction, before NEW. The
    word indices and their Python sources:

      Prep 0  RobustScaler        6 QSELECT, 8 R3 (bindings/member_prep_boundary_door.mojo:142-148)
      Prep 1  MaxAbsScaler        2 R3 (:180)
      Prep 5  QuantileTransformer 6 IDN_FAM, 7 R3 (bindings/member_prep_route_unpack.mojo:525-526)
      Prep 6  PowerTransformer    3 IDN_FAM, 4 PT, 5 HOST, 7 R3 (:552-556; word 6 is the schema's mode_word)
      Prep 7  SimpleImputer       4 QSELECT under strategy 'median' (word 1), 5 IDN_FAM & STATS, 9 R3 (:711-713)
      Prep 8  KBinsDiscretizer    6 IDN_FAM & STATS, 7 R3 (:797-798)
      Prep 9  SplineTransformer   8 FUSED, 9 IDN_FAM & STATS, 10 R3 (:883-885)
      Prep 10 OrdinalEncoder      1 CATROUTE, 2 C08 bit 4, 3 R3 (:993-995)
      Prep 11 OneHotEncoder       1 CATROUTE, 2 C08 bit 2, 3 R3 (:1038-1040)
      Prep 12 TargetEncoder       1 CATROUTE, 2 C08 bit 1, 3 R3, 4 TSCRATCH, 5 HOST (:1164-1172)
      Prep 13 Log1p / Arcsinh     4 R3; 14 TotalCountNormalizer 6 R3; 15 ClippedStandardScaler 4 R3;
              16 RegressOut 1 R3; 17 HighlyVariableGenes 10 R3 (core/schema/prep.json route_words; the count-data
              door bindings/member_prep_route_unpack.mojo:243-430)
      Prep 18 LabelEncoder / LabelBinarizer  1 R3, 2 the packed route + 1, 3 the fallback route
              (bindings/prep_labels_native_door.mojo:749-762)
      Select 0 VarianceThreshold  2 IDN_FAM, 3 R3 (bindings/member_select_route_unpack.mojo:56-57)
      Select 1 SelectKBest        3 IDN_FAM, 4 R3, 6 MIWORK (:178-181)
    Binarizer, Normalizer and PolynomialFeatures (Prep 2-4) have no route word."""
    if not fam2f_route_serves(family):
        return
    var r3 = 1.0 if xprep_r3("work") else 0.0
    var idn = Float64(FAM2F_IDN_FAM)
    var stats = 1.0 if (FAM2F_IDN_FAM & _IDN_BIT_STATS) != 0 else 0.0
    if family == MEMBER_FAMILY_SELECT:
        if kind == SELECT_KIND_VARIANCE:
            _put(words, 2, idn, family, kind)
            _put(words, 3, r3, family, kind)
        elif kind == SELECT_KIND_KBEST:
            _put(words, 3, idn, family, kind)
            _put(words, 4, r3, family, kind)
            var mi = False
            comptime if _FAST:
                mi = _mi_work_env()
            _put(words, 6, 1.0 if mi else 0.0, family, kind)
        return
    if kind == PREP_KIND_ROBUST:
        _put(words, 6, 1.0 if _qselect() else 0.0, family, kind)
        _put(words, 8, r3, family, kind)
    elif kind == PREP_KIND_MAXABS:
        _put(words, 2, r3, family, kind)
    elif kind == PREP_KIND_QUANTILE:
        _put(words, 6, idn, family, kind)
        _put(words, 7, r3, family, kind)
    elif kind == PREP_KIND_POWER:
        _put(words, 3, idn, family, kind)
        _put(words, 4, Float64(FAM2F_PT_FLAGS), family, kind)
        _put(words, 5, Float64(FAM2F_HOST_COLUMN), family, kind)
        _put(words, 7, r3, family, kind)
    elif kind == PREP_KIND_IMPUTER:
        # word 1 is the strategy code the schema packed (IMP_* of core/prep_encode_imputer_run.mojo)
        var median = len(words) > 1 and words[1] == Float64(IMP_MEDIAN)
        _put(words, 4, 1.0 if (median and _qselect()) else 0.0, family, kind)
        _put(words, 5, stats, family, kind)
        _put(words, 9, r3, family, kind)
    elif kind == PREP_KIND_KBINS:
        _put(words, 6, stats, family, kind)
        _put(words, 7, r3, family, kind)
    elif kind == PREP_KIND_SPLINE:
        _put(words, 8, Float64(FAM2F_SPLINE_FUSED), family, kind)
        _put(words, 9, stats, family, kind)
        _put(words, 10, r3, family, kind)
    elif kind == PREP_KIND_ORDINAL or kind == PREP_KIND_ONEHOT or kind == PREP_KIND_TARGET:
        var bit = 4 if kind == PREP_KIND_ORDINAL else (2 if kind == PREP_KIND_ONEHOT else 1)
        _put(words, 1, Float64(FAM2F_ENC_ROUTE), family, kind)
        _put(words, 2, 1.0 if (FAM2F_C08 & bit) != 0 else 0.0, family, kind)
        _put(words, 3, r3, family, kind)
        if kind == PREP_KIND_TARGET:
            _put(words, 4, Float64(FAM2F_TARGET_SCRATCH), family, kind)
            _put(words, 5, Float64(FAM2F_HOST_COLUMN), family, kind)
    elif kind == PREP_KIND_SC_POINTWISE or kind == PREP_KIND_SC_SCALE:
        _put(words, 4, r3, family, kind)
    elif kind == PREP_KIND_SC_ROWTOTAL:
        _put(words, 6, r3, family, kind)
    elif kind == PREP_KIND_SC_REGRESS:
        _put(words, 1, r3, family, kind)
    elif kind == PREP_KIND_SC_HVG:
        _put(words, 10, r3, family, kind)
    elif kind == PREP_KIND_LABEL:
        # LabelEncoder / LabelBinarizer / MultiLabelBinarizer (the C form's word 4 is the schema's fixed word)
        _put(words, 1, r3, family, kind)
        _put(words, 2, Float64(FAM2F_LABEL_PACKED), family, kind)
        _put(words, 3, Float64(FAM2F_LABEL_FALLBACK), family, kind)
    elif kind == PREP_KIND_SCRUBLET:
        # no route word; the tables its RUN reads (lane M-PREP)
        fam2f_scrublet_tables()


def fam2f_scrublet_tables() raises:
    """THE SCRUBLET TABLES of this library's column (lane M-PREP): Scrublet's RUN (x_prep/scrublet_run.mojo) reads the
    Scrublet, PCA and neighbors entry tables of its (mode, vendor) key, which each Python image publishes at its import
    (bindings/_mojolearn_x_prep{,_host}.mojo `_publish_scrublet_ops`, bindings/_mojolearn_decomp{,_host}.mojo,
    bindings/_mojolearn{,_core_host}.mojo). The C library has no image import, so a construction of a Scrublet state
    publishes each table this column's entry serves, unless one is published already (an image loaded in the same
    process: the same source, read as it is; a publication of another pointer is refused by the table). Once per
    Scrublet construction: three table reads (an acquire each), and at most three publications in the process's life.
    Serial by nature: metadata."""
    seam_scrublet_ops_publish()  # the Scrublet table (x_prep/scrublet_publish.mojo; the prep unit's in a split build)
    comptime m = MEMBER_ROUTE_MODE
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var key = NeighborsEntryKey(m, 0)
        try:
            _ = pca_ops_entry(key)
        except error:
            _ = error
            var api = PCA_OPS_HOST_API.get_or_create_ptr()
            pca_ops_publish(key, Int(api[].entries.unsafe_ptr()), pca_ops_host_v1)
        try:
            _ = neighbors_ops_entry(key)
        except error:
            _ = error
            var api = NEIGHBORS_OPS_HOST_API.get_or_create_ptr()
            neighbors_ops_publish(key, Int(api[].entries.unsafe_ptr()), neighbors_ops_host_v1)
    else:
        var key = NeighborsEntryKey(m, MEMBER_ROUTE_VENDOR)
        try:
            _ = pca_ops_entry(key)
        except error:
            _ = error
            var api = PCA_OPS_DEVICE_API.get_or_create_ptr()
            pca_ops_publish(key, Int(api[].entries.unsafe_ptr()), pca_ops_device_v1)
        try:
            _ = neighbors_ops_entry(key)
        except error:
            _ = error
            var api = NEIGHBORS_OPS_DEVICE_API.get_or_create_ptr()
            neighbors_ops_publish(key, Int(api[].entries.unsafe_ptr()), neighbors_ops_device_v1)

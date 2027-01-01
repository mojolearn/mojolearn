# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LENT ARRAY VALUE (decision (q) of ~/mojolearn-evidence/briefs-20261206/w2-common.md; lane LENT, 2026-12-06).

THE DEFECT IT REMOVES. A model built from arrays (MixedLM's endog / exog / exog_re, GEE's endog / exog / time / offset /
exposure, the kriging models' points and values, the Kalman filters' model matrices) held its data up to four times
before its member read it, plus transient copies at every construction and fit stage: the C entry copied the caller's
array into a SchemaValue, the reader copied it again (`_list`) and appended it to the packed words, the construction
copied the words (`record.words`) and the named values (`record.values`), the member copied the words into its slot,
and every fit stage's check (`_finals`) copied every named value again. The counts per step are in the lane's RESULT.

THE DESIGN (once, for every array-valued constructor parameter).

  THE VIEW. A lent value is a SchemaValue of kind SCHEMA_VALUE_ARRAY whose `lent_data` is the caller's address,
  `lent_dtype` MEMBER_F64, `lent_count` its element count and `cols` its columns (0 a vector; rows = count // cols),
  dense, C (row-major) order, float64: the layout of every ARRAY value of the C API (capi/mojolearn_core.h, ARRAY
  encoding: integers[i] elements at tuples[i], numbers[i] columns). `numbers` and `exact` are EMPTY: the view owns
  nothing. A copy of the SchemaValue (`record.values`, `_finals`, a clone's values, set_params' merge) copies the
  four words of the view, never the elements. `lent_data == 0` is an OWNED value (the elements in `numbers`): that is
  the one owner flag; an owned value is freed with its SchemaValue, a view is never freed by the core.

  WHO MAKES ONE. Only the C library's construction entries (mojolearn_estimator_new_named, _new_with_handles,
  mojolearn_estimator_set_params: capi `_c_named(..., lends=True)`) and only for a value whose kind word carries
  MOJOLEARN_VALUE_LENT, whose kind is ARRAY and whose element count is at least LENT_MIN_ELEMENTS. Everything else is
  decoded as before (copied once by the C entry): a value below the size (the flag is ignored), an INTEGERS or
  DATETIMES value with the flag (its int64 elements are converted to the core's float64 views plus exact words: that
  conversion is its one copy), a fit keyword, a method keyword, a function value (lent for the call only: the C entry's
  copy is read during the call as before).

  THE SIZE: LENT_MIN_ELEMENTS = 64 (512 bytes). Below it a value is a setting, not data (a priors tuple, a kernel's
  length_scale, hidden layer sizes, a changepoint list), the reader packs it into the member's settings words inline
  where the member reads it as a word, and the C entry's copy of 64 doubles costs less than the reader's branches
  that a view takes; keeping small values owned also keeps every hook and union reading of a setting unchanged.

  THE READER (core/member_schema.mojo). A view reaches a reading through `_finals` (`lent_final`):
    - a parameter read as an ARRAY, a NUMBER_LIST or a NUMBERS tuple (`lent_reads_in_place`) gets the view itself: its
      checks read the elements in place (`lent_f64_ptr`; `_list`, `_rows_checks`, `_value_phase`), never a copy;
    - any other reading (a hook, a union form, an int list that truncates, an enum, a dict) gets an OWNED copy made
      once for that reading (`lent_owned`), and reads `numbers` exactly as before (no hook changes; the transient copy
      replaces the one `_finals` made before, so no reading pays more than before).
  THE PACK (`_array_pack`). In the construction's packing (`SchemaPacked.lend`, set only by `_new_named_checked`) of
  a family whose member reads lent words (`lent_family_reads`):
    - count_tail: the count word is written NEGATIVE (-count: a lent tail; count 0 is never lent), the cols word as
      before, and ONE tail word (MEMBER_LENT_TAIL_WORDS) holding the address's Int64 bits instead of the elements;
    - matrix_words: the header's given word is MEMBER_LENT_GIVEN (2.0) instead of 1.0, rows and cols as before, and
      ONE tail word with the address's Int64 bits instead of the float32 halves.
  Every other packing (another family, a digest's re-packing, a check-only stage sink, a non-construction sink) packs
  the ELEMENTS from the view as before: for a member that does not read lent words that pack is the state's one copy.
  aux packs: `_aux_copy` (core/member_host_door.mojo) converts the view to the state's own float32 aux words, the one
  conversion, at construction (the aux members read their aux at NEW and at every fit: forecasters' endog,
  UnobservedComponents' endog, SVGP's inducing_points).

  THE SLOT FORM (lane w1183): A METHOD'S KEYWORD ARRAY THAT LIES ON THE DEVICE. A tensor a session lends as a method's
  keyword (a recurrent network's h_0, c_0 and lengths) is a value of kind ARRAY whose `lent_dtype` is MEMBER_LENT_SLOT
  and whose `lent_data` is THE FOLD X WORD (core/fold_x_word.mojo) of the hand-off slot that holds its float32 words,
  below 0. WHO MAKES ONE: core/member_keyword_slot.mojo alone, for one call, of an array of the call's block marked as the
  session's own; WHICH KEYWORDS: core/device_array_rule.mojo `member_keyword_lent`, one row a family. A keyword enters that
  list only where its reading is SCHEMA_ARRAY and its pack matrix_words, with no check that reads an element, and its member
  reads the form in the same change. THE PACK: the header's GIVEN word is the slot's word itself (`member_given_slot`; 1.0 a
  packed array, 2.0 a lent one, 0.0 none), rows and cols as before, and no tail word. It is never a constructor's value,
  so no record, clone, digest or saved form meets one; it is ended with the call, whose slots the C entry holds.

  THE MEMBERS. mixedmodels/mixedmodels_member.mojo reads its count_tail arrays IN PLACE (float64, the member's own
  dtype) at every fit and predict: zero copies of the data anywhere in the core. statespace/statespace_member.mojo and
  geostat/geostat_member.mojo own a float32 form of their matrices and make it at NEW, where they always read them;
  a lent matrix is converted there ONCE from the caller's memory (`member_matrix_take_f32`) instead of being copied
  into the words, re-copied with the words and then converted. Why at NEW and not at the first fit: both members
  read their model matrices at NEW today (a Kalman filter has no fit before filter / smooth; a kriging model has no
  separate fit), and a conversion deferred to a later call would put a "converted yet?" test into every filter,
  smooth and execute call; the one conversion is made at the one place every state passes once. A family enters
  `lent_family_reads` only with its member's reading in the same change; bayes and seqmc stay out (their arrays live
  on SPECIFICATIONS whose words a holder copies when it is made: a view there would outlive its lender's rule).

LIFETIME AND SAFETY (capi/mojolearn_core.h, the LENT rule beside MOJOLEARN_VALUE_LENT, is the contract).
  WHO OWNS: the caller (its language's array). UNTIL WHEN: the state's mojolearn_member_free, or the next
  mojolearn_estimator_set_params that gives that parameter (the new state's record no longer names the old view; the
  other parameters' views carry over to the new state under the same rule), whichever comes first.
  GET_PARAM: the view: the plain kind ARRAY, its count and columns, and *handle the caller's own address (no copy);
  mojolearn_estimator_get_param_items copies the elements out of the caller's memory into the buffer given.
  CLONE (mojolearn_estimator_clone, a meta-estimator's nested clone, MixedLM Results.model): the new state BORROWS
  THE SAME MEMORY (its values are the same views); the caller's rule now binds the last of those states.
  SAVE: writes the bytes (core/archive_member_common.mojo `archive_named_value` reads a view into an owned value); a
  LOADED state OWNS every array it reads from its file (lent_data 0), freed once with its record.
  DIGEST (core/member_digest.mojo): the settings are re-packed WITHOUT lending (`SchemaPacked.lend` False), so the
  digest hashes the elements read from the caller's memory when the digest is asked (never the address, never at
  construction): a lent and a copied construction of the same values have the same digest.
  WITHOUT THE FLAG: the C entry copies the value once, the state owns it, and the path is the one above with an owned
  value (the reader's former `_list` copy is gone for every value: it reads the elements where they are).
  THREADS: the state's calls read the view on whatever thread runs them; the caller does not write it while any call
  of that state (or of a clone that borrows it) runs.

COST (Care). One flag compare per named value in the C entry; one compare per parameter in `_finals`; one compare
per array pack; in the members one compare per array per fit / predict / NEW (never per row). Nothing new on any
call of a state whose values are not lent.
"""
from std.memory import bitcast
from core.member_schema_types import (
    SchemaValue, SchemaParam, SCHEMA_VALUE_ARRAY, SCHEMA_ARRAY, SCHEMA_NUMBER_LIST, SCHEMA_NUMBERS,
    SCHEMA_PACK_COUNT_TAIL, SCHEMA_PACK_MATRIX_WORDS,
)
from core.member_dtypes import MEMBER_F64, MEMBER_F32
from core.member_families import (
    MEMBER_FAMILY_MIXEDMODELS, MEMBER_FAMILY_STATESPACE, MEMBER_FAMILY_GEOSTAT, MEMBER_FAMILY_NN_BLOCK,
)
from core.cluster_member_words import member_words_take_f32, member_words_f32_slots

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: The smallest element count the C entry lends (module note, THE SIZE); below it the flag is ignored.
comptime LENT_MIN_ELEMENTS = 64
#: A matrix_words header's given word for a LENT matrix (1.0 a packed one, 0.0 absent).
comptime MEMBER_LENT_GIVEN = Float64(2.0)
#: Lane leftovers-b (wiring-rows doubt G11 W7): added to the given word of an NN_BLOCK state piece the caller gave as a
#: VECTOR (rank 1: 11.0 packed, 12.0 lent), so the state answers that piece in the caller's flat shape, as origin/main's
#: state object held the caller's array (mamba/nn_block_member.mojo `_state_piece_shape`). NN_BLOCK only.
comptime MEMBER_GIVEN_FLAT = Float64(10.0)
#: The tail words a lent count_tail or matrix_words value takes: its address's Int64 bits.
comptime MEMBER_LENT_TAIL_WORDS = 1
#: `lent_dtype` of a value that names a hand-off slot (module note, THE SLOT FORM): no element type, for no host word is read
comptime MEMBER_LENT_SLOT = -2


def lent_slot(word: Int, count: Int, cols: Int) -> SchemaValue:
    """An ARRAY of `count` float32 elements, `cols` columns (0 a vector), in the hand-off slot `word` names (module note, THE
    SLOT FORM). The caller holds the slot past the call that reads the value."""
    var value = SchemaValue(SCHEMA_VALUE_ARRAY, List[Float64](), cols, List[String]())
    value.lent_data = word
    value.lent_dtype = MEMBER_LENT_SLOT
    value.lent_count = count
    return value^


@always_inline
def lent_is_slot(value: SchemaValue) -> Bool:
    """The value's elements are in a hand-off slot, never at a host address."""
    return value.lent_dtype == MEMBER_LENT_SLOT


@always_inline
def member_given_slot(given: Float64) -> Int:
    """The address word of the slot a matrix_words header's given word names, below 0; 0 for every other header."""
    return Int(given) if given < 0.0 else 0


# ---------------------------------------------------------------- the view (C entry and reader side)


def lent_view(address: Int, count: Int, cols: Int) -> SchemaValue:
    """A LENT ARRAY: `count` float64 elements at the caller's `address`, `cols` columns (0 a vector). No copy."""
    var value = SchemaValue(SCHEMA_VALUE_ARRAY, List[Float64](), cols, List[String]())
    value.lent_data = address
    value.lent_dtype = MEMBER_F64
    value.lent_count = count
    return value^


def lent_view_f32(address: Int, count: Int, cols: Int) -> SchemaValue:
    """A LENT float32 ARRAY (lane parity-wiring; parity-large-b PW-4): `count` float32 elements at the caller's
    `address`, `cols` columns (0 a vector). Made only for a construction of a family whose member reads float32 views
    in place (NN_BLOCK, `lent_family_reads`); every other reading gets an owned float64 copy (`lent_final`,
    `lent_owned`), never `lent_f64_ptr`. No copy here."""
    var value = SchemaValue(SCHEMA_VALUE_ARRAY, List[Float64](), cols, List[String]())
    value.lent_data = address
    value.lent_dtype = MEMBER_F32
    value.lent_count = count
    return value^


@always_inline
def lent_is_f32(value: SchemaValue) -> Bool:
    """The value is a float32 view of the caller's memory (PW-4)."""
    return value.lent_data != 0 and value.lent_dtype == MEMBER_F32


@always_inline
def lent_is(value: SchemaValue) -> Bool:
    """The value is a view of the caller's memory (not owned)."""
    return value.lent_data != 0


@always_inline
def lent_len(value: SchemaValue) -> Int:
    """The element count of a list / array value, lent or owned (`len(numbers)` of an owned one)."""
    return value.lent_count if value.lent_data != 0 else len(value.numbers)


@always_inline
def lent_f64_ptr(value: SchemaValue) -> _F64P:
    """The first element of a list / array value, where it is: the caller's memory for a view, `numbers` for an owned
    value. Read-only by contract (a view is the caller's)."""
    if value.lent_data != 0:
        return _F64P(unsafe_from_address=value.lent_data)
    return _F64P(unsafe_from_address=Int(value.numbers.unsafe_ptr()))


def lent_owned(value: SchemaValue) -> SchemaValue:
    """An OWNED copy of a view (its elements copied once into `numbers`); an owned value is copied as it is. For the
    readings that read `numbers` (module note, THE READER), the save, and a refusal's {repr}. A value in a slot (below 0) has
    no host element: itself."""
    if value.lent_data <= 0:
        return value.copy()
    var count = value.lent_count
    var elements = List[Float64](capacity=count)
    if value.lent_dtype == MEMBER_F32:
        # (PW-4) a float32 view: its elements widened exactly into the owned float64 words
        var src32 = _F32P(unsafe_from_address=value.lent_data)
        for k in range(count):  # small-loop(the elements of one lent value, once per reading that needs them owned)
            elements.append(Float64(src32[unsafe_offset=k]))
    else:
        var src = _F64P(unsafe_from_address=value.lent_data)
        for k in range(count):  # small-loop(the elements of one lent value, once per reading that needs them owned)
            elements.append(src[unsafe_offset=k])
    var made = SchemaValue(value.kind, elements^, value.cols, List[String]())
    made.text = value.text.copy()
    if value.lent_dtype == MEMBER_F32:
        # (PW-4) THE BACK REFERENCE of a float32 view's owned copy: lent_dtype MEMBER_F32 with lent_data 0 and the
        # view's address in `integer` (an ARRAY's integer word is otherwise unused), so the construction's packing
        # (`lent_f32_source`) still lends the caller's memory to a member that reads it in place while every check
        # reads these float64 words
        made.lent_dtype = MEMBER_F32
        made.integer = Int64(value.lent_data)
    return made^


@always_inline
def lent_f32_source(value: SchemaValue) -> Int:
    """The caller's float32 address behind a value (PW-4): a float32 view's own, or an owned copy's back reference
    (`lent_owned`); 0 for any other value. One compare for every other value."""
    if value.lent_dtype != MEMBER_F32:
        return 0
    return value.lent_data if value.lent_data != 0 else Int(value.integer)


def lent_reads_in_place(p: SchemaParam) -> Bool:
    """Param `p`'s reading reads a view in place: an ARRAY, a NUMBER_LIST or a NUMBERS tuple (`_list` and the ARRAY
    reading). An INT_LIST truncates in place and every other reading reads `numbers`: they get an owned copy."""
    return p.reads == SCHEMA_ARRAY or p.reads == SCHEMA_NUMBER_LIST or p.reads == SCHEMA_NUMBERS


def lent_final(p: SchemaParam, value: SchemaValue) -> SchemaValue:
    """`_finals`' value of param `p`: the value itself (a view stays a view where it is read in place), an owned
    copy of a view whose reading reads `numbers`. One compare for every value that is not lent."""
    if value.lent_data != 0 and (not lent_reads_in_place(p) or value.lent_dtype == MEMBER_F32):
        return lent_owned(value)  # (PW-4: a float32 view's checks read an owned float64 copy, once per reading)
    return value.copy()


def lent_family_reads(family: Int, pack: Int) -> Bool:
    """The family's member reads lent words of this pack (module note, THE MEMBERS): the construction packs a view's
    address instead of its elements. A family joins only with its member's reading, in the same change."""
    if pack == SCHEMA_PACK_COUNT_TAIL:
        return family == MEMBER_FAMILY_MIXEDMODELS
    if pack == SCHEMA_PACK_MATRIX_WORDS:
        # (lane parity-wiring, parity-large-b PW-4: NN_BLOCK's member reads a lent float32 piece in place,
        # mamba/nn_block_member.mojo `piece_ptr`; `_array_pack` lends only a float32 view to it)
        return (family == MEMBER_FAMILY_STATESPACE or family == MEMBER_FAMILY_GEOSTAT
                or family == MEMBER_FAMILY_NN_BLOCK)
    return False


@always_inline
def lent_address_word(address: Int) -> Float64:
    """The tail word that carries a view's address (its Int64 bits)."""
    return bitcast[DType.float64](Int64(address))


def lent_differs(a: SchemaValue, b: SchemaValue) -> Bool:
    """Python's `a != b` of two list / array values when either is a view (core/member_schema.mojo `_differs`): the
    kind, the columns, the count, then the elements (the same address and count: the same elements, no read)."""
    if lent_is_f32(a) or lent_is_f32(b):
        if a.lent_data != 0 and a.lent_data == b.lent_data and a.lent_count == b.lent_count:
            return False
        return lent_differs(lent_owned(a), lent_owned(b))  # (PW-4) float32 views compared as their float64 values
    if a.kind != b.kind or a.cols != b.cols or lent_len(a) != lent_len(b) or len(a.keys) != len(b.keys):
        return True
    var n = lent_len(a)
    if a.lent_data != 0 and a.lent_data == b.lent_data:
        return False
    var pa = lent_f64_ptr(a)
    var pb = lent_f64_ptr(b)
    for k in range(n):  # small-loop(the elements of one value, once per comparison)
        if not (pa[unsafe_offset=k] == pb[unsafe_offset=k]):
            return True
    return False


def lent_same(a: SchemaValue, b: SchemaValue) -> Bool:
    """`a` holds the words `b` holds (core/member_schema.mojo `_same_value`) when either is a view: NaN equals NaN."""
    if lent_is_f32(a) or lent_is_f32(b):
        if a.lent_data != 0 and a.lent_data == b.lent_data and a.lent_count == b.lent_count:
            return True
        return lent_same(lent_owned(a), lent_owned(b))  # (PW-4) float32 views compared as their float64 values
    if a.kind != b.kind or a.cols != b.cols or lent_len(a) != lent_len(b) or a.text != b.text:
        return False
    if len(a.exact) != len(b.exact) or len(a.keys) != len(b.keys) or len(a.handles) != len(b.handles):
        return False
    var n = lent_len(a)
    if a.lent_data != 0 and a.lent_data == b.lent_data:
        return True
    var pa = lent_f64_ptr(a)
    var pb = lent_f64_ptr(b)
    for k in range(n):  # small-loop(the elements of one value, once per comparison)
        if pa[unsafe_offset=k] != pb[unsafe_offset=k] and not (pa[unsafe_offset=k] != pa[unsafe_offset=k] and pb[unsafe_offset=k] != pb[unsafe_offset=k]):
            return False
    return True


# ---------------------------------------------------------------- the member side (the words a member reads)


@always_inline
def member_lent_address(word: Float64) -> Int:
    """The address a lent tail word carries."""
    return Int(bitcast[DType.int64](word))


@always_inline
def member_tail_lent(count_word: Float64) -> Bool:
    """A count_tail value is LENT: its count word is negative (module note, THE PACK)."""
    return count_word < 0.0


@always_inline
def member_tail_count(count_word: Float64) -> Int:
    """A count_tail value's element count, lent or packed."""
    return Int(-count_word) if count_word < 0.0 else Int(count_word)


@always_inline
def member_tail_slots(count_word: Float64) -> Int:
    """The tail words a count_tail value takes after the settings words: its elements, or one address word."""
    return MEMBER_LENT_TAIL_WORDS if count_word < 0.0 else Int(count_word)


@always_inline
def member_tail_address(words: Int, count_word: Float64, tail: Int) -> Int:
    """Where a count_tail value's float64 elements are: the caller's memory for a lent one (the address in word
    `tail`), else word `tail` of the word array at `words`. Read in place: no copy."""
    var at = _F64P(unsafe_from_address=words)
    if count_word < 0.0:
        return member_lent_address(at[unsafe_offset=tail])
    return words + 8 * tail


@always_inline
def member_matrix_slots(given: Float64, count: Int) -> Int:
    """The tail words a matrix_words value takes: one address word for a lent one, else its float32 pairs."""
    return MEMBER_LENT_TAIL_WORDS if given == MEMBER_LENT_GIVEN else member_words_f32_slots(count)


def member_matrix_take_f32(words: Int, given: Float64, tail: Int, count: Int) -> List[Float32]:
    """A matrix_words value's `count` elements as the member's own float32 list: a lent one CONVERTED ONCE from the
    caller's float64 memory (each element rounded as the reader's packing rounds it: the same bits as a packed one),
    a packed one copied out of its float32 pairs (core/cluster_member_words.mojo `member_words_take_f32`)."""
    if given != MEMBER_LENT_GIVEN:
        return member_words_take_f32(words, tail, count)
    if count <= 0:
        return List[Float32]()
    var src = _F64P(unsafe_from_address=member_lent_address(_F64P(unsafe_from_address=words)[unsafe_offset=tail]))
    var values = List[Float32](capacity=count)
    for k in range(count):  # small-loop(the elements of one model matrix, once per state)
        values.append(Float32(src[unsafe_offset=k]))
    return values^

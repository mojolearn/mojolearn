# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NonlinearMixedEffects.from_nmtran's NAMED VALUES (lane split-seams-b, 2026-12-08): the NLME part of
core/member_state_ops.mojo `_nmtran_record` (the control stream parsed again and merged with the caller's values:
nlme/nmtran_values.mojo `nmtran_settings`), moved here unchanged; the record's update stays in the shared state
operations. Reached through core/seam_state.mojo: the direct call in the single library, the pharma unit's entry in a
split build (`state_ops_nlme_answer`). Family code (the pharma unit's). Once per from_nmtran construction."""
from core.member_schema_types import SchemaEstimator, SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.member_schema_types import SCHEMA_NONE_UNSET
from nlme.nmtran import nmtran_parse
from nlme.nmtran_entry import nmtran_text
from nlme.nmtran_values import nmtran_settings
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_NMTRAN_VALUES


def nlme_nmtran_values(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], mut names: List[String],
                       mut settings: List[SchemaValue]) raises -> Bool:
    """The merged constructor values of a from_nmtran construction into `names` / `settings`; False (nothing to
    record) when no control stream text was given."""
    var stream_at = -1
    for k in range(len(keys)):  # small-loop(the construction's given values: a few)
        if keys[k] == "control_stream":
            stream_at = k
    if stream_at < 0 or values[stream_at].kind != SCHEMA_VALUE_TEXT:
        return False
    # a construction by name validated the stream at its hook (Python's from_nmtran raises at once), so it parses
    var base = String("")
    var text = nmtran_text(values[stream_at].text, base)
    var m = nmtran_parse(text, base)
    var entry_names = List[String](capacity=len(e.params))
    var finals = List[SchemaValue](capacity=len(e.params))
    var at = -1
    for i in range(len(e.params)):  # small-loop(the named constructor's parameters, once per construction)
        entry_names.append(e.params[i].name.copy())
        if e.params[i].name == "control_stream":
            at = i
        var given = -1
        for k in range(len(keys)):  # small-loop(the given values)
            if keys[k] == e.params[i].name:
                given = k
        if given >= 0:
            finals.append(values[given].copy())
        else:
            # lane wire6: a value left out is the reader's marked None (core/member_schema_types.mojo SCHEMA_NONE_UNSET),
            # so the merge keeps the stream's value for it and the caller's for a None it gave
            var unset = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
            unset.integer = Int64(SCHEMA_NONE_UNSET)
            finals.append(unset^)
    nmtran_settings(entry_names, finals, at, m, names, settings)
    return True


def state_ops_nlme_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The pharma unit's answer to SEAM_NMTRAN_VALUES (core/seam_ids_b.mojo's layout): True when `seam` is it."""
    if seam == SEAM_NMTRAN_VALUES:
        var e = MutPointer[SchemaEstimator, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var keys = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var values = MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
        var names = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))
        var settings = MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 4))
        var recorded = nlme_nmtran_values(e[], keys[], values[], names[], settings[])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 5))[] = 1 if recorded else 0
        return True
    return False

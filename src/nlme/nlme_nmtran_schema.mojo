# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONTROL STREAM HOOK OF `NonlinearMixedEffects.from_nmtran` (lane lack-b3, 2026-12-07; docs/plans/
SCHEMA_READER_SPEC.md C16, C56; core/schema/nlme.json, the named constructor): the control stream's text (or the path
of its file: nlme/nmtran_entry.mojo `nmtran_text`, the door's `_nm_text` moved), parsed by nlme/nmtran.mojo, merged
with the caller's other constructor values in Python's order (nlme/nmtran_values.mojo `nmtran_new_words`) into the
NLME member's NEW words, the text and its directory kept after them for the fit's nm_* outputs and to_nmtran.

Python's from_nmtran raises at once on a control stream it cannot read (the parse's "ValueError: NM-TRAN line n:
..." words, a file it cannot open, a value that is not a str): so does this hook when validating; packing only
(`validate` False) it packs the refused words, raised at the state's first fit, predict or simulate. The constructor
values themselves are checked as NonlinearMixedEffects' are: at each public call (nlme/settings_words.mojo).

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)`. Once per
construction: the parse and a few hundred words plus the text's bytes; nothing per record.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT
from core.member_schema_text import schema_hook_refuse
from nlme.nmtran import nmtran_parse
from nlme.nmtran_entry import nmtran_text, nmtran_spec_json
from nlme.nmtran_values import nmtran_new_words
from nlme.settings_words import nlme_words_refused


def nlme_nmtran_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                     validate: Bool) raises:
    """`control_stream` and every other value of the named constructor (module note) into `words` (replaced whole)."""
    var refusal = String("")
    if finals[at].kind != SCHEMA_VALUE_TEXT:
        refusal = String("TypeError: the control stream must be a str: its text, or the path of its file (pass "
                         + "str(path) for a path object)")
    else:
        try:
            var base = String("")
            var text = nmtran_text(finals[at].text, base)
            var m = nmtran_parse(text, base)
            var names = List[String](capacity=len(e.params))
            for i in range(len(e.params)):  # small-loop(the named constructor's parameters, once per construction)
                names.append(e.params[i].name.copy())
            var packed = nmtran_new_words(names, finals, at, m, text, base, nmtran_spec_json(m))
            swap(words, packed)
            return
        except error:
            refusal = String(error)
    _ = schema_hook_refuse(validate, refusal)
    var refused = nlme_words_refused(refusal)
    swap(words, refused)

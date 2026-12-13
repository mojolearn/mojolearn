# SPDX-License-Identifier: Apache-2.0
"""THE ETS CONSTRUCTOR RULE IN CORE (lane fam1-g, 2026-12-06): the model-specification checks the public ETS and
DampedETS constructors make (bindings/forecast_initialize_pyapi_pack.mojo `forecast_initialize`, the ETS branch),
with the door's words and in its order, so a C, R or Mojo caller constructing ETS by name is refused as a Python
caller is (core/schema/forecast_seq.json: the `model` parameter's "rule"). The door keeps its own copy until the
generated Python adapter replaces it (AGENTS.md "The order"). The fit-time checks (length, positivity, tiny data,
parameter count) are the member's already (sequence/forecast_seq_member.mojo, sequence/xseq_forecast_run.mojo).

  ets_spec_check(spec, damped, period) -> the letters [error, trend, season] as codes [A 0 | M 1, N 0 | A 1,
      N 0 | A 1 | M 2] (the member's NEW words 2 .. 4), or a refusal:
        three letters; no 'Z' (automatic selection); no multiplicative trend; the letters in range; a damped model
        needs a trend; a seasonal model needs season_length > 1 and at most 58; no additive error with a
        multiplicative season. `spec` is Python's str() of the given model (DampedETS: error + "AN").

Cost: once per construction (a three-letter string), outside every loop. Python-free.
"""


def ets_spec_check(spec: String, damped: Bool, period: Int) raises -> List[Int]:
    """The ETS specification rule of the constructor, in the door's order and words (module note)."""
    if spec.byte_length() != 3:
        raise Error("ValueError: ETS: model is three letters, error / trend / season")
    var e = String(spec[byte=0:1])
    var tr = String(spec[byte=1:2])
    var season = String(spec[byte=2:3])
    if spec.find("Z") >= 0:
        raise Error("NotImplementedError: ETS: automatic ('Z') model selection is not implemented")
    if tr == "M":
        raise Error("NotImplementedError: ETS: multiplicative trend is not implemented")
    if (e != "A" and e != "M") or (tr != "N" and tr != "A") or (season != "N" and season != "A" and season != "M"):
        raise Error("ValueError: ETS: invalid model (error A|M, trend N|A, season N|A|M)")
    if damped and tr == "N":
        raise Error("ValueError: ETS: a damped model needs a trend")
    if season != "N" and period == 1:
        raise Error("ValueError: ETS: Nonseasonal data (a seasonal model needs season_length > 1)")
    if season != "N" and period > 58:
        raise Error("NotImplementedError: ETS: season_length above 58 is not implemented (Nelder-Mead over at most 63 "
            + "coordinates)")
    if e == "A" and season == "M":
        raise Error("ValueError: ETS: Forbidden model combination (additive errors with a multiplicative season)")
    var codes: List[Int] = [0 if e == "A" else 1, 0 if tr == "N" else 1, 0 if season == "N" else (1 if season == "A" else 2)]
    return codes^

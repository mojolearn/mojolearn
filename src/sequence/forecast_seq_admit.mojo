# SPDX-License-Identifier: Apache-2.0
"""THE ETS CONSTRUCTOR RULE IN CORE (lane fam1-g, 2026-12-06): the model-specification checks of the ETS constructor, so
that every caller constructing ETS by name is refused in the same words (core/schema/forecast_seq.json: the `model`
parameter's "rule"). The fit-time checks (length, positivity, tiny data, parameter count) are the member's
(sequence/forecast_seq_member.mojo, sequence/xseq_forecast_run.mojo).

  ets_spec_check(spec, damped, period) -> the letters [error, trend, season] as codes [A 0 | M 1 | Z 2, N 0 | A 1 | M 2 |
      Z 3, N 0 | A 1 | M 2 | Z 3] (the member's NEW words 2 .. 4), the trend's code 4 more when both a damped and an
      undamped trend are asked (damped 2: the parameter was None), or a refusal: three letters, each in range; a damped
      model needs a trend; a seasonal model needs season_length > 1 and at most 58; an additive error takes no
      multiplicative trend or season, and a multiplicative trend no additive season (the combinations statsforecast's
      `ets_f` forbids). `spec` is Python's str() of the given model.

Cost: once per construction (a three-letter string), outside every loop. Python-free.
"""


def ets_spec_check(spec: String, damped: Int, period: Int) raises -> List[Int]:
    """The ETS specification rule of the constructor (module note); damped 0 no, 1 yes, 2 both."""
    if spec.byte_length() != 3:
        raise Error("ValueError: ETS: model is three letters, error / trend / season")
    var error = String("AMZ").find(String(spec[byte=0:1]))
    var trend = String("NAMZ").find(String(spec[byte=1:2]))
    var season = String("NAMZ").find(String(spec[byte=2:3]))
    if error < 0 or trend < 0 or season < 0:
        raise Error("ValueError: ETS: invalid model (error A|M|Z, trend N|A|M|Z, season N|A|M|Z)")
    if damped == 1 and trend == 0:
        raise Error("ValueError: ETS: a damped model needs a trend")
    if (season == 1 or season == 2) and period == 1:
        raise Error("ValueError: ETS: Nonseasonal data (a seasonal model needs season_length > 1)")
    if season != 0 and period > 58:
        raise Error("NotImplementedError: ETS: season_length above 58 is not implemented (Nelder-Mead over at most 63 "
            + "coordinates)")
    if error == 0 and season == 2:
        raise Error("ValueError: ETS: Forbidden model combination (additive errors with a multiplicative season)")
    if error == 0 and trend == 2:
        raise Error("ValueError: ETS: Forbidden model combination (additive errors with a multiplicative trend)")
    if error == 1 and trend == 2 and season == 1:
        raise Error("ValueError: ETS: Forbidden model combination (a multiplicative trend with an additive season)")
    var codes: List[Int] = [error, trend + (4 if damped == 2 and trend != 0 else 0), season]
    return codes^

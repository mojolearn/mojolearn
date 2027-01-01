# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF THE FRONT'S FAMILY SEAMS (lane untangle-front, 2026-12-09): the names and the one type the shared core
needs to call a family through core/seam_door_family.mojo and core/seam_capi_results.mojo, moved unchanged out of the
family modules that define them (each imports its words back):

  SEQUENTIAL_LAYERS_QUERY   autograd/sequential_layers_result.mojo (Sequential.layers' method query)
  CAUSAL_BLOCKS_NAME        transformer/causal_blocks_result.mojo (CausalLM.blocks' RESULT attribute)
  conformal_held_names      conformal/conformal_held_result.mojo (the conformal classes' held-model attributes)
  PrepSplitsHeld            x_prep/prep_target_splits.mojo (a TargetEncoder fit's splits, held in the door's frame)

Both forms of a seam module (the single library's direct call and the split front's unit call) name them, so they
live in neither form: one definition each. Words and one small struct; nothing here calls family code."""
from core.msel_split_words import MselSides


#: The method's query (autograd/sequential_admit.mojo SEQ_QUERY_LAYERS).
comptime SEQUENTIAL_LAYERS_QUERY = 107

#: The RESULT attribute's name (Python's property) and the method whose body makes each item.
comptime CAUSAL_BLOCKS_NAME = "blocks"


def conformal_held_names(name: String) -> Bool:
    """True for the held-model attributes this file serves."""
    return name == "estimator_" or name == "estimators_" or name == "residual_estimator_"


struct PrepSplitsHeld(Movable):
    """The splits handed to one fit (owned by the door's frame for the whole fit: `call.column_index` points into
    `rows`, whose words point into `sides`)."""
    var sides: MselSides
    var rows: List[Int64]

    def __init__(out self):
        self.sides = MselSides()
        self.rows = List[Int64]()

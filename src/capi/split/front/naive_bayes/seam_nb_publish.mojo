# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""naive_bayes/seam_nb_publish.mojo IN A SPLIT BUILD (lane untangle-classical, 2026-12-09; staged over it by
tools/ops/capi_split.py, overlay "naive_bayes/seam_nb_publish.mojo"): the same names, each publication made by the
prob unit (capi/split/unit_prob.mojo answers SEAM_PROB_NB_PUBLISH / SEAM_PROB_DA_PUBLISH with the direct call).
Once per transport publication. Imports no NaiveBayes or Discriminant module."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_PROB
from core.seam_ids_prob import SEAM_PROB_NB_PUBLISH, SEAM_PROB_DA_PUBLISH


def prob_naive_bayes_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    var addresses = List[Int]()
    var ints: List[Int] = [mode, vendor, publisher]
    _ = split_unit_seam(SPLIT_UNIT_PROB, SEAM_PROB_NB_PUBLISH, addresses, ints^)


def prob_discriminant_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    var addresses = List[Int]()
    var ints: List[Int] = [mode, vendor, publisher]
    _ = split_unit_seam(SPLIT_UNIT_PROB, SEAM_PROB_DA_PUBLISH, addresses, ints^)

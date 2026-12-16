# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NAIVEBAYES AND DISCRIMINANT MEMBER PUBLICATIONS, ASKED OF THE PROB UNIT (lane untangle-classical, 2026-12-09).
The x_prep transport (x_prep/transport_host.mojo, x_prep/transport_device.mojo) publishes the two member tables under
its own key when it publishes itself: the members run their programs through the transport entry their route
carries.

In the single library each function here is the publication itself, inlined (@always_inline: the same call the
transport made before, no call added). A split build stages capi/split/front/naive_bayes/seam_nb_publish.mojo over
this file: the same names, each one SPLIT_OP_SEAM call to the prob unit (capi/split/unit_prob.mojo), which publishes
its own compiled member table; the slots are named shared slots (core/member_families.mojo `_member_slots`): one
value per process, whichever binary writes it. So the prep unit compiles none of the NaiveBayes / Discriminant code.

COST (Care): once per transport publication (once per column in the process's life). Ids: core/seam_ids_prob.mojo.
"""
from core.seam_ids_prob import SEAM_PROB_NB_PUBLISH, SEAM_PROB_DA_PUBLISH
from naive_bayes.naive_bayes_member import naive_bayes_member_publish
from naive_bayes.discriminant_member import discriminant_member_publish


@always_inline
def prob_naive_bayes_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """naive_bayes/naive_bayes_member.mojo `naive_bayes_member_publish`."""
    naive_bayes_member_publish(mode, vendor, publisher)


@always_inline
def prob_discriminant_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """naive_bayes/discriminant_member.mojo `discriminant_member_publish`."""
    discriminant_member_publish(mode, vendor, publisher)

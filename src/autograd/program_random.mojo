# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Which operations of a captured program draw random numbers: one question over an operation's code, a leaf with no
# import, so that the guard of a program handed on as a rule (autograd/nn_cbw.mojo, compiled into every unit that states
# one) asks it without the replay's metadata. How a stream is numbered: autograd/program_replay_metadata.mojo.


@always_inline
def program_node_random(c: Int) -> Bool:
    """THE ONE RULE for a captured node whose last integer is a random key a training replay advances: dropout
    (21), the scans over a captured cell (118, 120) and a checkpointed segment (119), randn_like (242, lane scvi-1),
    gamma_sample and poisson_sample (246, 247, lane scvi-2), dmpnn (301, lane gnn-edge-1: its last integer is its
    dropout counter). Program.fit's prepared replay (autograd/program_replay_metadata.mojo PreparedReplayNode) and the
    partitioned plan (autograd/partition_plan.mojo PartitionPlan.schedule, lane scvi-2) both resolve it once per node when
    they are built (never per step). Compares: a code below 118 takes two, 118..120 three, 121..241 four (each as before
    lane scvi-2); 242 (scvi-1's, this wave) and the codes above it one to three more (merge-wave-4: 301 is tested only
    after 246..247 has failed, so no code up to 247 pays it). Lane onnx-ops-5: bernoulli (248, ints [seed lo, seed
    hi, counter]) joins 246..247's range test (the bound moves from 247 to 248: no code pays a compare more).
    Every one but the scans and the segment (118..120) keeps its seed's low and high words before that last integer."""
    return c == 21 or (c >= 118 and (c <= 120 or (c >= 242 and (c == 242 or (c >= 246 and (c <= 248 or c == 301))))))

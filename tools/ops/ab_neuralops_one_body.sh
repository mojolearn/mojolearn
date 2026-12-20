#!/usr/bin/env bash
# RUN OWED (lane nf-leftovers-2, 2026-12-02): the NVIDIA L40S A/B that decides the two remaining "one body" merges of
# the neural-operator family (neuralops/REGISTRATION.md section 6). Both sides are measured winners of their own
# lanes, so neither is deleted on reasoning (AGENTS.md "A measured winner is never deleted on reasoning"): the merge
# lane writes the B arm behind its define, default off, and this A/B decides it.
#
#   MOJOLEARN_NEURAL_FAST_EDGE_ONE_BODY   ops.Session nn_conv / dmpnn (autograd/gnn_edge.mojo) run the edge network
#                                         of mojolearn.neuralops (neuralops/no_cells.mojo edge_matvec_point,
#                                         edge_outer_point and the NO_AGG folds) through the executor's OP_NGK_STEP
#                                         (autograd/nn_graph_ops.mojo) instead of their own bodies
#   MOJOLEARN_NEURAL_FAST_GRU_ONE_BODY    the neural family's GRU / LSTM cells (autograd/rules_recurrent.mojo
#                                         rnn_scan_op's cell bodies) call neuralops/no_cells.mojo gru_gate_point /
#                                         lstm_gate_point and their backward points
#
# A arm: the define off (today's code). B arm: the define on. Rows: the lanes that run each path, timed on the same
# box in the same job (AGENTS.md "Times are compared only on the same box"), quality beside every time.
# The B arms are NOT written yet: this script refuses until the merge lane has added both defines.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
for d in MOJOLEARN_NEURAL_FAST_EDGE_ONE_BODY MOJOLEARN_NEURAL_FAST_GRU_ONE_BODY; do
  if ! grep -rqs "$d" autograd neuralops; then
    echo "ab_neuralops_one_body: $d is not in the code yet (the merge lane writes the B arm first)" >&2
    exit 2
  fi
done
BRANCH="${1:?usage: tools/ops/ab_neuralops_one_body.sh <branch with both B arms>}"
# one build covers both arms (each define off = A, on = B), timed by the A/B loop mode (tools/ab_loop.py, AGENTS.md
# "Candidate evaluation") on the rows that run each path: the GNN ops (ops-gnn-nn-conv, ops-gnn-dmpnn), the
# neuralops message-passing network (fn-neuralops-mpnn), the recurrent Sequential lanes and estimators (sequence-gru,
# sequence-lstm, sequence-composed-recurrent)
for D in MOJOLEARN_NEURAL_FAST_EDGE_ONE_BODY MOJOLEARN_NEURAL_FAST_GRU_ONE_BODY; do
  "$(cd "$(dirname "$0")" && pwd)/lq" add nv CMD "$BRANCH" "ab-${D,,}" \
    "python3 tools/ab_loop.py --define $D --lanes ops-gnn-nn-conv,ops-gnn-dmpnn,fn-neuralops-mpnn,sequence-gru,sequence-lstm,sequence-composed-recurrent"
done

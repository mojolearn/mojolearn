"""THE CNN LANE'S HOST SURFACE FRAGMENT.

Owned by the `cnn` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The names this lane may declare are its own:

  GPU_BINDINGS          ("_mojolearn_x_cnn",) once bindings/build_x_cnn.sh builds
                        it; every packaging list then carries it
                        (`host_surface.py --expansion-gpu-bindings`)
  FAMILIES              (dict(family="x_cnn", binding="_mojolearn_x_cnn_host",
                        routes="_mojolearn_x_cnn", ...),), the same keys as a
                        family in host_surface.FAMILIES
  TRAINING_LANE_NAMES   {lane: "the name the docs use"} for the family's training_lanes
  PUBLIC_PENDING_LANES  {lane: "no reference"} until a release record admits it
"""
GPU_BINDINGS = ("_mojolearn_x_cnn",)
FAMILIES = (
    dict(
        family="x_cnn",
        binding="_mojolearn_x_cnn_host",
        routes="_mojolearn_x_cnn",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("x-cnn-conv2d", "x-cnn-conv1d", "x-cnn-pool", "x-cnn-trainer", "x-cnn-batchnorm",
                        "x-cnn-dropout2d", "x-cnn-globalpool", "x-cnn-resnet-block",
                        "x-cnn-gcn", "x-cnn-sage", "x-cnn-conv-options",
                        "x-cnn-pool-options", "x-cnn-bn-options",
                        "x-cnn-gnn-options", "x-cnn-gnn-disabled-options", "x-cnn-trainer-options",
                        # lane verify-coverage-20261024: the layer fit methods and
                        # CNNClassifier.predict (tools/identity_lanes/public_cnn_methods.py)
                        "public-cnn-layer-fit", "public-cnn-classifier-predict",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "nn-ep-cnn-fits",
                        "nn-ep-cnn-layers",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("Conv2d", "Conv1d", "MaxPool2d", "AvgPool2d", "MaxPool1d", "AvgPool1d", "CNNClassifier", "BatchNorm2d", "BatchNorm1d", "Dropout2d",
                 "AdaptiveAvgPool2d", "AdaptiveMaxPool2d", "BasicBlock", "GCNConv", "SAGEConv"),
        display="the CNN layers (conv, pooling, normalization) and the small CNN trainer",
        # lane nf-neural-ops (2026-12-01): x_cnn/ops.mojo's graph bodies are neuralops/no_graph_fold.mojo's
        host_modules=("x_cnn/ops.mojo", "x_cnn/host/ops_host.mojo", "x_cnn/host/gemm_host.mojo",
                      "neuralops/no_fold.mojo", "neuralops/no_graph_fold.mojo"),
        exports=(
            "x_cnn_host_numeric_mode", "x_cnn_host_vendor", "x_cnn_host_column", "x_cnn_host_sabotage",
            "x_cnn_gemm", "x_cnn_conv2d_forward", "x_cnn_conv2d_backward", "x_cnn_conv_shape",
            "x_cnn_pool_shape", "x_cnn_maxpool2d_forward", "x_cnn_maxpool2d_backward",
            "x_cnn_avgpool2d_forward", "x_cnn_avgpool2d_backward",
            "x_cnn_relu_forward", "x_cnn_relu_backward", "x_cnn_add", "x_cnn_linear_forward",
            "x_cnn_linear_backward",
            "x_cnn_batchnorm_forward", "x_cnn_batchnorm_backward", "x_cnn_dropout2d", "x_cnn_mul",
            "x_cnn_spmm", "x_cnn_gcn_norm", "x_cnn_pad2d_forward", "x_cnn_pad2d_backward",
            "x_cnn_adaptive_pool", "x_cnn_graph_op",
            "x_cnn_vendor",
            "x_cnn_res_alloc", "x_cnn_res_free", "x_cnn_res_upload", "x_cnn_res_download",
            "x_cnn_conv_block_forward_r", "x_cnn_conv_block_backward_r", "x_cnn_linear_forward_r",
            "x_cnn_linear_backward_r", "x_cnn_softmax_xent_r", "x_cnn_sgd_r", "x_cnn_adam_r",
            "x_cnn_idn2_flags",
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
            "x_cnn_csr_build", "x_cnn_gcn_loops", "x_cnn_bounded_im2col",
            "x_cnn_perm_gather", "x_cnn_vals_t",
            # lane m1-followups-misc: the graph layers' host-form backward on the tape
            "x_cnn_gcn_backward_t", "x_cnn_sage_backward_t",
            "x_cnn_neural_tape_budget_bytes", "x_cnn_numerical_profile",
        ),
        gate="tools/identity_break.py (tools/algos_lane_check.sh)",
        wheel_note="Ships: the CNN lane's CPU route (convolution, pooling, normalization, the CNN trainer, graph convolution).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "x-cnn-conv2d": "Conv2d forward and backward",
    "x-cnn-conv1d": "Conv1d forward and backward",
    "x-cnn-pool": "MaxPool and AvgPool (1d, 2d) forward and backward",
    "x-cnn-trainer": "the small CNN trainer (CNNClassifier)",
    "x-cnn-batchnorm": "BatchNorm2d / BatchNorm1d forward and backward",
    "x-cnn-dropout2d": "Dropout2d (Philox channel mask)",
    "x-cnn-globalpool": "global and adaptive average / max pooling",
    "x-cnn-resnet-block": "the ResNet BasicBlock forward and backward",
    "x-cnn-gcn": "GCNConv (PyG) forward and backward",
    "x-cnn-sage": "SAGEConv (PyG) forward and backward",
    "x-cnn-conv-options": "Conv2d padding modes, same/valid padding and groups",
    "x-cnn-pool-options": "pooling ceil_mode and divisor_override",
    "x-cnn-bn-options": "BatchNorm momentum=None and track_running_stats=False",
    "x-cnn-gnn-options": "SAGEConv max aggregation, normalize and project",
    "x-cnn-gnn-disabled-options": "GCN without self loops or normalization, SAGE without root weights",
    "x-cnn-trainer-options": "CNNClassifier Adam, AdamW, Nesterov and dampened SGD",
    "public-cnn-layer-fit": "Conv1d, Conv2d, BatchNorm1d and BatchNorm2d fit",
    "public-cnn-classifier-predict": "CNNClassifier predict and predict_proba",
    # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table (RECORD OWED)
    "nn-ep-cnn-fits": "MaxPool1d, AvgPool1d, MaxPool2d: fits",
    "nn-ep-cnn-layers": "Conv1d, Conv2d, BatchNorm1d: layers",
}
PUBLIC_PENDING_LANES = {
    "x-cnn-gnn-disabled-options": "no reference",
    "public-cnn-layer-fit": "unwatched",
    "public-cnn-classifier-predict": "unwatched",
    }

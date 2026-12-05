"""THE NEURALOPS LANE'S HOST SURFACE FRAGMENT (lane nf-neural-ops, 2026-12-01). Lands as
bindings/mojolearn/_surface_neuralops.py (neuralops/REGISTRATION.md).

Owned by the `neuralops` expansion lane and merged by host_surface.py at import (`EXPANSION_LANES`). Literal data
only: no imports, no calls but dict(...). The lane's GPU binding is `_mojolearn_x_neuralops`
(bindings/build_x_neuralops.sh) and its host family `x_neuralops` (`_mojolearn_x_neuralops_host`,
bindings/build_x_neuralops_host.sh): `mojolearn.neuralops`, every layer on the device and on the host column from
the same body (neuralops/).
"""
GPU_BINDINGS = ("_mojolearn_x_neuralops",)
FAMILIES = (
    dict(
        family="x_neuralops",
        binding="_mojolearn_x_neuralops_host",
        routes="_mojolearn_x_neuralops",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "fn-neuralops-graph",
            "fn-neuralops-gat",
            "fn-neuralops-mpnn",
            "fn-neuralops-operators",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "neuralops.gcn_conv", "neuralops.gcn_conv_backward", "neuralops.sage_conv",
            "neuralops.sage_conv_backward", "neuralops.gat_conv", "neuralops.gat_conv_backward",
            "neuralops.gin_conv", "neuralops.gin_conv_backward", "neuralops.mpnn", "neuralops.mpnn_backward",
            "neuralops.spectral_conv1d", "neuralops.spectral_conv1d_backward", "neuralops.spectral_conv2d",
            "neuralops.spectral_conv2d_backward", "neuralops.deeponet",
            "neuralops.deeponet_backward",
        ),
        display="the graph layers, the molecular message-passing network and the neural operators of "
                "mojolearn.neuralops",
        host_modules=(
            "neuralops/no_fold.mojo", "neuralops/no_graph_fold.mojo", "neuralops/no_graph_build.mojo",
            "neuralops/no_cells.mojo", "neuralops/no_body.mojo", "neuralops/no_plan.mojo",
            "gemm/checks/gemm_oracle.mojo", "gemm/host/gemm_oracle.mojo", "gemm/contract.mojo",
            "gemm/checks/gemm_fold.mojo", "checks/rtf_seam.mojo",
            "neuralops/host/no_host.mojo", "pde/neuralops_spectral.mojo", "pde/pde_body.mojo",
            "chem/neuralops_features.mojo", "chem/graph.mojo",
            "x_fft/fft_body.mojo", "x_fft/fft_plan.mojo", "x_fft/host/fft_host.mojo", "x_fft/fft_tables.mojo",
        ),
        exports=(
            "x_neuralops_host_numeric_mode", "x_neuralops_host_vendor", "x_neuralops_host_column",
            "x_neuralops_host_sabotage", "x_neuralops_call", "x_neuralops_run", "neuralops_native_api_v1",
            "x_neuralops_numeric_mode", "x_neuralops_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the CPU route of mojolearn.neuralops (every layer on an installed CPU).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-neuralops-graph": "gcn_conv, sage_conv and gin_conv forward and backward: self loops added and kept, edge "
                          "weights, an isolated node, a node with no incoming edge",
    "fn-neuralops-gat": "gat_conv forward and backward: one and three heads, concatenated and averaged, with and "
                        "without self loops",
    "fn-neuralops-mpnn": "mpnn and mpnn_backward (edge network, GRU, Set2Set) over a hand-made molecular graph "
                         "record (two molecules, every bond type): mean and add aggregation, zero to two rounds",
    "fn-neuralops-operators": "spectral_conv1d, spectral_conv2d and deeponet forward and backward: radix and "
                              "Bluestein lengths, relu and tanh nets",
}
PUBLIC_PENDING_LANES = {
    "fn-neuralops-graph": "no reference",
    "fn-neuralops-gat": "no reference",
    "fn-neuralops-mpnn": "no reference",
    "fn-neuralops-operators": "no reference",
}

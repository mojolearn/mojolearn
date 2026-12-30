# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The operation codes and word layouts of the convolution family's entry. Words only.

The entry is `x_cnn/entry_runs.mojo` `x_cnn_entry_v1` on a GPU column and
`x_cnn/host/entry_runs_host.mojo` `x_cnn_host_entry_v1` on the CPU column, a
dispatch over the operations below; a layer holds the one its unit resolved
(autograd/seam_nnrt_entries.mojo `nnrt_entry_xcnn`). (The slots per tier and
vendor it was published in went with the separate images: docs/TOMBSTONES.md
NEURAL_ENTRY_TABLES.)

A call is the descriptor shape of `core/native_descriptor_abi.mojo`:
`operation` (an `XC_*` code), a span of addresses, a span of integers and a
span of Float64 scalars (only the dropout operations read one: the drop
probability). The addresses and integers are those of the operation's former
Python entry (`x_cnn_<name>`), in its order: the addresses (host addresses
or `x_cnn_res_alloc` handles) as listed, then the integer parameters. A `_m`
operation's integers start with its residency word (`dev`), then its
parameters. The resident-array operations take the handle first:
RES_ALLOC / RES_ALLOC_NOFILL ints [n] -> handle; RES_FREE addrs [h];
RES_UPLOAD addrs [h, src] ints [n]; RES_DOWNLOAD addrs [h, dst] ints [n];
CSR_UPLOAD addrs [csr] ints [n, F, nnz, mode] -> handle. The result is the
count the Python entry returned (a handle for the allocations, K for
GCN_LOOPS). The caller owns every buffer until the synchronous call returns.

A column without an operation (the CPU column has no `_m` operation and no
CSR_UPLOAD) refuses it by name. Adding an operation appends a code.
"""

comptime XC_RES_ALLOC = 0
comptime XC_RES_ALLOC_NOFILL = 1
comptime XC_RES_FREE = 2
comptime XC_RES_UPLOAD = 3
comptime XC_RES_DOWNLOAD = 4
comptime XC_GEMM = 5
comptime XC_CONV2D_FORWARD = 6
comptime XC_CONV2D_BACKWARD = 7
comptime XC_MAXPOOL2D_FORWARD = 8
comptime XC_MAXPOOL2D_BACKWARD = 9
comptime XC_AVGPOOL2D_FORWARD = 10
comptime XC_AVGPOOL2D_BACKWARD = 11
comptime XC_RELU_FORWARD = 12
comptime XC_RELU_BACKWARD = 13
comptime XC_ADD = 14
comptime XC_MUL = 15
comptime XC_LINEAR_FORWARD = 16
comptime XC_LINEAR_BACKWARD = 17
comptime XC_BATCHNORM_FORWARD = 18
comptime XC_BATCHNORM_BACKWARD = 19
comptime XC_DROPOUT2D = 20
comptime XC_SPMM = 21
comptime XC_GCN_NORM = 22
comptime XC_PAD2D_FORWARD = 23
comptime XC_PAD2D_BACKWARD = 24
comptime XC_ADAPTIVE_POOL = 25
comptime XC_GRAPH_OP = 26
comptime XC_CSR_BUILD = 27
comptime XC_CSR_UPLOAD = 28
comptime XC_PERM_GATHER = 29
comptime XC_VALS_T = 30
comptime XC_GCN_LOOPS = 31
comptime XC_GCN_BACKWARD_T = 32
comptime XC_SAGE_BACKWARD_T = 33
comptime XC_GEMM_M = 34
comptime XC_CONV2D_FORWARD_M = 35
comptime XC_CONV2D_BACKWARD_M = 36
comptime XC_MAXPOOL2D_FORWARD_M = 37
comptime XC_MAXPOOL2D_BACKWARD_M = 38
comptime XC_AVGPOOL2D_FORWARD_M = 39
comptime XC_AVGPOOL2D_BACKWARD_M = 40
comptime XC_MAP2_M = 41
comptime XC_LINEAR_FORWARD_M = 42
comptime XC_BATCHNORM_FORWARD_M = 43
comptime XC_BATCHNORM_BACKWARD_M = 44
comptime XC_DROPOUT2D_M = 45
comptime XC_SPMM_M = 46
comptime XC_ADAPTIVE_POOL_M = 47
comptime XC_GRAPH_OP_M = 48
comptime XC_GCN_NORM_M = 49
comptime XC_PAD2D_M = 50
comptime XC_CHAN_COPY_M = 51
comptime XC_OP_COUNT = 52


def xcnn_op_name(op: Int) -> String:
    """The former Python entry name of an operation (refusal text)."""
    if op == XC_RES_ALLOC:
        return "x_cnn_res_alloc"
    if op == XC_RES_ALLOC_NOFILL:
        return "x_cnn_res_alloc_nofill"
    if op == XC_RES_FREE:
        return "x_cnn_res_free"
    if op == XC_RES_UPLOAD:
        return "x_cnn_res_upload"
    if op == XC_RES_DOWNLOAD:
        return "x_cnn_res_download"
    if op == XC_GEMM:
        return "x_cnn_gemm"
    if op == XC_CONV2D_FORWARD:
        return "x_cnn_conv2d_forward"
    if op == XC_CONV2D_BACKWARD:
        return "x_cnn_conv2d_backward"
    if op == XC_MAXPOOL2D_FORWARD:
        return "x_cnn_maxpool2d_forward"
    if op == XC_MAXPOOL2D_BACKWARD:
        return "x_cnn_maxpool2d_backward"
    if op == XC_AVGPOOL2D_FORWARD:
        return "x_cnn_avgpool2d_forward"
    if op == XC_AVGPOOL2D_BACKWARD:
        return "x_cnn_avgpool2d_backward"
    if op == XC_RELU_FORWARD:
        return "x_cnn_relu_forward"
    if op == XC_RELU_BACKWARD:
        return "x_cnn_relu_backward"
    if op == XC_ADD:
        return "x_cnn_add"
    if op == XC_MUL:
        return "x_cnn_mul"
    if op == XC_LINEAR_FORWARD:
        return "x_cnn_linear_forward"
    if op == XC_LINEAR_BACKWARD:
        return "x_cnn_linear_backward"
    if op == XC_BATCHNORM_FORWARD:
        return "x_cnn_batchnorm_forward"
    if op == XC_BATCHNORM_BACKWARD:
        return "x_cnn_batchnorm_backward"
    if op == XC_DROPOUT2D:
        return "x_cnn_dropout2d"
    if op == XC_SPMM:
        return "x_cnn_spmm"
    if op == XC_GCN_NORM:
        return "x_cnn_gcn_norm"
    if op == XC_PAD2D_FORWARD:
        return "x_cnn_pad2d_forward"
    if op == XC_PAD2D_BACKWARD:
        return "x_cnn_pad2d_backward"
    if op == XC_ADAPTIVE_POOL:
        return "x_cnn_adaptive_pool"
    if op == XC_GRAPH_OP:
        return "x_cnn_graph_op"
    if op == XC_CSR_BUILD:
        return "x_cnn_csr_build"
    if op == XC_CSR_UPLOAD:
        return "x_cnn_csr_upload"
    if op == XC_PERM_GATHER:
        return "x_cnn_perm_gather"
    if op == XC_VALS_T:
        return "x_cnn_vals_t"
    if op == XC_GCN_LOOPS:
        return "x_cnn_gcn_loops"
    if op == XC_GCN_BACKWARD_T:
        return "x_cnn_gcn_backward_t"
    if op == XC_SAGE_BACKWARD_T:
        return "x_cnn_sage_backward_t"
    if op == XC_GEMM_M:
        return "x_cnn_gemm_m"
    if op == XC_CONV2D_FORWARD_M:
        return "x_cnn_conv2d_forward_m"
    if op == XC_CONV2D_BACKWARD_M:
        return "x_cnn_conv2d_backward_m"
    if op == XC_MAXPOOL2D_FORWARD_M:
        return "x_cnn_maxpool2d_forward_m"
    if op == XC_MAXPOOL2D_BACKWARD_M:
        return "x_cnn_maxpool2d_backward_m"
    if op == XC_AVGPOOL2D_FORWARD_M:
        return "x_cnn_avgpool2d_forward_m"
    if op == XC_AVGPOOL2D_BACKWARD_M:
        return "x_cnn_avgpool2d_backward_m"
    if op == XC_MAP2_M:
        return "x_cnn_map2_m"
    if op == XC_LINEAR_FORWARD_M:
        return "x_cnn_linear_forward_m"
    if op == XC_BATCHNORM_FORWARD_M:
        return "x_cnn_batchnorm_forward_m"
    if op == XC_BATCHNORM_BACKWARD_M:
        return "x_cnn_batchnorm_backward_m"
    if op == XC_DROPOUT2D_M:
        return "x_cnn_dropout2d_m"
    if op == XC_SPMM_M:
        return "x_cnn_spmm_m"
    if op == XC_ADAPTIVE_POOL_M:
        return "x_cnn_adaptive_pool_m"
    if op == XC_GRAPH_OP_M:
        return "x_cnn_graph_op_m"
    if op == XC_GCN_NORM_M:
        return "x_cnn_gcn_norm_m"
    if op == XC_PAD2D_M:
        return "x_cnn_pad2d_m"
    if op == XC_CHAN_COPY_M:
        return "x_cnn_chan_copy_m"
    return "x_cnn operation " + String(op)

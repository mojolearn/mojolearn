# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Dump the implemented Mamba-3 base-prefill backward boundary."""

from std.memory import bitcast
from std.os import getenv

from max.gpu.host import DeviceContext
from checks.numerics import numeric_mode_name
from max.gpu import block_idx, block_dim, thread_idx
from mamba.impl.ops.mamba3_siso import m3_angle_rate

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.identity_trace import IdentityTrace
from autograd.kernels.mamba3_proj import (
    PROJ3_IN, PROJ3_OUT,
    RED3_D, RED3_NORM_W,
    RED3_DT_BIAS,
    RED3_BNORM_W, RED3_CNORM_W, RED3_B_BIAS, RED3_C_BIAS,
    mamba3_backward_ones_floats,
    mamba3_backward_proj_a_into,
    mamba3_backward_proj_b_into,
    mamba3_backward_reduce_into,
    mamba3_backward_workspace_max_floats,
)
from mamba.checks.mamba3_fixture import (
    M3_CHUNK_SIZE,
    M3_D_STATE,
    M3_HEADDIM,
    M3_NUM_ROPE_ANGLES,
    m3_case_weights,
    m3_case_x,
    m3_corpus_case,
)
from mamba.impl.modules.mamba3 import (
    Mamba3DeviceStages,
    Mamba3DeviceWeights,
    allocate_inference_cache,
    mamba3_block_forward,
)
from autograd.kernels.mamba3 import (
    mamba3_beta_join_kernel,
    mamba3_backward_gate_skip_into,
    mamba3_backward_qkdot_into,
    mamba3_backward_s16_s15_into,
    mamba3_backward_join_rotary_into,
    mamba3_backward_join_current_into,
    mamba3_backward_angle_into,
    mamba3_angle_suffix_sums_cells,
    mamba3_backward_dt_partial_into,
    mamba3_backward_seg_adt_into,
    mamba3_backward_adt_product_into,
    mamba3_backward_s17_state_into,
    mamba3_backward_s17_operands_into,
    mamba3_backward_join_s16_s17_into,
    mamba3_backward_s15_only_into,
    mamba3_backward_rotary_only_into,
    mamba3_backward_dacs_to_adt_into,
    mamba3_backward_join_two_into,
    mamba3_backward_a_heavy_tail_into,
    mamba3_backward_bcnorm_into,
    mamba3_backward_pack_in_proj_into,
    mamba3_backward_block_norm_into,
)
from mamba.impl.modeling.modeling_mamba import (
    mamba_download,
    mamba_upload,
    mamba_zeros,
)


def _capture_angle_rate_kernel(
    rate: MutPointer[Float32, MutAnyOrigin],
    projection: MutPointer[Float32, MutAnyOrigin],
    rows_in: Int32, width_in: Int32, column_in: Int32,
):
    var cell = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if cell < Int(rows_in) * M3_NUM_ROPE_ANGLES:
        var row = cell // M3_NUM_ROPE_ANGLES
        var angle = cell % M3_NUM_ROPE_ANGLES
        rate.unsafe_store(cell, m3_angle_rate(projection.unsafe_load(row * Int(width_in) + Int(column_in) + angle)))


def _objective_cotangent(n: Int) -> List[Float32]:
    """Derivative of signed_dyadic_weight_v1, exactly representable in f32."""
    var out = List[Float32]()
    for i in range(n):
        var numerator = (i * 37 + 11) % 31 - 15
        if numerator == 0:
            numerator = 1
        out.append(Float32(numerator) / 16.0)
    return out^


def _write_f32(path: String, values: List[Float32]) raises:
    var bytes = List[UInt8]()
    for i in range(len(values)):
        var u = bitcast[DType.uint32](values[i])
        bytes.append(UInt8(Int(u & UInt32(0xFF))))
        bytes.append(UInt8(Int((u >> UInt32(8)) & UInt32(0xFF))))
        bytes.append(UInt8(Int((u >> UInt32(16)) & UInt32(0xFF))))
        bytes.append(UInt8(Int((u >> UInt32(24)) & UInt32(0xFF))))
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))


def _check_scale_chain(ctx: DeviceContext) raises:
    # Exact dyadic two-token VJP. The scale branch is live at token zero
    # even though no shifted beta reaches it. The next token receives both.
    var qdt_values: List[Float32] = [5, 7]
    var qtrap_values: List[Float32] = [11, 13]
    var scale_values: List[Float32] = [4, 8]
    var dt_values: List[Float32] = [2, 3]
    var sigma_values: List[Float32] = [0.25, 0.5]
    var qdt = mamba_upload(ctx, qdt_values)
    var qtrap = mamba_upload(ctx, qtrap_values)
    var qgamma = mamba_zeros(ctx, 2)
    var scale = mamba_upload(ctx, scale_values)
    var beta = mamba_upload(ctx, scale_values)
    var dt = mamba_upload(ctx, dt_values)
    var sigma = mamba_upload(ctx, sigma_values)
    var out_gamma = mamba_zeros(ctx, 2)
    var out_dt = mamba_zeros(ctx, 2)
    var out_trap = mamba_zeros(ctx, 2)
    ctx.enqueue_function[mamba3_beta_join_kernel](
        out_gamma.unsafe_ptr(), out_dt.unsafe_ptr(), out_trap.unsafe_ptr(),
        qgamma.unsafe_ptr(), scale.unsafe_ptr(), qdt.unsafe_ptr(),
        qtrap.unsafe_ptr(), beta.unsafe_ptr(), dt.unsafe_ptr(), sigma.unsafe_ptr(),
        Int32(1), Int32(2), Int32(1), grid_dim=(1, 1, 1), block_dim=(32, 1, 1),
    )
    var got_dt = mamba_download(ctx, out_dt, 2)
    var got_trap = mamba_download(ctx, out_trap, 2)
    _ = qdt^
    _ = qtrap^
    _ = qgamma^
    _ = scale^
    _ = beta^
    _ = dt^
    _ = sigma^
    _ = out_gamma^
    if got_dt[0] != 6 or got_dt[1] != 13 or got_trap[0] != 12.5 or got_trap[1] != 16:
        raise Error("Mamba3 scale/gamma chain-rule regression")
    print("MAMBA3 SCALE CHAIN PASS: first-token gamma and shifted beta")


def main() raises:
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        raise Error(
            "mamba3_backward_tail_dump is the pinned IDENTICAL boundary; "
            + "FAST backward is not implemented and must not be mislabeled"
        )
    var output = String(getenv("MOJOLEARN_MAMBA_GRAD_DUMP"))
    if output == "":
        raise Error("set MOJOLEARN_MAMBA_GRAD_DUMP to an existing directory")

    var case_k = 1
    var case_name = String("m3_base_b2_l4_d32")
    var requested_case = String(getenv("MOJOLEARN_MAMBA3_GRAD_CASE"))
    if requested_case != "":
        if requested_case != "m3_base_b1_l65_d64":
            raise Error(
                "MOJOLEARN_MAMBA3_GRAD_CASE supports only "
                + "m3_base_b1_l65_d64"
            )
        case_k = 5
        case_name = requested_case
    var fixture = m3_corpus_case(case_k)
    var weights = m3_case_weights(case_k)
    var dims = weights.dims.copy()
    var m = fixture.b * fixture.l
    var ctx = DeviceContext()
    _check_scale_chain(ctx)
    var device_weights = Mamba3DeviceWeights(ctx, weights)
    var state = allocate_inference_cache(ctx, fixture.b, dims)
    var stages = Mamba3DeviceStages(ctx, fixture.b, fixture.l, 0, dims)
    var x = mamba_upload(ctx, m3_case_x(case_k))
    var trace = IdentityTrace.disabled()
    mamba3_block_forward(
        ctx, stages, state, device_weights, x, fixture.b, fixture.l,
        trace, String("m3.backward.tail"),
    )

    # residual.out = x + out_proj, hence the objective cotangent reaches the
    # projection unchanged.  This boundary intentionally stops at gate.out.
    var d_output = mamba_upload(
        ctx, _objective_cotangent(m * dims.d_model)
    )
    var d_gate = mamba_zeros(ctx, m * dims.d_inner)
    var d_weight = mamba_zeros(ctx, dims.d_model * dims.d_inner)
    var workspace = mamba_zeros(
        ctx, mamba3_backward_workspace_max_floats(dims, m)
    )
    mamba3_backward_proj_a_into(
        ctx, d_gate, d_output, device_weights.w_out, workspace,
        PROJ3_OUT, dims, m,
    )
    mamba3_backward_proj_b_into(
        ctx, d_weight, d_output, stages.gate_out, workspace,
        PROJ3_OUT, dims, m,
    )
    var tail_cells = m * dims.d_inner
    var head_cells = m * dims.nheads
    var d_skip = mamba_zeros(ctx, tail_cells)
    var d_z = mamba_zeros(ctx, tail_cells)
    var d_v = mamba_zeros(ctx, tail_cells)
    var d_qkdot = mamba_zeros(ctx, head_cells)
    var d_d_product = mamba_zeros(ctx, head_cells)
    var d_d = mamba_zeros(ctx, dims.nheads)
    var ones = mamba_zeros(ctx, mamba3_backward_ones_floats(m))
    ones.enqueue_fill(Float32(1.0))
    mamba3_backward_gate_skip_into(
        ctx, d_skip, d_z, d_v, d_qkdot, d_d_product, d_gate,
        stages.skip_out, stages.qkdot, stages.in_proj,
        device_weights.d_skip, dims, m,
    )
    mamba3_backward_reduce_into(
        ctx, d_d, d_d_product, ones, workspace, RED3_D, dims, m
    )
    var qk_cells = m * dims.nheads * M3_D_STATE
    var d_b_qk = mamba_zeros(ctx, qk_cells)
    var d_c_qk = mamba_zeros(ctx, qk_cells)
    var d_b_bias_qk = mamba_zeros(ctx, qk_cells)
    var d_c_bias_qk = mamba_zeros(ctx, qk_cells)
    var d_gamma_qk = mamba_zeros(ctx, head_cells)
    var d_dt_qk = mamba_zeros(ctx, head_cells)
    var d_trap_qk = mamba_zeros(ctx, head_cells)
    mamba3_backward_qkdot_into(
        ctx, d_b_qk, d_c_qk, d_b_bias_qk, d_c_bias_qk, d_gamma_qk,
        d_dt_qk, d_trap_qk,
        d_qkdot, stages.bcnorm_b, stages.bcnorm_c, device_weights.b_bias,
        device_weights.c_bias, stages.gamma_work, stages.dt_work,
        stages.sig_work, dims, m,
    )
    var state_cells = m * dims.nheads * M3_D_STATE
    var d_q_s16 = mamba_zeros(ctx, state_cells)
    var d_ks_s16 = mamba_zeros(ctx, state_cells)
    var d_v_s16 = mamba_zeros(ctx, tail_cells)
    var d_krot_s15 = mamba_zeros(ctx, state_cells)
    var d_scale_s15 = mamba_zeros(ctx, head_cells)
    mamba3_backward_s16_s15_into(
        ctx, d_q_s16, d_ks_s16, d_v_s16, d_krot_s15, d_scale_s15,
        d_skip, stages.rotq_work, stages.kscale_work, stages.v_work,
        stages.seg_l, stages.rotk_work, stages.scale_work,
        fixture.b, fixture.l, dims, M3_CHUNK_SIZE,
    )
    var d_value_total = mamba_zeros(ctx, tail_cells)
    var d_gamma_scale = mamba_zeros(ctx, head_cells)
    var d_beta_scale = mamba_zeros(ctx, head_cells)
    var d_qraw_rot = mamba_zeros(ctx, state_cells)
    var d_kraw_rot = mamba_zeros(ctx, state_cells)
    var d_theta_rot = mamba_zeros(ctx, m * dims.nheads * M3_NUM_ROPE_ANGLES)
    mamba3_backward_join_rotary_into(
        ctx, d_value_total, d_gamma_scale, d_beta_scale, d_qraw_rot,
        d_kraw_rot, d_theta_rot, d_v, d_v_s16, d_scale_s15,
        d_q_s16, d_krot_s15, stages.bcnorm_b, stages.bcnorm_c,
        device_weights.b_bias, device_weights.c_bias, stages.theta_out,
        m, dims,
    )
    var d_b_total=mamba_zeros(ctx,state_cells);var d_c_total=mamba_zeros(ctx,state_cells)
    var d_gamma_total=mamba_zeros(ctx,head_cells);var d_dt_total=mamba_zeros(ctx,head_cells);var d_trap_total=mamba_zeros(ctx,head_cells)
    mamba3_backward_join_current_into(ctx,d_b_total,d_c_total,d_gamma_total,d_dt_total,d_trap_total,d_b_qk,d_c_qk,d_kraw_rot,d_qraw_rot,d_gamma_qk,d_gamma_scale,d_dt_qk,d_trap_qk,d_beta_scale,stages.dt_work,stages.sig_work,fixture.b,fixture.l,dims)
    var d_angle_rate=mamba_zeros(ctx,m*dims.nheads*M3_NUM_ROPE_ANGLES)
    var angle_sums=mamba_zeros(ctx,mamba3_angle_suffix_sums_cells(fixture.b,fixture.l,dims.nheads))
    var d_angle_raw=mamba_zeros(ctx,m*M3_NUM_ROPE_ANGLES)
    var d_dt_angle=mamba_zeros(ctx,head_cells)
    mamba3_backward_angle_into(ctx,d_angle_rate,d_angle_raw,d_dt_angle,d_theta_rot,stages.dt_work,stages.in_proj,fixture.b,fixture.l,dims,angle_sums)
    var d_dt_available=mamba_zeros(ctx,head_cells);var d_dt_raw=mamba_zeros(ctx,head_cells);var d_dt_bias_rows=mamba_zeros(ctx,head_cells);var d_dt_bias=mamba_zeros(ctx,dims.nheads)
    mamba3_backward_dt_partial_into(ctx,d_dt_available,d_dt_raw,d_dt_bias_rows,d_dt_total,d_dt_angle,stages.in_proj,device_weights.dt_bias,m,dims)
    mamba3_backward_reduce_into(ctx,d_dt_bias,d_dt_bias_rows,ones,workspace,RED3_DT_BIAS,dims,m)
    var seg_cells=fixture.b*stages.nc*dims.nheads*M3_CHUNK_SIZE*M3_CHUNK_SIZE
    var d_seg=mamba_zeros(ctx,seg_cells);var d_adt_seg=mamba_zeros(ctx,head_cells)
    mamba3_backward_seg_adt_into(ctx,d_seg,d_adt_seg,d_skip,stages.rotq_work,stages.kscale_work,stages.v_work,stages.seg_l,fixture.b,fixture.l,dims,M3_CHUNK_SIZE)
    var d_a_seg=mamba_zeros(ctx,head_cells);var d_dt_seg=mamba_zeros(ctx,head_cells);var d_dt_with_seg=mamba_zeros(ctx,head_cells)
    mamba3_backward_adt_product_into(ctx,d_a_seg,d_dt_seg,d_dt_with_seg,d_adt_seg,stages.a_out,stages.dt_out,d_dt_available,head_cells)
    var chunk_state_cells=fixture.b*stages.nc*dims.nheads*M3_HEADDIM*M3_D_STATE
    var initial_state_cells=fixture.b*dims.nheads*M3_HEADDIM*M3_D_STATE
    var d_state_direct=mamba_zeros(ctx,chunk_state_cells);var d_state_total=mamba_zeros(ctx,chunk_state_cells);var d_initial_state=mamba_zeros(ctx,initial_state_cells)
    mamba3_backward_s17_state_into(ctx,d_state_direct,d_state_total,d_initial_state,d_skip,stages.rotq_work,stages.dacs,fixture.b,fixture.l,dims,M3_CHUNK_SIZE)
    var d_q17=mamba_zeros(ctx,state_cells);var d_dacs_read17=mamba_zeros(ctx,head_cells);var d_k17=mamba_zeros(ctx,state_cells);var d_v17=mamba_zeros(ctx,tail_cells);var d_dacs_rec17=mamba_zeros(ctx,head_cells)
    mamba3_backward_s17_operands_into(ctx,d_q17,d_dacs_read17,d_k17,d_v17,d_dacs_rec17,d_skip,stages.rotq_work,stages.kscale_work,stages.v_work,stages.dacs,stages.pass_states,d_state_total,fixture.b,fixture.l,dims,M3_CHUNK_SIZE)
    var d_q_join=mamba_zeros(ctx,state_cells);var d_k_join=mamba_zeros(ctx,state_cells);var d_v_join=mamba_zeros(ctx,tail_cells);var d_dacs_join=mamba_zeros(ctx,head_cells)
    mamba3_backward_join_s16_s17_into(ctx,d_q_join,d_k_join,d_v_join,d_dacs_join,d_q_s16,d_q17,d_ks_s16,d_k17,d_value_total,d_v17,d_dacs_read17,d_dacs_rec17,state_cells,tail_cells,head_cells)
    var d_krot_join=mamba_zeros(ctx,state_cells);var d_scale_join=mamba_zeros(ctx,head_cells)
    mamba3_backward_s15_only_into(ctx,d_krot_join,d_scale_join,d_k_join,stages.rotk_work,stages.scale_work,head_cells)
    var d_qraw_join=mamba_zeros(ctx,state_cells);var d_kraw_join=mamba_zeros(ctx,state_cells);var d_theta_join=mamba_zeros(ctx,m*dims.nheads*M3_NUM_ROPE_ANGLES)
    mamba3_backward_rotary_only_into(ctx,d_qraw_join,d_kraw_join,d_theta_join,d_q_join,d_krot_join,stages.bcnorm_b,stages.bcnorm_c,device_weights.b_bias,device_weights.c_bias,stages.theta_out,m*dims.nheads*(M3_D_STATE//2),dims.nheads)
    var d_adt_from_dacs=mamba_zeros(ctx,head_cells);var d_adt_join=mamba_zeros(ctx,head_cells)
    mamba3_backward_dacs_to_adt_into(ctx,d_adt_from_dacs,d_dacs_join,fixture.b,fixture.l,dims.nheads,M3_CHUNK_SIZE)
    mamba3_backward_join_two_into(ctx,d_adt_join,d_adt_seg,d_adt_from_dacs,head_cells)
    var d_a_join=mamba_zeros(ctx,head_cells);var d_dt_join_adt=mamba_zeros(ctx,head_cells);var d_dt_join_scratch=mamba_zeros(ctx,head_cells);var zero_dt=mamba_zeros(ctx,head_cells)
    mamba3_backward_adt_product_into(ctx,d_a_join,d_dt_join_adt,d_dt_join_scratch,d_adt_join,stages.a_out,stages.dt_out,zero_dt,head_cells)
    var d_a_raw_join=mamba_zeros(ctx,head_cells)
    mamba3_backward_a_heavy_tail_into(ctx,d_a_raw_join,d_a_join,stages.in_proj,m,dims)
    var d_b_join=mamba_zeros(ctx,state_cells);var d_c_join=mamba_zeros(ctx,state_cells);var d_gamma_join=mamba_zeros(ctx,head_cells);var d_dt_join_current=mamba_zeros(ctx,head_cells);var d_trap_join=mamba_zeros(ctx,head_cells);var d_beta_join=mamba_zeros(ctx,head_cells)
    ctx.enqueue_copy(dst_buf=d_beta_join, src_buf=d_scale_join)
    mamba3_backward_join_current_into(ctx,d_b_join,d_c_join,d_gamma_join,d_dt_join_current,d_trap_join,d_b_qk,d_c_qk,d_kraw_join,d_qraw_join,d_gamma_qk,d_scale_join,d_dt_qk,d_trap_qk,d_beta_join,stages.dt_work,stages.sig_work,fixture.b,fixture.l,dims)
    var d_angle_rate_join=mamba_zeros(ctx,m*dims.nheads*M3_NUM_ROPE_ANGLES);var d_angle_raw_join=mamba_zeros(ctx,m*M3_NUM_ROPE_ANGLES);var d_dt_angle_join=mamba_zeros(ctx,head_cells)
    mamba3_backward_angle_into(ctx,d_angle_rate_join,d_angle_raw_join,d_dt_angle_join,d_theta_join,stages.dt_work,stages.in_proj,fixture.b,fixture.l,dims,angle_sums)
    var d_dt_join_base=mamba_zeros(ctx,head_cells);mamba3_backward_join_two_into(ctx,d_dt_join_base,d_dt_join_current,d_dt_join_adt,head_cells)
    var d_dt_join_available=mamba_zeros(ctx,head_cells);var d_dt_raw_join=mamba_zeros(ctx,head_cells);var d_dt_bias_rows_join=mamba_zeros(ctx,head_cells);var d_dt_bias_join=mamba_zeros(ctx,dims.nheads)
    mamba3_backward_dt_partial_into(ctx,d_dt_join_available,d_dt_raw_join,d_dt_bias_rows_join,d_dt_join_base,d_dt_angle_join,stages.in_proj,device_weights.dt_bias,m,dims)
    mamba3_backward_reduce_into(ctx,d_dt_bias_join,d_dt_bias_rows_join,ones,workspace,RED3_DT_BIAS,dims,m)
    var d_b_raw=mamba_zeros(ctx,m*M3_D_STATE);var d_c_raw=mamba_zeros(ctx,m*M3_D_STATE);var d_bw_rows=mamba_zeros(ctx,m*M3_D_STATE);var d_cw_rows=mamba_zeros(ctx,m*M3_D_STATE)
    mamba3_backward_bcnorm_into(ctx,d_b_raw,d_bw_rows,d_b_join,stages.in_proj,device_weights.bnorm_w,m,dims,dims.col_b())
    mamba3_backward_bcnorm_into(ctx,d_c_raw,d_cw_rows,d_c_join,stages.in_proj,device_weights.cnorm_w,m,dims,dims.col_c())
    var d_bw=mamba_zeros(ctx,M3_D_STATE);var d_cw=mamba_zeros(ctx,M3_D_STATE);var d_bb=mamba_zeros(ctx,dims.nheads*M3_D_STATE);var d_cb=mamba_zeros(ctx,dims.nheads*M3_D_STATE)
    mamba3_backward_reduce_into(ctx,d_bw,d_bw_rows,ones,workspace,RED3_BNORM_W,dims,m);mamba3_backward_reduce_into(ctx,d_cw,d_cw_rows,ones,workspace,RED3_CNORM_W,dims,m)
    mamba3_backward_reduce_into(ctx,d_bb,d_b_join,ones,workspace,RED3_B_BIAS,dims,m);mamba3_backward_reduce_into(ctx,d_cb,d_c_join,ones,workspace,RED3_C_BIAS,dims,m)
    var d_in_proj=mamba_zeros(ctx,m*dims.d_in_proj());var d_norm=mamba_zeros(ctx,m*dims.d_model);var d_w_in=mamba_zeros(ctx,dims.d_in_proj()*dims.d_model)
    mamba3_backward_pack_in_proj_into(ctx,d_in_proj,d_z,d_v_join,d_b_raw,d_c_raw,d_dt_raw_join,d_a_raw_join,d_trap_join,d_angle_raw_join,m,dims)
    mamba3_backward_proj_a_into(ctx,d_norm,d_in_proj,device_weights.w_in,workspace,PROJ3_IN,dims,m)
    mamba3_backward_proj_b_into(ctx,d_w_in,d_in_proj,stages.norm_out,workspace,PROJ3_IN,dims,m)
    var d_x=mamba_zeros(ctx,m*dims.d_model);var d_norm_w_rows=mamba_zeros(ctx,m*dims.d_model);var d_norm_w=mamba_zeros(ctx,dims.d_model)
    mamba3_backward_block_norm_into(ctx,d_x,d_norm_w_rows,d_norm,d_output,x,stages.norm_sumsq,device_weights.norm_w,m,dims)
    mamba3_backward_reduce_into(ctx,d_norm_w,d_norm_w_rows,ones,workspace,RED3_NORM_W,dims,m)
    ctx.synchronize()

    _write_f32(
        output + "/grad.stage.gate.out.f32",
        mamba_download(ctx, d_gate, m * dims.d_inner),
    )
    _write_f32(
        output + "/grad.out_proj.weight.f32",
        mamba_download(ctx, d_weight, dims.d_model * dims.d_inner),
    )
    _write_f32(output + "/grad.stage.skip.out.f32", mamba_download(ctx, d_skip, tail_cells))
    _write_f32(output + "/grad.stage.in_proj.z.f32", mamba_download(ctx, d_z, tail_cells))
    _write_f32(output + "/grad.partial.in_proj.x.from_skip.f32", mamba_download(ctx, d_v, tail_cells))
    _write_f32(output + "/grad.stage.qkdot.out.f32", mamba_download(ctx, d_qkdot, head_cells))
    _write_f32(output + "/grad.D.f32", mamba_download(ctx, d_d, dims.nheads))
    _write_f32(output + "/grad.partial.qkdot.B_biased.f32", mamba_download(ctx, d_b_qk, qk_cells))
    _write_f32(output + "/grad.partial.qkdot.C_biased.f32", mamba_download(ctx, d_c_qk, qk_cells))
    _write_f32(output + "/grad.partial.qkdot.gamma.f32", mamba_download(ctx, d_gamma_qk, head_cells))
    _write_f32(output + "/grad.partial.qkdot.dt.f32", mamba_download(ctx, d_dt_qk, head_cells))
    _write_f32(output + "/grad.partial.qkdot.trap_raw.f32", mamba_download(ctx, d_trap_qk, head_cells))
    _write_f32(output + "/grad.partial.s16.rot.q.f32", mamba_download(ctx, d_q_s16, state_cells))
    _write_f32(output + "/grad.partial.s16.kscale.f32", mamba_download(ctx, d_ks_s16, state_cells))
    _write_f32(output + "/grad.partial.s16.value.f32", mamba_download(ctx, d_v_s16, tail_cells))
    _write_f32(output + "/grad.partial.s15.rot.k.f32", mamba_download(ctx, d_krot_s15, state_cells))
    _write_f32(output + "/grad.partial.s15.scale.f32", mamba_download(ctx, d_scale_s15, head_cells))
    _write_f32(output + "/grad.partial.value.total.f32", mamba_download(ctx, d_value_total, tail_cells))
    _write_f32(output + "/grad.partial.scale.gamma.f32", mamba_download(ctx, d_gamma_scale, head_cells))
    _write_f32(output + "/grad.partial.scale.beta.f32", mamba_download(ctx, d_beta_scale, head_cells))
    _write_f32(output + "/grad.partial.rotary.C_biased.f32", mamba_download(ctx, d_qraw_rot, state_cells))
    _write_f32(output + "/grad.partial.rotary.B_biased.f32", mamba_download(ctx, d_kraw_rot, state_cells))
    _write_f32(output + "/grad.partial.rotary.theta.f32", mamba_download(ctx, d_theta_rot, m * dims.nheads * M3_NUM_ROPE_ANGLES))
    _write_f32(output + "/grad.partial.B_biased.total.f32",mamba_download(ctx,d_b_total,state_cells))
    _write_f32(output + "/grad.partial.C_biased.total.f32",mamba_download(ctx,d_c_total,state_cells))
    _write_f32(output + "/grad.partial.gamma.total.f32",mamba_download(ctx,d_gamma_total,head_cells))
    _write_f32(output + "/grad.partial.dt.current_total.f32",mamba_download(ctx,d_dt_total,head_cells))
    _write_f32(output + "/grad.partial.trap.current_total.f32",mamba_download(ctx,d_trap_total,head_cells))
    _write_f32(output + "/grad.partial.angle.raw.f32",mamba_download(ctx,d_angle_raw,m*M3_NUM_ROPE_ANGLES))
    _write_f32(output + "/grad.partial.angle.dt.f32",mamba_download(ctx,d_dt_angle,head_cells))
    _write_f32(output + "/grad.partial.dt.available_total.f32",mamba_download(ctx,d_dt_available,head_cells))
    _write_f32(output + "/grad.partial.dt.raw.f32",mamba_download(ctx,d_dt_raw,head_cells))
    _write_f32(output + "/grad.partial.dt_bias.f32",mamba_download(ctx,d_dt_bias,dims.nheads))
    _write_f32(output + "/grad.partial.s16.seg.L.f32",mamba_download(ctx,d_seg,seg_cells))
    _write_f32(output + "/grad.partial.seg.adt.f32",mamba_download(ctx,d_adt_seg,head_cells))
    _write_f32(output + "/grad.partial.A.from_seg.f32",mamba_download(ctx,d_a_seg,head_cells))
    _write_f32(output + "/grad.partial.dt.from_seg.f32",mamba_download(ctx,d_dt_seg,head_cells))
    _write_f32(output + "/grad.partial.dt.with_seg.f32",mamba_download(ctx,d_dt_with_seg,head_cells))
    _write_f32(output + "/grad.partial.s17.state.direct.f32",mamba_download(ctx,d_state_direct,chunk_state_cells))
    _write_f32(output + "/grad.partial.s17.state.total.f32",mamba_download(ctx,d_state_total,chunk_state_cells))
    _write_f32(output + "/grad.partial.s17.initial_state.f32",mamba_download(ctx,d_initial_state,initial_state_cells))
    _write_f32(output + "/grad.partial.s17.readout.rot.q.f32",mamba_download(ctx,d_q17,state_cells))
    _write_f32(output + "/grad.partial.s17.readout.dacs.f32",mamba_download(ctx,d_dacs_read17,head_cells))
    _write_f32(output + "/grad.partial.s17.recur.kscale.f32",mamba_download(ctx,d_k17,state_cells))
    _write_f32(output + "/grad.partial.s17.recur.value.f32",mamba_download(ctx,d_v17,tail_cells))
    _write_f32(output + "/grad.partial.s17.recur.dacs.f32",mamba_download(ctx,d_dacs_rec17,head_cells))
    _write_f32(output + "/grad.partial.join.rot.q.f32",mamba_download(ctx,d_q_join,state_cells))
    _write_f32(output + "/grad.partial.join.kscale.f32",mamba_download(ctx,d_k_join,state_cells))
    _write_f32(output + "/grad.partial.join.value.f32",mamba_download(ctx,d_v_join,tail_cells))
    _write_f32(output + "/grad.partial.join.dacs.f32",mamba_download(ctx,d_dacs_join,head_cells))
    _write_f32(output + "/grad.partial.join.s15.rot.k.f32",mamba_download(ctx,d_krot_join,state_cells))
    _write_f32(output + "/grad.partial.join.s15.scale.f32",mamba_download(ctx,d_scale_join,head_cells))
    _write_f32(output + "/grad.partial.join.rotary.C_biased.f32",mamba_download(ctx,d_qraw_join,state_cells))
    _write_f32(output + "/grad.partial.join.rotary.B_biased.f32",mamba_download(ctx,d_kraw_join,state_cells))
    _write_f32(output + "/grad.partial.join.rotary.theta.f32",mamba_download(ctx,d_theta_join,m*dims.nheads*M3_NUM_ROPE_ANGLES))
    _write_f32(output + "/grad.partial.join.adt.from_dacs.f32",mamba_download(ctx,d_adt_from_dacs,head_cells))
    _write_f32(output + "/grad.partial.join.adt.total.f32",mamba_download(ctx,d_adt_join,head_cells))
    _write_f32(output + "/grad.partial.join.A.from_adt.f32",mamba_download(ctx,d_a_join,head_cells))
    _write_f32(output + "/grad.partial.join.A.raw.f32",mamba_download(ctx,d_a_raw_join,head_cells))
    _write_f32(output + "/grad.partial.join.dt.from_adt.f32",mamba_download(ctx,d_dt_join_adt,head_cells))
    _write_f32(output + "/grad.partial.join.B_biased.total.f32",mamba_download(ctx,d_b_join,state_cells))
    _write_f32(output + "/grad.partial.join.C_biased.total.f32",mamba_download(ctx,d_c_join,state_cells))
    _write_f32(output + "/grad.partial.join.gamma.total.f32",mamba_download(ctx,d_gamma_join,head_cells))
    _write_f32(output + "/grad.partial.join.dt.current_total.f32",mamba_download(ctx,d_dt_join_current,head_cells))
    _write_f32(output + "/grad.partial.join.trap.current_total.f32",mamba_download(ctx,d_trap_join,head_cells))
    _write_f32(output + "/grad.partial.join.angle.raw.f32",mamba_download(ctx,d_angle_raw_join,m*M3_NUM_ROPE_ANGLES))
    _write_f32(output + "/grad.partial.join.angle.dt.f32",mamba_download(ctx,d_dt_angle_join,head_cells))
    _write_f32(output + "/grad.partial.join.dt.available_total.f32",mamba_download(ctx,d_dt_join_available,head_cells))
    _write_f32(output + "/grad.partial.join.dt.raw.f32",mamba_download(ctx,d_dt_raw_join,head_cells))
    _write_f32(output + "/grad.partial.join.dt_bias.f32",mamba_download(ctx,d_dt_bias_join,dims.nheads))
    _write_f32(output + "/grad.partial.join.B.raw.f32",mamba_download(ctx,d_b_raw,m*M3_D_STATE));_write_f32(output + "/grad.partial.join.C.raw.f32",mamba_download(ctx,d_c_raw,m*M3_D_STATE))
    _write_f32(output + "/grad.partial.join.B_norm.weight.f32",mamba_download(ctx,d_bw,M3_D_STATE));_write_f32(output + "/grad.partial.join.C_norm.weight.f32",mamba_download(ctx,d_cw,M3_D_STATE))
    _write_f32(output + "/grad.partial.join.B_bias.f32",mamba_download(ctx,d_bb,dims.nheads*M3_D_STATE));_write_f32(output + "/grad.partial.join.C_bias.f32",mamba_download(ctx,d_cb,dims.nheads*M3_D_STATE))
    _write_f32(output + "/grad.partial.join.in_proj.packed.f32",mamba_download(ctx,d_in_proj,m*dims.d_in_proj()))
    _write_f32(output + "/grad.stage.norm.out.f32",mamba_download(ctx,d_norm,m*dims.d_model))
    _write_f32(output + "/grad.in_proj.weight.f32",mamba_download(ctx,d_w_in,dims.d_in_proj()*dims.d_model))
    _write_f32(output + "/grad.x.f32",mamba_download(ctx,d_x,m*dims.d_model))
    _write_f32(output + "/grad.block_norm.weight.f32",mamba_download(ctx,d_norm_w,dims.d_model))
    _write_f32(output + "/grad.dt_bias.f32",mamba_download(ctx,d_dt_bias_join,dims.nheads))
    _write_f32(output + "/grad.B_norm.weight.f32",mamba_download(ctx,d_bw,M3_D_STATE))
    _write_f32(output + "/grad.C_norm.weight.f32",mamba_download(ctx,d_cw,M3_D_STATE))
    _write_f32(output + "/grad.B_bias.f32",mamba_download(ctx,d_bb,dims.nheads*M3_D_STATE))
    _write_f32(output + "/grad.C_bias.f32",mamba_download(ctx,d_cb,dims.nheads*M3_D_STATE))
    # Retain exact forward operands for reduction attribution. These are
    # forward values, separate from the named gradient inventory.
    _write_f32(output + "/operand.rot.k.f32", mamba_download(ctx, stages.rotk_work, state_cells))
    _write_f32(output + "/operand.bcnorm.B.f32", mamba_download(ctx, stages.bcnorm_b, m*M3_D_STATE))
    _write_f32(output + "/operand.bcnorm.C.f32", mamba_download(ctx, stages.bcnorm_c, m*M3_D_STATE))
    _write_f32(output + "/operand.B_bias.f32", mamba_download(ctx, device_weights.b_bias, dims.nheads*M3_D_STATE))
    _write_f32(output + "/operand.C_bias.f32", mamba_download(ctx, device_weights.c_bias, dims.nheads*M3_D_STATE))
    _write_f32(output + "/operand.dt.out.f32", mamba_download(ctx, stages.dt_work, head_cells))
    _write_f32(output + "/operand.trap.sigma.f32", mamba_download(ctx, stages.sig_work, head_cells))
    _write_f32(output + "/operand.angle.theta.f32", mamba_download(ctx, stages.theta_out, head_cells*M3_NUM_ROPE_ANGLES))
    var captured_rate = mamba_zeros(ctx, m*M3_NUM_ROPE_ANGLES)
    ctx.enqueue_function[_capture_angle_rate_kernel](
        captured_rate.unsafe_ptr(), stages.in_proj.unsafe_ptr(),
        Int32(m), Int32(dims.d_in_proj()), Int32(dims.col_angle()),
        grid_dim=((m*M3_NUM_ROPE_ANGLES + 255)//256, 1, 1), block_dim=(256, 1, 1),
    )
    _write_f32(output + "/operand.angle.rate.f32", mamba_download(ctx, captured_rate, m*M3_NUM_ROPE_ANGLES))
    _ = captured_rate^
    with open(output + "/dump_manifest.json", "w") as fh:
        fh.write(
            "{\"schema\":\"mojolearn.mamba.gradient-dump.v1\","
            + "\"family\":\"mamba3\",\"case\":\"" + case_name + "\","
            + "\"objective\":\"signed_dyadic_weight_v1\","
            + "\"mode\":\"complete-public-prefill\","
            + "\"numeric_mode\":\"" + numeric_mode_name() + "\","
            + "\"forward_operands\":[\"rot.k\",\"bcnorm.B\",\"bcnorm.C\",\"B_bias\",\"C_bias\",\"dt.out\",\"trap.sigma\",\"angle.theta\",\"angle.rate\"],"
            + "\"public_prefill_leaves\":[\"x\",\"block_norm.weight\","
            + "\"in_proj.weight\",\"dt_bias\",\"B_norm.weight\","
            + "\"C_norm.weight\",\"B_bias\",\"C_bias\",\"D\","
            + "\"out_proj.weight\"],"
            + "\"tensors\":[\"stage.gate.out\",\"out_proj.weight\","
            + "\"stage.skip.out\",\"stage.in_proj.z\","
            + "\"partial.in_proj.x.from_skip\",\"stage.qkdot.out\",\"D\","
            + "\"partial.qkdot.B_biased\",\"partial.qkdot.C_biased\","
            + "\"partial.qkdot.gamma\",\"partial.qkdot.dt\","
            + "\"partial.qkdot.trap_raw\",\"partial.s16.rot.q\","
            + "\"partial.s16.kscale\",\"partial.s16.value\","
            + "\"partial.s15.rot.k\",\"partial.s15.scale\","
            + "\"partial.value.total\",\"partial.scale.gamma\","
            + "\"partial.scale.beta\",\"partial.rotary.C_biased\","
            + "\"partial.rotary.B_biased\",\"partial.rotary.theta\","
            + "\"partial.B_biased.total\",\"partial.C_biased.total\","
            + "\"partial.gamma.total\",\"partial.dt.current_total\","
            + "\"partial.trap.current_total\",\"partial.angle.raw\","
            + "\"partial.angle.dt\",\"partial.dt.available_total\","
            + "\"partial.dt.raw\",\"partial.dt_bias\","
            + "\"partial.s16.seg.L\",\"partial.seg.adt\","
            + "\"partial.A.from_seg\",\"partial.dt.from_seg\","
            + "\"partial.dt.with_seg\",\"partial.s17.state.direct\","
            + "\"partial.s17.state.total\",\"partial.s17.initial_state\","
            + "\"partial.s17.readout.rot.q\",\"partial.s17.readout.dacs\","
            + "\"partial.s17.recur.kscale\",\"partial.s17.recur.value\","
            + "\"partial.s17.recur.dacs\",\"partial.join.rot.q\","
            + "\"partial.join.kscale\",\"partial.join.value\","
            + "\"partial.join.dacs\",\"partial.join.s15.rot.k\","
            + "\"partial.join.s15.scale\",\"partial.join.rotary.C_biased\","
            + "\"partial.join.rotary.B_biased\",\"partial.join.rotary.theta\","
            + "\"partial.join.adt.from_dacs\",\"partial.join.adt.total\","
            + "\"partial.join.A.from_adt\",\"partial.join.A.raw\",\"partial.join.dt.from_adt\","
            + "\"partial.join.B_biased.total\",\"partial.join.C_biased.total\","
            + "\"partial.join.gamma.total\",\"partial.join.dt.current_total\","
            + "\"partial.join.trap.current_total\",\"partial.join.angle.raw\","
            + "\"partial.join.angle.dt\",\"partial.join.dt.available_total\","
            + "\"partial.join.dt.raw\",\"partial.join.dt_bias\",\"partial.join.B.raw\",\"partial.join.C.raw\","
            + "\"partial.join.B_norm.weight\",\"partial.join.C_norm.weight\",\"partial.join.B_bias\",\"partial.join.C_bias\","
            + "\"partial.join.in_proj.packed\",\"stage.norm.out\",\"in_proj.weight\","
            + "\"x\",\"block_norm.weight\",\"dt_bias\","
            + "\"B_norm.weight\",\"C_norm.weight\",\"B_bias\",\"C_bias\"]}\n"
        )

    _ = d_gamma_qk^
    _ = d_c_bias_qk^
    _ = d_b_bias_qk^
    _ = d_c_qk^
    _ = d_b_qk^
    _ = ones^
    _ = d_d^
    _ = d_d_product^
    _ = d_qkdot^
    _ = d_v^
    _ = d_z^
    _ = d_skip^
    _ = workspace^
    _ = d_weight^
    _ = d_gate^
    _ = d_output^
    _ = x^
    _ = stages^
    _ = state^
    _ = device_weights^
    _ = d_trap_qk^
    _ = d_dt_qk^
    _ = d_scale_s15^
    _ = d_krot_s15^
    _ = d_v_s16^
    _ = d_ks_s16^
    _ = d_q_s16^
    _ = d_theta_rot^
    _ = d_kraw_rot^
    _ = d_qraw_rot^
    _ = d_beta_scale^
    _ = d_gamma_scale^
    _ = d_value_total^
    _ = d_trap_total^
    _ = d_dt_total^
    _ = d_gamma_total^
    _ = d_c_total^
    _ = d_b_total^
    _ = d_dt_angle^
    _ = d_angle_raw^
    _ = d_angle_rate^
    _ = angle_sums^
    _ = d_dt_bias^
    _ = d_dt_bias_rows^
    _ = d_dt_raw^
    _ = d_dt_available^
    _ = d_adt_seg^
    _ = d_seg^
    _ = d_dt_with_seg^
    _ = d_dt_seg^
    _ = d_a_seg^
    _ = d_initial_state^
    _ = d_state_total^
    _ = d_state_direct^
    _ = d_dacs_rec17^
    _ = d_v17^
    _ = d_k17^
    _ = d_dacs_read17^
    _ = d_q17^
    _ = d_scale_join^
    _ = d_krot_join^
    _ = d_dacs_join^
    _ = d_v_join^
    _ = d_k_join^
    _ = d_q_join^
    _ = d_theta_join^
    _ = d_kraw_join^
    _ = d_qraw_join^

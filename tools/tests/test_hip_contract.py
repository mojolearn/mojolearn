# SPDX-License-Identifier: Apache-2.0
"""tools/ops/hip_contract.py on small fake listings and ELFs (no GPU, no build, no disassembler needed). Ported with
the audit (lane lost-mechanisms, 2026-12-09) from the old bindings/linux/test_hip_contract.py (e8b04101e1^)."""
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parents[2] / "tools" / "ops"
sys.path.insert(0, str(HERE))
import hip_contract as hc  # noqa: E402


def listing(name, *body):
    return "\n".join([f"0000000000001900 <{name}>:"] + [f"\t{b}    // 000000001B94: 7E084504" for b in body]) + "\n"


def test_approximate_ops_are_refused_by_kernel():
    # the 0.8.67-dev AMD defects, by shape
    asm = (listing("x_prep_device_p2m_kernel_SIM6A6A_819a", "v_mul_f32_e32 v1, v2, v3", "v_sqrt_f32_e32 v4, v1")
           + listing("gbdt_methods_kernel_pointwise6A6A_f604", "v_log_f32_e32 v4, v1", "v_exp_f32_e64 v5, v1"))
    assert hc.refused_sites(asm) == [("x_prep_device_p2m_kernel_SIM6A6A_819a", "v_sqrt_f32"),
                                     ("gbdt_methods_kernel_pointwise6A6A_f604", "v_log_f32"),
                                     ("gbdt_methods_kernel_pointwise6A6A_f604", "v_exp_f32")]
    for op in ("v_rsq_f32_e32 v1, v2", "v_sin_f32_e32 v1, v2", "v_cos_f32_e32 v1, v2", "v_sqrt_f64_e32 v[0:1], v[2:3]"):
        assert len(hc.refused_sites(listing("k", op))) == 1, op


def test_rcp_inside_a_division_expansion_is_exact():
    fdiv = listing("k", "v_div_scale_f32 v1, s[0:1], v2, v2, v3", "v_rcp_f32_e32 v4, v1",
                   "v_fma_f32 v5, -v1, v4, 1.0", "v_div_fmas_f32 v6, v5, v4, v1", "v_div_fixup_f32 v7, v6, v2, v3")
    intdiv64 = listing("k", "v_fmac_f32_e32 v4, 0x4f800000, v14", "v_rcp_f32_e32 v4, v4", "v_mul_lo_u32 v14, v13, s16")
    div24 = listing("k", "v_cvt_f32_i32_e32 v12, v10", "v_rcp_f32_e32 v13, 0x40a00000", "v_add_u32_e32 v12, 1, v12",
                    "v_mul_f32_e32 v12, v12, v13", "v_trunc_f32_e32 v12, v12", "v_cvt_i32_f32_e32 v12, v12")
    for asm in (fdiv, intdiv64, div24):
        assert hc.refused_sites(asm) == []
    bare = listing("k", "v_mul_f32_e32 v1, v2, v3", "v_rcp_f32_e32 v4, v1", "v_mul_f32_e32 v5, v4, v6")
    assert hc.refused_sites(bare) == [("k", "v_rcp_f32 (outside a division expansion)")]
    # A large kernel: the scheduler moved the v_div_* marks more than WINDOW instructions from the reciprocal
    # (nlme_diagnostics, build of 2026-11-30: 14 and 19). The expansion's own Newton step on the reciprocal
    # (`1.0 - d * r`) and a v_div_fmas / v_div_fixup further on still identify the division.
    filler = ["v_cndmask_b32_e32 v30, v31, v32, vcc"] * 15
    spread = listing("k", "v_div_scale_f32 v1, s[0:1], v20, v20, v3", *filler, "v_rcp_f32_e32 v5, v20",
                     "v_mov_b32_e32 v13, s4", "v_fma_f32 v0, -v20, v5, 1.0", "v_fmac_f32_e32 v5, v0, v5", *filler,
                     "v_div_fmas_f32 v6, v5, v4, v1", "v_div_fixup_f32 v7, v6, v20, v3")
    assert hc.refused_sites(spread) == []
    # the same distance with NO Newton step on the reciprocal is still a bare reciprocal
    far_bare = listing("k", *filler, "v_rcp_f32_e32 v5, v20", "v_mul_f32_e32 v6, v5, v7", *filler,
                       "v_div_fmas_f32 v6, v5, v4, v1", "v_div_fixup_f32 v7, v6, v20, v3")
    assert hc.refused_sites(far_bare) == [("k", "v_rcp_f32 (outside a division expansion)")]
    # a Newton step with no division after it is refused too
    no_div = listing("k", *filler, "v_rcp_f32_e32 v5, v20", "v_fma_f32 v0, -v20, v5, 1.0", "v_fmac_f32_e32 v5, v0, v5",
                     *filler)
    assert hc.refused_sites(no_div) == [("k", "v_rcp_f32 (outside a division expansion)")]
    # The Newton step itself moved past WINDOW (nlme_saem_device_saem_derivs, build of 2026-12-01: 13 after the
    # reciprocal, the v_div_* marks 16 to 22 after). It is found within REFINE_WINDOW; past that, refused.
    gap = ["v_cndmask_b32_e32 v30, v31, v32, vcc"] * 12
    late = listing("k", *filler, "v_rcp_f32_e32 v84, v70", *gap, "v_fma_f32 v16, -v70, v84, 1.0",
                   "v_fmac_f32_e32 v84, v16, v84", "v_div_scale_f32 v16, vcc, 1.0, v18, 1.0",
                   "v_div_fmas_f32 v16, v16, v84, v17", "v_div_fixup_f32 v16, v16, v18, 1.0")
    assert hc.refused_sites(late) == []
    too_late = listing("k", *filler, "v_rcp_f32_e32 v84, v70", *(gap * 3), "v_fma_f32 v16, -v70, v84, 1.0",
                       "v_fmac_f32_e32 v84, v16, v84", "v_div_fmas_f32 v16, v16, v84, v17")
    assert hc.refused_sites(too_late) == [("k", "v_rcp_f32 (outside a division expansion)")]


def test_no_kernel_is_allowed_by_name(tmp_path, monkeypatch):
    blob = elf()
    so = tmp_path / "_mojolearn_native_trees.so"
    so.write_bytes(b"\0" * 64 + blob + b"\0" * 16 + blob)
    asm = (listing("hierarchy_checks_sabotage_tile6A6A6A6A_bfa0", "v_exp_f32_e32 v1, v2")
           + listing("gbdt_methods_pointwise_kernels6A6A6A6A_f4d1", "v_log_f32_e32 v1, v2"))
    monkeypatch.setattr(hc, "_disassemble", lambda job: (hc.refused_sites(asm), ""))
    r = hc.audit_file(so, "llvm-objdump")
    assert r["code_objects"] == 2 and r["errors"] == []
    assert sorted(r["refused"]) == ["gbdt_methods_pointwise_kernels6A6A6A6A_f4d1: v_log_f32",
                                    "hierarchy_checks_sabotage_tile6A6A6A6A_bfa0: v_exp_f32"]
    assert r["allowed"] == {}


def test_a_binary_without_code_objects_is_an_error(tmp_path):
    so = tmp_path / "x.so"
    so.write_bytes(b"\x7fELF" + b"\2" + b"\0" * 59)
    assert hc.audit_file(so, "llvm-objdump")["errors"] == ["no AMDGPU code object embedded"]


def elf(payload=b"\x00" * 32):
    """A minimal 64-bit AMDGPU ELF: header, one PROGBITS section holding `payload`, section table after it."""
    shoff = 64 + len(payload)
    head = bytearray(64)
    head[0:4] = b"\x7fELF"
    head[4] = 2
    struct.pack_into("<H", head, 18, hc.EM_AMDGPU)
    struct.pack_into("<Q", head, 40, shoff)
    struct.pack_into("<HH", head, 58, 64, 2)
    null = bytes(64)
    sec = bytearray(64)
    struct.pack_into("<I", sec, 4, 1)
    struct.pack_into("<QQ", sec, 24, 64, len(payload))
    return bytes(head) + payload + null + bytes(sec)


def test_code_objects_are_cut_at_their_own_extent():
    a, b = elf(b"\x01" * 40), elf(b"\x02" * 8)
    data = b"host code" + a + b"\0\0" + b + b"tail"
    assert hc.code_objects(data) == [a, b]
    # an x86-64 ELF (the host .so itself) is not a code object
    x86 = bytearray(a)
    struct.pack_into("<H", x86, 18, 62)
    assert hc.code_objects(bytes(x86)) == []

# SPDX-License-Identifier: Apache-2.0
"""Tool tests for tools/ops/contraction_census.py (lane w77-census, 2026-12-14): the parsing and the compare on small
fixed host (arm64, x86-64), PTX and AMDGCN snippets, among them the exact defect of GPU job nvc1-0003 (an fma.rn.f64
where the contract=off build has mul.rn.f64 + add.rn.f64) and a plain mul.f64 feeding a plain add.f64; the reviewed-site
file; and the build's pure parts (flags, command, environment, output refusals, order). Nothing is staged or
compiled."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import capi_split  # noqa: E402
import contraction_census as cc  # noqa: E402

PTX_HEAD = ".version 8.5\n.target sm_89\n.address_size 64\n\n.visible .entry %s(\n.param .u64 p\n)\n{\n"
PTX_TAIL = "\tst.global.f64 \t[%rd1], %fd3;\n\tret;\n}\n"


def _ptx(name, body):
    return PTX_HEAD % name + body + PTX_TAIL


def _pair(tmp_path, rel, default, off):
    for arm, text in (("default", default), ("off", off)):
        p = tmp_path / arm / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return tmp_path / "default", tmp_path / "off"


def _sites(res):
    return sorted((s["function"], s["fused_default"], s["fused_off"], s["ptx_plain_pairs"]) for s in res["sites"])


def test_the_self_test_passes():
    assert cc.self_test() == 0
    assert cc.main(["--self-test"]) == 0


def test_the_defect_an_fma_where_contract_off_keeps_the_multiply_and_the_add_is_a_site(tmp_path):
    default = _ptx("signal_bilinear", "\tfma.rn.f64 \t%fd3, %fd1, %fd2, %fd0;\n")
    off = _ptx("signal_bilinear", "\tmul.rn.f64 \t%fd4, %fd1, %fd2;\n\tadd.rn.f64 \t%fd3, %fd4, %fd0;\n")
    a, b = _pair(tmp_path, "signal/k.ptx", default, off)
    res = cc.compare(a, b)
    assert _sites(res) == [("signal_bilinear", 1, 0, 0)]
    assert res["sites"][0]["file"] == "signal/k.ptx"
    assert res["unpaired_files"] == []


def test_an_intended_fma_in_both_builds_is_no_site(tmp_path):
    body = "\tfma.rn.f64 \t%fd3, %fd1, %fd2, %fd0;\n"
    a, b = _pair(tmp_path, "u/k.ptx", _ptx("k", body), _ptx("k", body))
    assert cc.compare(a, b)["sites"] == []


def test_a_plain_mul_feeding_a_plain_add_is_counted_and_the_pin_decides_whether_it_is_a_site(tmp_path):
    # LLVM's spelling of the lines, which the shipped .rn pin (ptx_contract.rewrite_ptx) makes `.rn`
    default = _ptx("k", "\tmul.f64 \t%fd4, %fd1, %fd2;\n\tadd.f64 \t%fd3, %fd4, %fd0;\n")
    off = _ptx("k", "\tmul.rn.f64 \t%fd4, %fd1, %fd2;\n\tadd.rn.f64 \t%fd3, %fd4, %fd0;\n")
    a, b = _pair(tmp_path, "u/k.ptx", default, off)
    raw = cc.compare(a, b, pin=False)
    assert _sites(raw) == [("k", 0, 0, 1)]  # the old reading: ptxas may fuse the pair
    shipped = cc.compare(a, b)
    assert shipped["sites"] == []  # as the library ships it, both are .rn: nothing for ptxas to fuse
    assert shipped["totals"]["ptx_plain_pairs_raw"] == 1 and shipped["totals"]["ptx_plain_pairs"] == 0


def test_a_plain_pair_the_pin_cannot_rewrite_is_a_site_as_shipped(tmp_path):
    # one space where LLVM writes " \t": the rewrite leaves the line alone (and ptx_contract's audit refuses it)
    default = _ptx("k", "\tmul.f64 %fd4, %fd1, %fd2;\n\tadd.f64 %fd3, %fd4, %fd0;\n")
    a, b = _pair(tmp_path, "u/k.ptx", default, default)
    assert _sites(cc.compare(a, b)) == [("k", 0, 0, 1)]


def test_a_mul_whose_result_feeds_no_add_is_no_pair(tmp_path):
    body = "\tmul.f64 %fd4, %fd1, %fd2;\n\tadd.f64 %fd3, %fd5, %fd0;\n"
    a, b = _pair(tmp_path, "u/k.ptx", _ptx("k", body), _ptx("k", body))
    assert cc.compare(a, b)["sites"] == []


def test_arm64_host_fmadd_against_fmul_fadd_is_a_site(tmp_path):
    a, b = _pair(tmp_path, "front/front.s", cc.SELF_ARM_A, cc.SELF_ARM_B)
    assert _sites(cc.compare(a, b)) == [("_f(x)", 1, 0, 0)]


def test_x86_host_vfmadd_against_vmul_vadd_is_a_site(tmp_path):
    default = ('"stats::mean(x)":\n\tvfmadd231sd\t%xmm2, %xmm1, %xmm0\n\tretq\n'
               ".Lfunc_end0:\n\t.size\tstuff, .Lfunc_end0-stuff\n")
    off = ('"stats::mean(x)":\n\tvmulsd\t%xmm2, %xmm1, %xmm1\n\tvaddsd\t%xmm1, %xmm0, %xmm0\n\tretq\n'
           ".Lfunc_end0:\n\t.size\tstuff, .Lfunc_end0-stuff\n")
    a, b = _pair(tmp_path, "stats/stats.s", default, off)
    assert _sites(cc.compare(a, b)) == [("stats::mean(x)", 1, 0, 0)]


def test_amdgcn_v_fma_against_v_mul_v_add_is_a_site(tmp_path):
    default = "bilinear_kernel:\n\tv_fma_f64 v[0:1], v[2:3], v[4:5], v[6:7]\n\ts_endpgm\n"
    off = "bilinear_kernel:\n\tv_mul_f64 v[8:9], v[2:3], v[4:5]\n\tv_add_f64 v[0:1], v[8:9], v[6:7]\n\ts_endpgm\n"
    a, b = _pair(tmp_path, "signal/k.amdgcn", default, off)
    assert _sites(cc.compare(a, b)) == [("bilinear_kernel", 1, 0, 0)]


def test_a_file_in_one_build_only_is_unpaired(tmp_path):
    a, b = _pair(tmp_path, "u/k.ptx", _ptx("k", ""), _ptx("k", ""))
    (a / "u" / "extra.ptx").write_text(_ptx("e", ""))
    assert cc.compare(a, b)["unpaired_files"] == ["u/extra.ptx"]


def test_a_fast_only_sidecar_is_listed_apart_and_does_not_fail(tmp_path, capsys):
    default = _ptx("k", "\tfma.rn.f32 \t%f3, %f1, %f2, %f0;\n")
    off = _ptx("k", "\tmul.rn.f32 \t%f4, %f1, %f2;\n\tadd.rn.f32 \t%f3, %f4, %f0;\n")
    a, b = _pair(tmp_path, "cluster/x_mixture_checks_estep_fast_estep_kernel_1.ptx", default, off)
    rc = cc.main(["compare", str(a), str(b), "--allow", ""])
    out = capsys.readouterr().out
    assert rc == 0 and "FAST-ONLY cluster/" in out and "verdict: CLEAN" in out


def test_allow_file_lists_a_reviewed_site_with_its_reason_and_names_a_stale_entry(tmp_path, capsys):
    default = _ptx("signal_bilinear", "\tfma.rn.f64 \t%fd3, %fd1, %fd2, %fd0;\n")
    off = _ptx("signal_bilinear", "\tmul.rn.f64 \t%fd4, %fd1, %fd2;\n\tadd.rn.f64 \t%fd3, %fd4, %fd0;\n")
    a, b = _pair(tmp_path, "signal/k.ptx", default, off)
    allow = tmp_path / "allow.tsv"
    allow.write_text("# reviewed\n\nsignal_*\texact by construction (read 2026-12-14)\nnot_a_kernel\tgone\n")
    js = tmp_path / "out.json"
    rc = cc.main(["compare", str(a), str(b), "--allow", str(allow), "--json", str(js)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "ALLOWED signal/k.ptx :: signal_bilinear default=1 off=0 (exact by construction (read 2026-12-14))" in out
    assert "STALE allow entry not_a_kernel" in out
    assert "UNIT signal sites=0 allowed=1 fast_only=0" in out
    res = json.loads(js.read_text())
    assert res["sites"] == [] and res["allowed"][0]["allowed_by"] == "signal_*"
    assert res["by_unit"] == {"signal": {"sites": 0, "allowed": 1, "fast_only": 0}}


def test_without_an_allow_entry_the_site_fails_the_compare(tmp_path, capsys):
    default = _ptx("k", "\tfma.rn.f64 \t%fd3, %fd1, %fd2, %fd0;\n")
    off = _ptx("k", "\tmul.rn.f64 \t%fd4, %fd1, %fd2;\n\tadd.rn.f64 \t%fd3, %fd4, %fd0;\n")
    a, b = _pair(tmp_path, "nnrt/k.ptx", default, off)
    rc = cc.main(["compare", str(a), str(b), "--allow", str(cc.DEFAULT_ALLOW)])
    out = capsys.readouterr().out
    assert rc == 1 and "SITE nnrt/k.ptx :: k default=1 off=0" in out and "UNIT nnrt sites=1" in out


def test_an_allow_entry_without_a_reason_is_refused(tmp_path, capsys):
    allow = tmp_path / "allow.tsv"
    allow.write_text("k\t  \n")
    with pytest.raises(ValueError, match="allow.tsv:1"):
        cc.load_allow(allow)
    allow.write_text("k\n")
    with pytest.raises(ValueError):
        cc.load_allow(allow)
    a, b = _pair(tmp_path, "u/k.ptx", _ptx("k", ""), _ptx("k", ""))
    assert cc.main(["compare", str(a), str(b), "--allow", str(allow)]) == 2
    assert "REFUSING --allow" in capsys.readouterr().out


def test_the_shipped_allow_file_parses():
    assert isinstance(cc.load_allow(cc.DEFAULT_ALLOW), list)


def test_census_flags_drop_the_link_floor_and_add_the_arms_and_contract_off():
    lib = ["--target-cpu", "apple-m1", "-D", "MOJOLEARN_NUMERIC_IDENTICAL=1", "-Xlinker", "-platform_version",
           "-Xlinker", "macos"]
    assert cc.census_flags(lib, "default") == ["--target-cpu", "apple-m1", "-D", "MOJOLEARN_NUMERIC_IDENTICAL=1"]
    assert cc.census_flags(lib, "off", ["A=1"]) == ["--target-cpu", "apple-m1", "-D", "MOJOLEARN_NUMERIC_IDENTICAL=1",
                                                    "-D", "A=1", "--fp-mode", "contract=off"]


def test_the_compile_is_one_thread_assembly_from_the_staged_tree(tmp_path):
    cmd = cc.compile_command(tmp_path / ".stage", "capi/mojolearn_core_capi.mojo", tmp_path / "front.s", ["-D", "X=1"])
    assert cmd[:6] == ["mojo", "build", "-j", "1", "--emit", "asm"]
    assert "shared-lib" not in cmd
    assert cmd[cmd.index("-I") + 1] == str(tmp_path / ".stage")
    assert cmd[cmd.index("-o") + 1] == str(tmp_path / "front.s")
    assert cmd[-1] == str(tmp_path / ".stage" / "capi/mojolearn_core_capi.mojo")


def test_the_child_environment_is_a_copy_and_touches_no_key_variable():
    base = {"PATH": "/bin", "MOJOLEARN_CUDA_CODE_FORMAT": "native", "MOJOLEARN_PTX_RN_PIN": "1"}
    before = dict(base)
    env = cc.child_env(base, "/x/cache")
    assert base == before
    assert env["MODULAR_CACHE_DIR"] == "/x/cache"
    assert {k: env.get(k) for k in capi_split.KEY_ENV} == {k: base.get(k) for k in capi_split.KEY_ENV}
    assert set(env) - set(base) == {"MODULAR_CACHE_DIR"}


def test_the_output_never_is_a_library_directory(tmp_path):
    assert cc.out_problems(tmp_path / "census") == []
    assert cc.out_problems(cc.REPO / "build" / "capi")
    assert cc.out_problems(cc.REPO / "build" / "capi_split" / "host_identical")
    assert cc.out_problems(cc.SRC / "census")
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "libmojolearn_core.so").write_text("")
    assert cc.out_problems(lib)
    split = tmp_path / "split"
    split.mkdir()
    (split / "units.json").write_text("{}")
    assert cc.out_problems(split)


def test_every_target_mode_and_unit_is_planned_longest_first():
    took = {("host", "nnrt"): 1023.0, ("host", "kernel"): 103.0, ("sm_89", "nnrt"): 1039.0}
    seq, need = cc.plan_items(["host", "sm_89"], ["default", "off"], ["front", "kernel", "nnrt"],
                              lambda t, u: 2.0, lambda t, u: took.get((t, u)))
    assert sorted(seq) == sorted("%s/%s/%s" % (t, m, u) for t in ("host", "sm_89") for m in ("default", "off")
                                 for u in ("front", "kernel", "nnrt"))
    measured = [n for n in seq if (n.split("/")[0], n.split("/")[2]) in took]
    assert seq[:len(seq) - len(measured)] == sorted(set(seq) - set(measured))  # the unmeasured first
    assert measured[:2] == ["sm_89/default/nnrt", "sm_89/off/nnrt"] and measured[-2:] == ["host/default/kernel",
                                                                                         "host/off/kernel"]
    assert set(need.values()) == {2.0}


def test_peaks_paths_per_target_then_common():
    got = cc.peaks_paths(["sm_89=/b/sm89.tsv", "/b/all.tsv"], ["host", "sm_89"])
    assert got == {"host": "/b/all.tsv", "sm_89": "/b/sm89.tsv"}


def test_device_kind_and_sidecar_counts(tmp_path):
    assert (cc.device_kind("sm_80"), cc.device_kind("gfx942"), cc.device_kind("host")) == ("ptx", "amdgcn", None)
    for name in ("front.s", "a.ptx", "b.ptx", "c.amdgcn", "OK", "command.txt", "compile.log"):
        (tmp_path / name).write_text("")
    assert cc.sidecar_counts(tmp_path) == {"s": 1, "ptx": 2, "amdgcn": 1, "other": 0}


def test_locate_names_the_source_line_through_the_staged_tree(tmp_path):
    rel = capi_split.SPLIT_RUNTIME  # core/split_unit.mojo: a file under src/ that exists
    files = '\t.file\t1 "/box/census/%s/%s"\n' % (cc.STAGE_DIR, rel)
    default = _ptx("k", "\t.loc\t1 10 0\n\tfma.rn.f64 \t%fd3, %fd1, %fd2, %fd0;\n") + files
    off = _ptx("k", "\t.loc\t1 10 0\n\tmul.rn.f64 \t%fd4, %fd1, %fd2;\n\tadd.rn.f64 \t%fd3, %fd4, %fd0;\n") + files
    a, b = _pair(tmp_path, "front/k.ptx", default, off)
    lines, pairs = cc.locate(a, b)
    assert list(lines) == [(rel, 10)]
    assert lines[(rel, 10)]["default"] == 1 and lines[(rel, 10)]["off"] == 0
    assert lines[(rel, 10)]["where"] == {"front:ptx"}
    assert pairs == {}

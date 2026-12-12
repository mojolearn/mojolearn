"""CPU descriptor transport source checks; compilation/runtime stay pending."""
from pathlib import Path
import re
from check_generation_native_boundary import missing_sources  # src/ and the repository root, as the build
ROOT=Path(__file__).resolve().parents[1]
NAMES=('gemm','gemm_bf16','gemm_int8','quantize_int8','dequantize_int8','gemm_int15','quantize_int15','dequantize_int15','to_bf16','from_bf16','from_f16')


def body(source,name):
    # Whole-line `#` comments are notes, not transport: drop them so a comment
    # after a refusal does not glue onto the raise being compared.
    text=re.search(r'^def '+name+r'\(.*?(?=^def |\Z)',source,re.M|re.S).group()
    return re.sub(r'^[ \t]*#[^\n]*\n','',text,flags=re.M)


def test_host_transport_keeps_numerical_calls():
    # (The comparison against the old package's host binding went with that binding.)
    new=(ROOT/'src/gemm/host/linalg_native.mojo').read_text()
    for name in NAMES:
        assert re.findall(r'\b\w+_host_run\([^\n]+',body(new,name+'_native')),name
    _,violations=missing_sources(('gemm.host.linalg_dispatch',))
    assert not violations,violations


def test_host_and_device_have_identical_transport_contract():
    device=(ROOT/'src/gemm/linalg_dispatch.mojo').read_text()
    host=(ROOT/'src/gemm/host/linalg_dispatch.mojo').read_text()
    assert host==device.replace('from gemm.linalg_native import','from gemm.host.linalg_native import').replace('from gemm.linalg_fused_run import','from gemm.host.linalg_fused_run import').replace('MojolearnLinalgNativeTable','MojolearnLinalgHostNativeTable')

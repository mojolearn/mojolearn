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
    # The host-address operations (0-15) and the C entry are one transport on both images. Past them the images
    # differ by design: the device serves the training device arrays (16-29, refused by name on the host,
    # lane vdf-linalg4) and the host serves Cholesky (32-34, lane typed-core-L8 wave 4f) and its own two-phase copies.
    device=(ROOT/'src/gemm/linalg_dispatch.mojo').read_text()
    host=(ROOT/'src/gemm/host/linalg_dispatch.mojo').read_text()

    def shared_ops(source):
        return re.split(r'^    if op (?:== (?:1[6-9]|2\d|3\d)|>= )', body(source, 'linalg_native_operation'), maxsplit=1,
                        flags=re.M)[0]
    assert 'if op == 15' in shared_ops(device) and shared_ops(host) == shared_ops(device)
    v1 = lambda source: source[source.index('def linalg_native_v1('):]  # noqa: E731  (the C entry and its table)
    assert v1(host) == v1(device).replace('MojolearnLinalgNativeTable', 'MojolearnLinalgHostNativeTable')
    assert 'training device arrays need a GPU installation' in host
    imports = lambda source, module: source.split(f'from {module} import ')[1].split('\n')[0]  # noqa: E731
    assert imports(host, 'gemm.host.linalg_native') == imports(device, 'gemm.linalg_native')

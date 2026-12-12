"""Source architecture/ownership regressions; public runtime qualification separate.

The checks of the old package's generation metadata and causal LM doors went with those doors; the native engine
stays checked here.
"""
from pathlib import Path
from check_generation_native_boundary import missing_sources  # src/ and the repository root, as the build

ROOT = Path(__file__).resolve().parents[1]


def text(path):
    return (ROOT / "src" / path).read_text()  # import-root-relative, under src/ (2026-12-09)


def test_native_engine_transitive_dependencies_resolve():
    _, problems = missing_sources(('transformer.native_generation_engine',))
    assert not problems, problems


def test_engine_has_no_token_loop():
    # Lane x45c: generation reads run as the decode program; the engine keeps
    # only CausalLM.forward's layer walk.
    src = text('transformer/native_generation_engine.mojo')
    assert 'def native_generation_read(' not in src
    for forbidden in ('PythonObject', 'py_call', 'py_get', '._addr', '.shape', 'getenv', 'GILReleased'):
        assert forbidden not in src


def test_numerical_order_and_native_cached_token_publication_are_explicit():
    src = text('transformer/native_generation_engine.mojo')
    body = src.split('def forward(mut self,')[1].split('struct NativeGenerationProgress')[0]
    assert body.index('self.primitive_call(0,') < body.index('layer.endpoint.call(')
    assert body.index('layer.endpoint.call(') < body.index('self.primitive_call(2,') < body.index('self.primitive_call(4,')
    assert 'ref layer = self.layers[i]' in body
    assert 'layer.parameters[8] = layer.cached' in body
    assert 'var result = layer.endpoint.call' in body
    assert body.index('self.position += length') > body.index('self.primitive_call(4,')


def test_deferred_layer_refusals_keep_earlier_progress():
    src = text('transformer/native_generation_engine.mojo')
    forward = src.split('def forward(mut self,')[1].split('struct NativeGenerationProgress')[0]
    assert forward.index('self.primitive_call(0,') < forward.index('layer.visited = True')
    assert forward.index('raise Error(layer.failure)') < forward.index('layer.endpoint.call(')


def test_delayed_foreign_copies_preserve_layer_order_and_alias_counters():
    native=text('transformer/native_generation_engine.mojo')
    body=native.split('def forward(mut self,')[1].split('struct NativeGenerationProgress')[0]
    assert body.index('refresh_layouts[j].copy_to(') < body.index('layer.endpoint.call(')
    assert body.index('layer.endpoint.call(') < body.index('writeback_layouts[j].copy_from(')
    assert 'self.state_counters[layer.state_index] = layer.cached' in body
    assert body.index('embedding_refresh[i].copy_to(') < body.index('self.primitive_call(0,')
    assert body.index('head_refresh[i].copy_to(') < body.index('self.primitive_call(2,')


def test_mamba_engine_keeps_local_forward_route_report_and_counter_semantics():
    native=text('transformer/native_generation_engine.mojo')
    assert 'def forward(mut self, ids: Int, length: Int)' in native
    assert 'operation += 1' not in native
    assert 'parameters = decode' not in native
    assert 'def forward_to(mut self, ids: Int, length: Int, address: Int, count: Int)' in native
    assert 'addresses[layer.output_slot]' in native
    assert 'layer.addresses[15] = _generation_zero_workspace(layer.report_workspace, layer.report_size)' in native
    assert 'layer.cached + length if kind == 1 else result' in native

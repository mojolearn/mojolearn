"""Native buffer lifetime/copy source contracts, no runtime qualification."""
from pathlib import Path
from check_generation_native_boundary import missing_sources  # src/ and the repository root, as the build
ROOT=Path(__file__).resolve().parents[1]


def test_native_buffer_dependencies_resolve_and_layout_avoids_numeric_conversion():
    _, failures=missing_sources(('core.borrowed_buffer',))
    assert not failures, failures
    source=(ROOT/'src/core/borrowed_buffer.mojo').read_text()
    assert 'Float32' not in source and 'Float64' not in source
    assert 'self.suboffsets[axis] >= 0' in source
    assert 'self.readonly' in source and 'self.count == 0' in source
    assert 'self.strides[axis]' in source
    assert 'memcpy(' in source

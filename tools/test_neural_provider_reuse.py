"""Source admission regressions; compiled public probes qualify runtime separately."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def text(path):
    return (ROOT / "src" / path).read_text()  # import-root-relative, under src/ (2026-12-09)


# (The checks of the old package's descriptor reuse and causal LM admission doors went with those doors.)


def test_default_recipe_does_not_require_owned_snapshot_or_dropout_abi():
    src = text('mamba/impl/mamba_shell_impl.mojo')
    # MOJOLEARN_NN40_OWNED_WEIGHTS was deleted 2026-11-15 and its leftovers
    # 2026-11-25: no owned snapshot exists in any build.
    assert 'comptime NN40_OWNED_WEIGHTS' not in src

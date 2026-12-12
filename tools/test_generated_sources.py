"""Generated tokenizer table: exact regeneration/verification (tools/generated_sources.py). The cases of the old
release graph's compile-evidence and host-build modules that read it went with them (lane leftovers-tools,
2026-12-09)."""
import hashlib
import json
from pathlib import Path

import pytest

import generated_sources as gs

REAL = json.loads((Path(__file__).resolve().parent / 'test_release_host_build_tokenizer_0857.json').read_text())
# the 0.8.57 record predates the move under src/ (2026-12-09): its paths are the import-root-relative form of
# generated_sources' repository paths, and its generator was src/tokenizer/tools/gen_unicode_categories.py before
# the tokenizer generators moved to tools/tokenizer/ (lane src-no-python, 2026-12-09)
TABLE = REAL['generated'][gs.UNICODE_TABLE[len('src/'):]].encode()
_RECORD_GENERATOR = 'tokenizer/tools/gen_unicode_categories.py'
INPUTS = {(gs.UNICODE_GENERATOR if k == _RECORD_GENERATOR else 'src/' + k): v.encode()
          for k, v in REAL['generator_inputs'].items()}
SHA = hashlib.sha256(TABLE).hexdigest()


@pytest.fixture(autouse=True)
def fresh_cache():
    gs._EXPECTED.clear()
    yield
    gs._EXPECTED.clear()


def test_expected_sha_regenerates_or_verifies_the_checkout_copy(tmp_path, monkeypatch):
    import unicodedata
    if unicodedata.unidata_version == gs._pins(INPUTS[gs.UNICODE_PIN])[0]:
        assert gs.regenerate(gs.UNICODE_TABLE, INPUTS) == TABLE  # the droplet's file, byte for byte
        assert gs.expected_sha(gs.UNICODE_TABLE, INPUTS) == SHA
        gs._EXPECTED.clear()
    monkeypatch.setattr(gs, 'regenerate', lambda rel, inputs: None)
    with pytest.raises(ValueError, match='no generated copy'):
        gs.expected_sha(gs.UNICODE_TABLE, INPUTS, [tmp_path / 'absent.mojo'])
    copy = tmp_path / 'unicode_table_generated.mojo'
    copy.write_bytes(TABLE.replace(b'L\\t0041', b'L\\t0042', 1))
    with pytest.raises(ValueError, match='pinned sha256'):
        gs.expected_sha(gs.UNICODE_TABLE, INPUTS, [copy])
    copy.write_bytes(TABLE)
    assert gs.expected_sha(gs.UNICODE_TABLE, INPUTS, [copy]) == SHA


def archive_fixture():
    """One pinned record exercises exact rendering without network/UCD downloads."""
    import gen_archive_unicode as generator
    names = 'SPACE;000020;1F\n'
    payload = (1, names, f'{0:08X}{len(names):08X}', '00003001F', '', '')
    digest = gs.sha256(''.join(payload[1:]).encode())
    inputs = {
        gs.ARCHIVE_GENERATOR: Path(generator.__file__).read_bytes(),
        gs.ARCHIVE_PIN: f'comptime ARCHIVE_UNICODE_TABLE_SHA256_PINNED = "{digest}"\n'.encode(),
    }
    return generator.render_payload(*payload).encode(), inputs


def write_sources(root, files):
    for rel, data in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def test_archive_exact_generated_bytes_and_retained_release_proof(tmp_path):
    table, inputs = archive_fixture()
    expected = gs.sha256(table)
    write_sources(tmp_path, dict(inputs, **{gs.ARCHIVE_TABLE: table}))
    assert gs.verify(gs.ARCHIVE_TABLE, table, inputs) == expected
    # the checkout's copy verified against its tracked pin (was asked through the old release's compile evidence
    # modules, deleted with the old release graph: lane leftovers-tools, 2026-12-09)
    assert gs.expected_sha(gs.ARCHIVE_TABLE, inputs, [tmp_path / gs.ARCHIVE_TABLE]) == expected
    assert gs.regenerate(gs.ARCHIVE_TABLE, inputs) is None
    # A table from a different tracked pin must not reuse the cached verdict.
    changed = dict(inputs)
    changed[gs.ARCHIVE_PIN] = b'comptime ARCHIVE_UNICODE_TABLE_SHA256_PINNED = "' + b'0' * 64 + b'"\n'
    with pytest.raises(ValueError, match='pinned sha256'):
        gs.expected_sha(gs.ARCHIVE_TABLE, changed, [tmp_path / gs.ARCHIVE_TABLE])


@pytest.mark.parametrize('before,after,reason', [
    (b'SPACE;', b'SPARE;', 'pinned sha256'),
    (b'NAME_COUNT = 1', b'NAME_COUNT = 2', 'count'),
    (b'Do not edit.', b'Changed header.', 'tracked generator'),
])
def test_archive_rejects_mutated_payload_metadata_and_rendering(before, after, reason):
    table, inputs = archive_fixture()
    with pytest.raises(ValueError, match=reason):
        gs.verify(gs.ARCHIVE_TABLE, table.replace(before, after), inputs)


def test_prepare_replaces_stale_bytes_retains_them_and_reuses_verified_output(tmp_path):
    table, inputs = archive_fixture()
    write_sources(tmp_path, dict(inputs, **{gs.ARCHIVE_TABLE: b'stale bytes'}))
    calls = []
    def generate(command, root, env, log):
        calls.append(command)
        log.write_text('generated fixture\n')
        (root / gs.ARCHIVE_TABLE).write_bytes(table)
        return 0
    evidence = tmp_path / 'evidence'
    rows = gs.prepare_sources(tmp_path, evidence, [gs.ARCHIVE_TABLE], runner=generate)
    assert rows[gs.ARCHIVE_TABLE]['state'] == 'generated'
    assert (evidence / 'replaced-generated' / gs.ARCHIVE_TABLE).read_bytes() == b'stale bytes'
    assert (evidence / 'generated' / gs.ARCHIVE_TABLE).read_bytes() == table
    assert (evidence / 'generated-inputs' / gs.ARCHIVE_GENERATOR).read_bytes() == inputs[gs.ARCHIVE_GENERATOR]
    rows = gs.prepare_sources(tmp_path, evidence / 'reuse', [gs.ARCHIVE_TABLE], runner=generate)
    assert rows[gs.ARCHIVE_TABLE]['state'] == 'reused' and len(calls) == 1


@pytest.mark.parametrize('exit_code', [0, 19])
def test_prepare_missing_output_or_failed_generator_never_qualifies(tmp_path, exit_code):
    _, inputs = archive_fixture()
    write_sources(tmp_path, inputs)
    evidence = tmp_path / 'evidence'
    with pytest.raises(gs.GeneratedSourceError, match='preparation failed'):
        gs.prepare_sources(tmp_path, evidence, [gs.ARCHIVE_TABLE], runner=lambda *_: exit_code)
    row = json.loads((evidence / 'generated-sources.json').read_text())['sources'][gs.ARCHIVE_TABLE]
    assert not row['verified'] and row['state'] == 'failed' and row['exit_code'] == exit_code
    assert row['retained']['state'] == 'missing'
    assert (evidence / 'generated-inputs' / gs.ARCHIVE_PIN).read_bytes() == inputs[gs.ARCHIVE_PIN]


def test_prepare_runs_independent_outputs_concurrently(tmp_path, monkeypatch):
    from threading import Barrier
    archive, archive_inputs = archive_fixture()
    write_sources(tmp_path, dict(INPUTS, **archive_inputs))
    tables = {gs.UNICODE_TABLE: TABLE, gs.ARCHIVE_TABLE: archive}
    barrier = Barrier(2, timeout=10)
    monkeypatch.setattr(gs, 'generation_workers', lambda _: 2)
    def generate(command, root, env, log):
        rel = next(rel for rel, expected in gs.COMMANDS.items() if command == expected)
        barrier.wait()
        (root / rel).write_bytes(tables[rel])
        log.write_text('fixture output\n')
        return 0
    # the two independent commands (the NFC table is the tokenizer table's command's second output, lock_name)
    rows = gs.prepare_sources(tmp_path, tmp_path / 'evidence', outputs=list(tables), runner=generate)
    assert set(rows) == set(tables)
    assert all(row['verified'] and row['state'] == 'generated' for row in rows.values())


def test_outputs_of_one_command_share_one_lock():
    assert gs.COMMANDS[gs.UNICODE_NFC_TABLE] == gs.COMMANDS[gs.UNICODE_TABLE]
    assert gs.lock_name(gs.UNICODE_NFC_TABLE) == gs.lock_name(gs.UNICODE_TABLE) != gs.lock_name(gs.ARCHIVE_TABLE)


def test_renderer_preserves_an_existing_non_directory_cache_entry(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    occupied = home / '.cache/mojolearn'
    occupied.parent.mkdir(parents=True)
    occupied.write_text('existing user-owned cache entry')
    monkeypatch.setattr(gs.Path, 'home', lambda: home)
    assert gs.verify(gs.UNICODE_TABLE, TABLE, INPUTS) == SHA
    assert occupied.read_text() == 'existing user-owned cache entry'
    scratch = home / 'mojolearn-evidence/generated-source-render'
    assert scratch.is_dir() and not list(scratch.iterdir())

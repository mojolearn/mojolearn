# The controller tests (transport, lease, campaign completion, state file) went with
# tools/run_full_do_measurements.py (agent task w220, 2026-12-14; recoverable at e92db45fb2).


def test_a_recipe_archive_keeps_a_long_log_as_its_tail_only(tmp_path):
    import tarfile
    from full_do_measurement_worker import add_result, LOG_TAIL_BYTES
    log, row = tmp_path/'r.log', tmp_path/'row.json'
    log.write_bytes(b'x' * (3 * LOG_TAIL_BYTES) + b'END\n')
    row.write_text('{}')
    with tarfile.open(tmp_path/'a.tgz', 'w:gz') as archive:
        add_result(archive, log, 'r.log')
        add_result(archive, row, 'row.json')
    with tarfile.open(tmp_path/'a.tgz') as archive:
        kept = archive.extractfile('r.log').read()
        assert archive.extractfile('row.json').read() == b'{}'
    assert kept.endswith(b'END\n') and len(kept) < LOG_TAIL_BYTES + 100

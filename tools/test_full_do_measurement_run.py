from run_full_do_measurements import campaign_complete, state_file


def test_runpod_transport_and_lease_preserve_owned_port_and_key():
    from run_full_do_measurements import transport, provider_command
    assert transport({'SSH_TARGET': '-p 12345 root@192.0.2.1'}) == (
        'root@192.0.2.1', ['-p', '12345'], ['-P', '12345'], '-p 12345 root@192.0.2.1')
    assert provider_command({'provider': 'runpod', 'state_key': 'measure-nv'}, 'extend', 480) == [
        'bash', 'tools/dev_pod.sh', 'extend', 'measure-nv', '480']
    assert transport({'IP': '192.0.2.2'}) == ('root@192.0.2.2', [], [], 'root@192.0.2.2')


def test_failures_do_not_prevent_completion_but_pending_or_unretained_work_does():
    doc = {'finished': 1, 'expected': 3, 'failed_recipes': ['crash'], 'recipes': {
        key: {'status': status, 'retention': {'status': 'verified'}}
        for key, status in [('good', 'process finished'), ('skip', 'skipped'), ('crash', 'failed')]}}
    assert campaign_complete(doc)
    doc['recipes']['crash']['status'] = 'pending'
    assert not campaign_complete(doc)
    doc['recipes']['crash']['status'] = 'failed'
    doc['stop_reason'] = 'retention failed'
    assert not campaign_complete(doc)
    del doc['stop_reason']
    doc['recipes']['skip']['retention']['status'] = 'local'
    assert not campaign_complete(doc)


def test_state_is_read_without_executing_shell(tmp_path):
    p = tmp_path/'state.env'
    p.write_text("DROPLET_ID=123\nRENTAL_OWNER='owner $(false)'\n")
    assert state_file(p) == {'DROPLET_ID': '123', 'RENTAL_OWNER': 'owner $(false)'}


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


# Release references

The recorded digests the release checks compare with (`tests/native/release_common.mojo`, THE RECORDED REFERENCE):
`byte_lm.tsv` for `tests/native/release_byte_lm_check.mojo` and `pretrained.tsv` for
`tests/native/release_pretrained_check.mojo`. Each line is `<case><TAB><sha256>`.

A file is written by its check on the CPU column with `MOJOLEARN_RELEASE_RECORD=1`, then committed. Every other column
must give the same digests. A digest with no line here fails its check.

Recording on the CPU box (orchestrator): `MOJOLEARN_ORCHESTRATOR=1 tools/cpu_central.sh check <sha> native --filter
<check>[,<check>] --timeout 3600 --record-references`. Each named check writes its file into the job's results as
`native/logs/<check>.kept/<name>.tsv` and ends red ("RECORDED ..., not compared"); fetch the job's results
(`tools/box_persist.py fetch --tag <tag> --extract`), copy that file here, commit it. The committed file moves the
check's key, so the next run compares against it.

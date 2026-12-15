# Release references

The recorded digests the release checks compare with (`tests/native/release_common.mojo`, THE RECORDED REFERENCE):
`byte_lm.tsv` for `tests/native/release_byte_lm_check.mojo` and `pretrained.tsv` for
`tests/native/release_pretrained_check.mojo`. Each line is `<case><TAB><sha256>`.

A file is written by its check on the CPU column with `MOJOLEARN_RELEASE_RECORD=1`, then committed. Every other column
must give the same digests. A digest with no line here fails its check.

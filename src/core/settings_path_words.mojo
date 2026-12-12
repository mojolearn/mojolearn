# SPDX-License-Identifier: Apache-2.0
"""THE SETTINGS WORDS THAT HOLD A FILE PATH (lane w6-core, 2026-12-12; FOLLOWUPS 07:10 from w5-verify (a)), defined once
for the fitted digest (core/member_digest.mojo `_settings`). A path names where a file was read from, not what the
model computes: hashed, one model read from two places had two digests (the run records `root`, `path`, `source`,
`file` of `_run_names` are skipped for the same reason). No family import: the core's digest reads these layouts
without compiling the families in; each layout names the hook that packs it.

  ParticleFilter              a UserStateSpace's two program paths after the model's words (core/seqmc_pf_words.mojo
                              `seqmc_pf_settings_end`, seqmc/seqmc_schema.mojo); what the programs compute is hashed by
                              the filter's fitted attributes. Cut.
  SCVI.load                   word 32 the path's byte count, its bytes from word 33 (scvi/scvi_schema.mojo
                              `scvi_load_path_hook`, SCVI_W_SOURCE / SCVI_WORDS); the loaded weights are the fitted
                              attributes. Cut.
  Sequential.from_checkpoint, word 0 the checkpoint form (3), word 1 the byte count, the bytes from word 2
  Sequential.load             (autograd/sequential_admit.mojo `sequential_checkpoint_hook`); the read parameters are
                              `params_`. Cut.
  ImportedTreeModel           word 2 is 1 for model_file (0 for model_str: the text IS the content, hashed as packed),
                              word 3 the byte count, the bytes from word 4 (xtrees/import_schema.mojo
                              `import_source_hook`); no fitted attribute holds the trees, so the path's words are
                              replaced by the SHA-256 of the file's bytes (core/sha256_file.mojo), read once per digest.
                              A file no longer readable refuses the digest in the reader's words (never a digest that
                              skips what it should hold).
Once per digest: a name compare and at most three word reads (plus the one file read of an imported model)."""
from core.cluster_member_words import member_words_byte_slots, member_words_take_text
from core.seqmc_pf_words import seqmc_pf_settings_end
from core.sha256_file import sha256_file

comptime _SCVI_SOURCE_WORD = 32         # scvi/scvi_schema.mojo SCVI_W_SOURCE
comptime _SEQ_CHECKPOINT_FORM = 3       # autograd/sequential_admit.mojo SEQ_CHECKPOINT_FORM
comptime _IMPORT_HEAD = 4               # xtrees/import_schema.mojo _HEAD (xtrees/import_member.mojo IMPORT_HEAD)


def settings_path_span(name: String, words: List[Float64], mut start: Int, mut end: Int) raises -> String:
    """The words [start, end) of the packed settings `words` of estimator `name` that hold a file path (start = end =
    len(words) when none do), and the content digest that stands for them ("" when the path is cut: module note)."""
    var n = len(words)
    start = n
    end = n
    if name == "ParticleFilter":
        start = seqmc_pf_settings_end(words)
        return String("")
    if name == "SCVI.load":
        if n > _SCVI_SOURCE_WORD:
            start = _SCVI_SOURCE_WORD
        return String("")
    if name == "Sequential.from_checkpoint" or name == "Sequential.load":
        if n > 1 and Int(words[0]) == _SEQ_CHECKPOINT_FORM:
            start = 1
            end = min(n, 2 + member_words_byte_slots(Int(words[1])))
        return String("")
    if name == "ImportedTreeModel":
        if n > 3 and Int(words[2]) == 1:
            var count = Int(words[3])
            start = 3
            end = min(n, _IMPORT_HEAD + member_words_byte_slots(count))
            if _IMPORT_HEAD + member_words_byte_slots(count) > n:
                raise Error("ValueError: ImportedTreeModel: the packed model_file path is shorter than its byte count")
            var path = member_words_take_text(Int(words.unsafe_ptr()), _IMPORT_HEAD, count)
            _ = len(words)  # read in place above: alive past it
            return sha256_file(path)
    return String("")

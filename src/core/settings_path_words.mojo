# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
  Sequential.load             word 0 the checkpoint form (3), word 1 the byte count, the bytes from word 2
                              (autograd/sequential_admit.mojo `sequential_checkpoint_hook`); the read parameters are
                              `params_`. Cut. (Lane w685: Sequential.from_checkpoint, its second name, removed.)
  ImportedTreeModel           word 2 is 1 for model_file (2 when the value carries the file's text, which the words then
                              hold in the path's place; 0 for model_str: the text IS the content, hashed as packed),
                              word 3 the byte count, the bytes from word 4 (xtrees/import_schema.mojo
                              `import_source_hook`); no fitted attribute holds the trees, so the path's words are
                              replaced by the SHA-256 of the file's text AS LOADED: the member hashes the file once at
                              NEW (core/sha256_file.mojo) and keeps it, exported by name as SETTINGS_IMPORT_CONTENT_BLOCK
                              (xtrees/import_member.mojo); the digest reads that block. w7-audit: was the file read
                              again at every digest (a cost per call, and a file changed or moved after the load gave
                              another digest or a refusal for the same loaded model).
  ExtendedKalmanFilter,       the last two of the class's words the byte counts of transition_functions' and
  UnscentedKalmanFilter       observation_functions' paths, whose bytes come first after the words (statespace/
                              statespace_schema.mojo `ss_program_hook`). No fitted attribute shows what the programs
                              compute, so the counts and the paths are replaced, as above, by the SHA-256 of the two
                              programs as the filter lowers them, which its member takes once at NEW (lane S3a).
Once per digest: a name compare and at most three word reads."""
from core.cluster_member_words import member_words_byte_slots
from core.seqmc_pf_words import seqmc_pf_settings_end
from core.abi.abi_core import MEMBER_BLOCK_FAMILY

comptime _SCVI_SOURCE_WORD = 32         # scvi/scvi_schema.mojo SCVI_W_SOURCE
comptime _SEQ_CHECKPOINT_FORM = 3       # autograd/sequential_admit.mojo SEQ_CHECKPOINT_FORM
comptime _IMPORT_HEAD = 4               # xtrees/import_schema.mojo _HEAD (xtrees/import_member.mojo IMPORT_HEAD)
comptime _EKF_WORDS = 21                # statespace/statespace_member.mojo SS_WORDS_EKF
comptime _UKF_WORDS = 24                # SS_WORDS_UKF
#: an ImportedTreeModel's model_file content digest, 64 lowercase hex digits as MEMBER_U8 (by name only; empty for a
#: model_str): written once at NEW by xtrees/import_member.mojo, read by the digest (core/member_digest.mojo `_settings`);
#: and a nonlinear Kalman filter's of its two programs (statespace/statespace_member.mojo)
comptime SETTINGS_IMPORT_CONTENT_BLOCK = MEMBER_BLOCK_FAMILY + 7
#: the text that model_file held as the model was read from it, MEMBER_U8 (by name only; empty for a model_str): kept
#: beside the path in the state's record once at its construction (core/member_host_door.mojo `_imported_source`)
comptime SETTINGS_IMPORT_SOURCE_BLOCK = MEMBER_BLOCK_FAMILY + 8


def settings_fitted_words(name: String, words: List[Float64]) -> Int:
    """Lane w876: how many of a FITTED state's packed settings words its digest hashes (len(words) for every class but
    one). Sequential(*layers) packs its declarations after the input_shape's words ([1] the dimension count, then the
    dimensions: autograd/sequential_admit.mojo `sequential_shape_hook`, `sequential_layers_hook`), where the same model
    built by the layer methods or by append packs none; the layers a fitted model holds are its `layers_` attribute, so
    the declarations are not hashed a second time: one model has one digest however it was written. An UNFITTED model's
    digest keeps them (no attribute holds its layers). Once per digest: one name compare."""
    if name == "Sequential" and len(words) > 1:
        return min(2 + Int(words[1]), len(words))
    return len(words)


def settings_path_span(name: String, words: List[Float64], mut start: Int, mut end: Int) raises -> Bool:
    """The words [start, end) of the packed settings `words` of estimator `name` that hold a file path (start = end =
    len(words) when none do); True when the state's SETTINGS_IMPORT_CONTENT_BLOCK stands for them (False when the
    path is cut: module note)."""
    var n = len(words)
    start = n
    end = n
    if name == "ParticleFilter":
        start = seqmc_pf_settings_end(words)
        return False
    if name == "SCVI.load":
        if n > _SCVI_SOURCE_WORD:
            start = _SCVI_SOURCE_WORD
        return False
    # TOMBSTONE: SEQUENTIAL_SAVE_CHECKPOINT_EXPORT_FROM_CHECKPOINT (removed API) deleted 2026-12-23 by lane w685; code
    # recoverable at lane/w677-nn-state-dict-init a70f804b23 (`name == "Sequential.from_checkpoint" or`).
    # Restore: experiments/removed/SEQUENTIAL_SAVE_CHECKPOINT_EXPORT_FROM_CHECKPOINT.patch (OWED: docs/TOMBSTONES.md).
    if name == "Sequential.load":
        if n > 1 and Int(words[0]) == _SEQ_CHECKPOINT_FORM:
            start = 1
            end = min(n, 2 + member_words_byte_slots(Int(words[1])))
        return False
    if name == "ImportedTreeModel":
        if n > 3 and Int(words[2]) != 0:
            var count = Int(words[3])
            if _IMPORT_HEAD + member_words_byte_slots(count) > n:
                raise Error("ValueError: ImportedTreeModel: the packed model_file path is shorter than its byte count")
            start = 2  # with word 2: a model loaded from a save holds 2 there, and the same content digest
            end = _IMPORT_HEAD + member_words_byte_slots(count)
            return True
    if name == "ExtendedKalmanFilter" or name == "UnscentedKalmanFilter":
        var base = _EKF_WORDS if name == "ExtendedKalmanFilter" else _UKF_WORDS
        if n > base and (words[base - 2] != 0.0 or words[base - 1] != 0.0):
            end = base + member_words_byte_slots(Int(words[base - 2])) + member_words_byte_slots(Int(words[base - 1]))
            if end > n:
                raise Error("ValueError: " + name + ": the packed program paths are shorter than their byte counts")
            start = base - 2
            return True
    return False

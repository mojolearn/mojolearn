# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS THAT RUN ON THE CPU IN EVERY LIBRARY (lane w923, 2026-12-25), a leaf: the ones whose body reads or writes
files and texts, answers a setting or a count of this process, or works out a few numbers, so that a GPU library holds no
kernel of them and lacks none. Each body was read (~/mojolearn-evidence/w923/functions.tsv names its loop).

Why a list. The record of a session says where a function ran (autograd/function_node.mojo `fn_ran_gpu`), and in a GPU
library it said "gpu" for these too, because their schema rows serve both devices and no notice contradicts it. A notice
(core/host_ran.mojo) would be the wrong cure: it is a warning to a caller who asked for a GPU, and nobody asks one to read
a file. A function that holds a DATA-SIZED pass and has a kernel to come says so in a notice and is not listed here.

THE ONE USE: where a session's node learns its function's devices, once per node per session. State: none."""

#: each name between spaces: the public path, as a session names the function
comptime HOST_FUNCTIONS: StaticString = (
    # files and texts
    " adapters.h5ad.read_h5ad adapters.h5ad.write_h5ad adapters.medimage.read_image adapters.medimage.read_mask"
    " adapters.medimage.write_dicom adapters.medimage.write_mask adapters.medimage.write_nifti"
    " adapters.single_cell.category_codes adapters.single_cell.intersect_names adapters.single_cell.long_frame"
    " adapters.single_cell.name_positions adapters.single_cell.single_cell_plan chem.read_smiles compose.column_selection"
    " datasets.dump_svmlight_file datasets.load_svmlight_file datasets.load_svmlight_files exporters.onnx.write"
    " importers.onnx.read importers.supported_ops feature_extraction.text.strip_accents_ascii"
    " feature_extraction.text.strip_accents_unicode feature_extraction.text.strip_tags lm_corpus.require_vocabulary"
    " lm_corpus.tokenizer_for models.catalog models.plan_for models.tokenizer.pattern_name ops.BatchSource.seal"
    " pharmacometrics.read_nmtran recipe utils.murmurhash3_32"
    # this process, and the language packages' own host arrays
    " array_astype array_reduce check_verdict cite device_plan_log diagnostics.activity_begin diagnostics.activity_end"
    " diagnostics.mode_policy_mask digest get_config gpu_arch gpu_arch_how numeric_mode numeric_profile"
    " numeric_profile_measured numeric_profiles resident_close resident_open resident_stats runtime_report set_config"
    " set_numeric_mode set_numeric_profile vendor"
    # the verify commands that read or write documents and run no test
    " conformance_diff conformance_validate verification.check_fixture verification.commitment verification.compare verification.env"
    " verification.install_reference verification.report"
    # one hash chain; a few numbers; indices
    " cross_vendor.state_hash ensemble.catboost_auto_learning_rate LanguageModelTrainer.parameter_registry"
    " nn.init.calculate_gain training.accumulation_is_aligned utils.gen_batches utils.gen_even_slices "
)


def function_on_host(name: String) -> Bool:
    """Whether the public function `name` runs on the CPU in every library (module note)."""
    return (" " + name + " ") in String(HOST_FUNCTIONS)

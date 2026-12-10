# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The parity_a public suites as TestSuite tests (lane checks-a, 2026-12-09): one test per family suite, each
suite's docstring states its cases and their references. ONE binary for all of them: every suite reaches the core
through the Mojo API (mojo_api/member.mojo, mojo_api/functions.mojo), which links the whole core, so one file per
family would build that image once per family."""
from std.testing import TestSuite
from checks.native_tests.parity_a_device_check_suite import run_checks as device_checks
from checks.native_tests.parity_a_rank_genes_check_suite import run_checks as rank_genes_checks
from checks.native_tests.parity_a_meta_check_suite import run_checks as meta_checks
from checks.native_tests.parity_a_gbdt_defaults_check_suite import run_checks as gbdt_defaults_checks
from checks.native_tests.parity_a_stats_public_check_suite import run_checks as stats_public_checks
from checks.native_tests.parity_a_image_check_suite import run_checks as image_checks
from checks.native_tests.parity_a_ivf_check_suite import run_checks as ivf_checks
from checks.native_tests.parity_a_refusals_check_suite import run_checks as refusals_checks
from checks.native_tests.parity_a_inputs_check_suite import run_checks as inputs_checks
from checks.native_tests.parity_a_models_check_suite import run_checks as models_checks
from checks.native_tests.parity_a_tail_check_suite import run_checks as tail_checks
from checks.native_tests.parity_a_tail2_check_suite import run_checks as tail2_checks
from checks.native_tests.parity_a_meta2_check_suite import run_checks as meta2_checks
from checks.native_tests.parity_a_search_check_suite import run_checks as search_checks
from checks.native_tests.parity_a_members_check_suite import run_checks as members_checks
from checks.native_tests.parity_a_tail3_check_suite import run_checks as tail3_checks
from checks.native_tests.parity_a_stats2_check_suite import run_checks as stats2_checks
from checks.native_tests.parity_a_nn_check_suite import run_checks as nn_checks
from checks.native_tests.parity_a_tail4_check_suite import run_checks as tail4_checks
from checks.native_tests.parity_a_bayes_check_suite import run_checks as bayes_checks
from checks.native_tests.parity_a_mamba_blocks_check_suite import run_checks as mamba_blocks_checks
from checks.native_tests.parity_a_arima_check_suite import run_checks as arima_checks
from checks.native_tests.parity_a_program_check_suite import run_checks as program_checks
from checks.native_tests.parity_a_import_check_suite import run_checks as import_checks
from checks.native_tests.parity_a_lm_check_suite import run_checks as lm_checks
from checks.native_tests.parity_a_medimage_check_suite import run_checks as medimage_checks


def test_device_boundary() raises:
    device_checks()


def test_rank_genes_groups() raises:
    rank_genes_checks()


def test_meta_boundary() raises:
    meta_checks()


def test_gbdt_catboost_defaults() raises:
    gbdt_defaults_checks()


def test_stats_public() raises:
    stats_public_checks()


def test_image_resample() raises:
    image_checks()


def test_ivf_index() raises:
    ivf_checks()


def test_single_row_refusals() raises:
    refusals_checks()


def test_input_safety() raises:
    inputs_checks()


def test_models_boundary() raises:
    models_checks()


def test_long_tail() raises:
    tail_checks()


def test_long_tail_two() raises:
    tail2_checks()


def test_meta_members_and_rfe_rounds() raises:
    meta2_checks()


def test_searches_scorers_and_splitters() raises:
    search_checks()


def test_members_imputers_and_explainers() raises:
    members_checks()


def test_long_tail_three() raises:
    tail3_checks()


def test_conformal_causal_mixed_models() raises:
    stats2_checks()


def test_embedding_and_nested_devices() raises:
    nn_checks()


def test_long_tail_four() raises:
    tail4_checks()


def test_mcmc_samplers_and_user_models() raises:
    bayes_checks()


def test_mamba_blocks() raises:
    mamba_blocks_checks()


def test_arima() raises:
    arima_checks()


def test_programs_sessions_and_streamed_training() raises:
    program_checks()


def test_import_fixtures_and_sweeps() raises:
    import_checks()


def test_language_models_and_checkpoint_files() raises:
    lm_checks()


def test_medical_image_files() raises:
    medimage_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu release
"""Public Hugging Face tokenizer.json files (the thirteen of tests/custom_models/hf_tokenizers.json) read through the C functions
and compared with the ids Hugging Face's own library gives, on every column, at the release tier only: the standalone
wrapper of tests/native/release_hf_tokenizers.mojo (its module note names what is asserted and where the files come
from)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_I64  # a LINKED check: tools/ops/native_testsuite.sh `is_linked`
from native.release_hf_tokenizers import check_hf_tokenizers


def test_public_tokenizers_give_hugging_face_ids() raises:
    check_hf_tokenizers()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

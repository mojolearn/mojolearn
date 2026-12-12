# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/model_sha256_check.mojo, which made, fitted and
# saved its Ridge through the core's member code in place, so the program compiled the whole member route (trees_41 of
# job 0101: 3,583 s, 21.7 GB); every step is now a C entry of the built library (native.model_file_kit), same
# assertions. The SHA-256 of the saved file is the core's own (verify_check_model's TAMPERED report "file_sha256",
# core/sha256.mojo), as the in-place check hashed it with core/sha256.mojo.
"""Native check of model_sha256, the one model digest (core/model_sha256.mojo; audit deleted-api-audit P2, 2026-12-09).

  - the digest of a fitted Ridge is the SHA-256 of the bytes its model file holds: the bytes mojolearn_model_save's
    two-call protocol writes, hashed by core/sha256.mojo (the file's SHA-256 the integrity step of verify --check MODEL
    reports for it);
  - it is 64 lowercase hex digits and the same on a second ask (nothing kept, nothing drifts);
  - it changes when a weight changes: the same Ridge refitted on other targets answers another digest, and a file
    with one byte flipped hashes to another digest (a tampered file is told apart);
  - a state never fitted is refused (the save's own words), never hashed.

Light fixture: six rows, one feature. One construction per test; nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.model_file_kit import (
    ridge_fitted, ridge_refit, ridge_unfitted, model_digest, temp_path, write_file, drop_file, check_model_report,
    report_file_sha, OTHER_DIGEST,
)


def test_model_sha256_is_the_file_digest() raises:
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    var y: List[Float32] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    var y2: List[Float32] = [0.5, 1.5, 2.5, 3.5, 4.5, 9.5]
    var model = ridge_fitted(x, y)
    var first = model_digest(model)
    var again = model_digest(model)
    var file = model.save()
    require(len(file) > 0, "a fitted Ridge writes a model file")
    var intact = temp_path(String("intact"))
    var damaged = temp_path(String("damaged"))
    var of_file = String("")
    var tampered = String("")
    try:
        write_file(intact, file)
        of_file = report_file_sha(check_model_report(intact, String(OTHER_DIGEST)))
        file[len(file) // 2] = file[len(file) // 2] ^ UInt8(1)  # one bit of the middle byte flipped
        write_file(damaged, file)
        tampered = report_file_sha(check_model_report(damaged, String(OTHER_DIGEST)))
    finally:
        drop_file(intact)
        drop_file(damaged)
    ridge_refit(model, x, y2)
    var refit = model_digest(model)
    require(first.byte_length() == 64, "model_sha256 is 64 hex digits, got " + String(first.byte_length()))
    require(first == again, "model_sha256 is the same on a second ask")
    require(first == of_file, "model_sha256 " + first + " is the SHA-256 of the saved file's bytes " + of_file)
    require(tampered != of_file, "a file with one flipped bit hashes to another digest")
    require(refit != first, "a refit on other targets (another weight) changes model_sha256")


def test_model_sha256_refuses_an_unfitted_state() raises:
    var model = ridge_unfitted()
    var refused = False
    try:
        _ = model_digest(model)
    except:
        refused = True
    require(refused, "an unfitted state's model_sha256 is refused (the save's words), never hashed")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
